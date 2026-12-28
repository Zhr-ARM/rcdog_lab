"""CTS 观测。学生只使用前 450 维本体历史和 MID-360 双帧深度。"""

from xml.etree import ElementTree

import torch
from isaaclab.sensors import RayCaster
from isaaclab.utils.math import quat_apply
from isaaclab.utils.warp import raycast_mesh

from ..assets import (
    ANG_VEL_SCALE,
    BASE_LINK,
    CDUT_DOG_URDF,
    FOOT_LINK_NAMES,
    JOINT_VEL_SCALE,
    TEST_PROPRIO_NOISE,
    TRAIN_PROPRIO_NOISE,
)

HEIGHT_SIZE = (20, 15)


class Observations:
    def __init__(self, env):
        cfg, robot = env.cfg, env.robot
        self.history = torch.zeros(env.num_envs, cfg.obs_proprio_hist_dim, device=env.device)
        self.noise = self.history.new_tensor(TEST_PROPRIO_NOISE if cfg.is_play_env else TRAIN_PROPRIO_NOISE)

        # 教师高度图。相邻两行前后错开 5 cm，减少 8 cm 薄墙落在两列之间的情况。
        nx, ny = HEIGHT_SIZE
        x, y = torch.meshgrid(torch.arange(nx), torch.arange(ny), indexing="xy")
        self.x = (x * 0.1 - 0.6 + (y % 2 - 0.5) * 0.05).flatten().to(env.device)
        self.y = (y * 0.1 - 0.70).flatten().to(env.device)
        self.down = self.history.new_tensor([0, 0, -1])
        self.mesh = RayCaster.meshes[cfg.terrain.prim_path]

        # 四只脚的碰撞球布局相同，从 URDF 读取球心和半径，避免用脚坐标原点代替足底。
        foot = ElementTree.parse(CDUT_DOG_URDF).find(f"link[@name='{FOOT_LINK_NAMES[0]}']")
        centers = [list(map(float, c.get("xyz").split())) for c in foot.findall("collision/origin")]
        radii = [float(s.get("radius")) for s in foot.findall("collision/geometry/sphere")]
        self.centers = self.history.new_tensor(centers)
        self.radii = self.history.new_tensor(radii)

        # 材料和机身质量仅在启动时随机化，仅读一次 PhysX。
        view = robot.root_physx_view
        base = robot.body_names.index(BASE_LINK)
        mass = view.get_masses()[:, base] - robot.data.default_mass.cpu()[:, base]
        self.motor = robot.actuators["J60"]
        self.physics = torch.cat(
            (
                view.get_material_properties().mean(1).to(env.device),
                mass[:, None].to(env.device) * 0.2,
            ),
            dim=1,
        )

    def foot_centers(self, data, feet, ids=slice(None)):
        """观测与奖励共用同一套 URDF 足底碰撞球。"""
        pos = data.body_link_pos_w[ids][:, feet]
        quat = data.body_link_quat_w[ids][:, feet]
        offsets = self.centers.expand(len(pos), 4, -1, 3)
        rotation = quat[:, :, None].expand(-1, -1, len(self.radii), -1)
        return pos[:, :, None] + quat_apply(rotation, offsets)

    def _terrain(self, data, feet, ids):
        """一次竖直投射同时得到高度图和各足最小离地间隙。判罚仍用真实接触点。"""
        root = data.root_pos_w[ids]
        yaw = data.heading_w[ids, None]
        c, s = yaw.cos(), yaw.sin()
        grid = torch.stack((c * self.x - s * self.y, s * self.x + c * self.y), dim=-1)
        grid += root[:, None, :2]

        centers = self.foot_centers(data, feet, ids)
        xy = torch.cat((grid, centers[..., :2].flatten(1, 2)), dim=1)
        z = (root[:, None, 2:3] + 2).expand_as(xy[..., :1])
        starts = torch.cat((xy, z), dim=2)
        hits = raycast_mesh(starts, self.down.expand_as(starts), mesh=self.mesh, max_dist=5.0)[0]
        height = hits[..., 2] - root[:, 2:3]
        height = height.nan_to_num(nan=-2.0, posinf=-2.0).clamp(-2, 2)
        ground = height[:, grid.size(1) :].reshape(len(root), 4, -1) + root[:, None, 2:3]
        clearance = (centers[..., 2] - self.radii - ground).amin(dim=2).clamp_min(0)
        return height[:, : grid.size(1)] * 0.5, clearance

    def policy(self, env, ids=slice(None), *, advance=True):
        """终止前只查询结束的行，不推进本体历史，也不触发雷达扫描。"""
        data, joints = env.robot.data, env.joints
        clean = torch.cat(
            (
                data.root_com_ang_vel_b[ids] * ANG_VEL_SCALE,
                data.projected_gravity_b[ids],
                env.commands.observation[ids],
                (data.joint_pos[ids] - data.default_joint_pos[ids])[:, joints],
                data.joint_vel[ids][:, joints] * JOINT_VEL_SCALE,
                env.actions[ids] * 0.1,
            ),
            dim=1,
        )
        noisy = clean + torch.empty_like(clean).uniform_(-1, 1) * self.noise
        # 本体最新帧在前，深度图沿用传感器的旧帧在前顺序。
        history = torch.cat((noisy, self.history[ids, : -clean.size(1)]), dim=1)
        if advance:
            self.history[ids] = history

        height, clearance = self._terrain(data, env.feet, ids)
        flat = env.tracker.tile.flat[ids]
        # 教师的两维电机观测沿用原缩放，改为当前回合 12 个关节的平均有效增益。
        strength = self.motor.strength[ids]
        kp = (self.motor.stiffness[ids] * strength).mean(1, keepdim=True)
        kd = (self.motor.damping[ids] * strength).mean(1, keepdim=True)
        privileged = torch.cat(
            (
                data.root_com_lin_vel_b[ids],
                clearance,
                env.tracker.support[ids],
                torch.stack((flat, ~flat), dim=1),
                env.forces[ids] * 0.01,
                data.applied_torque[ids][:, joints] * 0.01,
                kp * 0.01,
                kd * 0.25,
                self.physics[ids],
            ),
            dim=1,
        )
        return torch.cat((history, height, privileged, clean), dim=1)
