"""MuJoCo 的关节按腿排列，策略按髋、大腿、小腿排列。只在输入输出处换序。"""

import mujoco as mj
import numpy as np
import torch
from cdutdog_parkour.assets import (
    ACTION_SCALE_BY_JOINT,
    ANG_VEL_SCALE,
    FOOT_LINK_NAMES,
    JOINT_VEL_SCALE,
    POLICY_JOINT_NAMES,
    TEST_PROPRIO_NOISE,
)
from cdutdog_parkour.mdp import Contacts, CourseTracker, Failure, TerrainTable
from cdutdog_parkour.mdp.terminations import EPS, MAX_FOOT_CONTACTS, SURFACE_TOL
from cdutdog_parkour.terrains import make_terrain
from cdutdog_parkour.terrains.terrain_cfg import FLAT_SIZE
from types import SimpleNamespace
from config import APPROACH, PERIOD, STAND, SUBSTEPS
from robocon import GROUND_LEN, GROUND_WID, RoboconPilot, RoboconReferee

NOISE = np.array(TEST_PROPRIO_NOISE)
REASONS = {
    Failure.FORBIDDEN: "禁区落脚",
    Failure.OFF_ROUTE: "偏离路线",
    Failure.MISSED: "漏踩必经区域",
    Failure.FALL: "翻倒",
    Failure.BODY_SUPPORT: "机身触地",
    Failure.OUT_OF_BOUNDS: "越界",
    Failure.CONTACT_DATA: "触点数据异常",
    Failure.WAYPOINT_TIMEOUT: "航点超时",
    Failure.LIDAR_COLLISION: "雷达或支架碰撞",
    Failure.UNSTABLE_EXIT: "离场后未恢复稳定",
}


def batch(array):
    return torch.as_tensor(array, dtype=torch.float32).unsqueeze(0)


class SimCourseTracker(CourseTracker):
    """同一场景内只切换判定规则。第 0 列为自由平地，第 1 列为原比赛项目。"""

    def __init__(self, info):
        flat = info if info.name == "flat" else make_terrain("flat", size=FLAT_SIZE)[1]
        super().__init__(TerrainTable([[flat, info]], np.zeros((1, 2, 3))), 1)
        self.approach_x = np.inf if info.name == "flat" else info.spawn[0]

    def select(self, obstacle, *, restart=False):
        # 仅在两次控制之间清空判定计时。跨区保留雷达持续受力记录。
        lidar_steps = 0 if restart else self.lidar_steps.item()
        idx = torch.tensor([0])
        self.reset(idx, idx, torch.tensor([int(obstacle)]))
        self.tile.boundary.fill_(FLAT_SIZE / 2)
        self.lidar_steps.fill_(lidar_steps)
        if restart:
            self.passed = False

    def approach(self, x):
        # 原训练出生点是计时起点。尚未进场时可以退回平地；一旦进场就不能靠后退刷新时限。
        if self.passed:
            return
        if self.tile.flat.item():
            if x >= self.approach_x:
                self.select(True)
        elif x < self.approach_x - 0.1 and not self.started.item() and not self._left_approach.item():
            self.select(False)

    @property
    def phase(self):
        if self.passed:
            return "已通过 · 平地行走"
        if self.tile.flat.item():
            return "平地行走"
        if self.recovery.item():
            return "离场恢复"
        if self.started.item() or self.entered.any().item():
            return "越障中"
        return "接近障碍"

    def _surfaces(self, p, normal, touch):
        legal, hit, seam = super()._surfaces(p, normal, touch)
        t = self.tile
        # 四足都在出口通道内支撑过，才允许在出口线外的平地上向两侧迈步。
        # 回踩线内仍按原规则判罚，不能靠侧面落地完成首次过线。
        cleared = self.exited.all(1) & ~t.flat & ~t.high_end
        if cleared.any():
            rel = p[..., :2] - t.end[:, None, None]
            beyond = (rel * t.direction[:, None, None]).sum(-1) > EPS
            ground = touch & (p[..., 2] <= SURFACE_TOL) & (normal[..., 2] > 0.90)
            legal |= cleared[:, None, None] & beyond & ground
        return legal, hit, seam


class RoboconCourseTracker:
    """ROBOCON 全场模式跟踪器：兼容现有界面接口，同时实时裁判 7/8 个障碍得分与用时。"""

    def __init__(self, info):
        self.referee = RoboconReferee(info.params["zones"], skip_frame=True)
        self.tile = SimpleNamespace(flat=torch.tensor([True]))
        self.passed = False

    def select(self, obstacle, *, restart=False):
        if restart:
            self.referee.reset()
            self.passed = False
            self.tile.flat.fill_(True)

    @property
    def phase(self):
        return self.referee.active_obstacle


class Robot:
    def __init__(self, model, info, randomize=False):
        self.m = model
        self.d = mj.MjData(model)
        self.info = info
        self.rng = np.random.default_rng(None if randomize else 42)
        self.base = model.body("base_link").id
        self.lidar = [model.body(n).id for n in ("mid360_head_struct", "lidar_link")]
        self.feet = [model.body(n).id for n in FOOT_LINK_NAMES]
        self.order = [model.joint(n).id - 1 for n in POLICY_JOINT_NAMES]
        self.scale = np.array([ACTION_SCALE_BY_JOINT[n] for n in POLICY_JOINT_NAMES])
        self.nominal = np.tile(STAND, 4)
        if randomize:
            factor = self.rng.uniform(0.9, 1.1)
            model.body_mass[self.base] *= factor
            model.body_inertia[self.base] *= factor
            model.geom_friction[:, 0] = self.rng.uniform(0.5, 1.1)
            mj.mj_setConst(model, self.d)
        self.spawn = info.spawn.copy()
        if info.name == "robocon":
            self.spawn = np.array([0.0, 0.0, 0.0], dtype=float)
            self.track = RoboconCourseTracker(info)
            self.pilot = RoboconPilot(info.params["zones"])
        else:
            if info.name != "flat":
                self.spawn[0] = info.route[0, 0] - APPROACH
            self.track = SimCourseTracker(info)
            self.pilot = None
        self._foot_ground = [False] * 4
        self._foot_z = [0.0] * 4
        self.reset()

    def reset(self):
        mj.mj_resetData(self.m, self.d)
        self.d.qpos[:3] = self.spawn + [0, 0, 0.37]
        self.d.qpos[7:] = self.nominal
        mj.mj_forward(self.m, self.d)
        self.last = None
        self.delay = self.rng.uniform(1, 5, 4)
        self.track.select(False, restart=True)
        if self.pilot is not None:
            self.pilot.reset()
        self._foot_ground = [False] * 4
        self._foot_z = [0.0] * 4

    def observe(self, cmd, action):
        d = self.d
        obs = np.r_[
            d.qvel[3:6] * ANG_VEL_SCALE,
            -d.xmat[self.base, 6:],
            cmd * [2, 2, 0.25],
            (d.qpos[7:] - self.nominal)[self.order],
            d.qvel[6:][self.order] * JOINT_VEL_SCALE,
            action * 0.1,
        ]
        return obs + self.rng.uniform(-1, 1, 45) * NOISE

    def torque(self, target):
        # 每条腿共用一次指令延迟。小腿力矩已换算到减速后的关节端。
        delay = np.clip(self.delay + self.rng.uniform(-1, 1, 4), 1, 5).repeat(3) / 5
        goal = target if self.last is None else target + (self.last - target) * delay
        self.last = target
        v = self.d.qvel[6:]
        tau = np.clip(30 * (goal - self.d.qpos[7:]) - v, -61, 61)
        calf = v[2::3]
        drive = np.interp(abs(calf), [0, 5.015949164, 7.5, 7.745], [61, 14.54027661, 2.14966687, 0])
        limit = np.where(tau[2::3] * calf < 0, 30.5, drive)
        tau[2::3] = tau[2::3].clip(-limit, limit)
        return tau.clip(-self.m.jnt_actfrcrange[1:, 1], self.m.jnt_actfrcrange[1:, 1])

    def contacts(self):
        # 每个 5 ms 子步传输所有独立接触点，交给训练里的 CourseTracker 判罚。
        d = self.d
        points = np.zeros((4, MAX_FOOT_CONTACTS, 3), np.float32)
        normals = np.zeros_like(points)
        forces = np.zeros(points.shape[:2], np.float32)
        count = [0] * 4
        net = np.zeros((self.m.nbody, 3))
        wrench = np.zeros(6)
        for i, c in enumerate(d.contact):
            g1, g2 = c.geom
            first = self.m.geom_group[g1] == 2
            link = self.m.geom_bodyid[g2 if first else g1]
            mj.mj_contactForce(self.m, d, i, wrench)
            axes = c.frame.reshape(3, 3)
            net[link] += wrench[:3] @ axes * (1 if first else -1)
            if link in self.feet and wrench[0] > 0:
                f = self.feet.index(link)
                k = count[f]
                count[f] += 1
                if k < MAX_FOOT_CONTACTS:
                    points[f, k] = c.pos
                    normals[f, k] = axes[0] if axes[0, 2] >= 0 else -axes[0]
                    forces[f, k] = wrench[0]
        if self.info.name == "robocon":
            for f in range(4):
                for k in range(min(count[f], MAX_FOOT_CONTACTS)):
                    z = float(points[f, k, 2])
                    nz = float(normals[f, k, 2])
                    if z <= 0.03 and nz > 0.85:
                        self._foot_ground[f] = True
                    if z > self._foot_z[f]:
                        self._foot_z[f] = z
            return
        contact = Contacts(
            batch(points), batch(normals), batch(forces), torch.tensor([max(count) > MAX_FOOT_CONTACTS])
        )
        self.track.observe(
            batch(d.qpos[:3]),
            batch(d.xpos[self.feet]),
            contact,
            batch(-d.xmat[self.base, 6:]),
            torch.tensor([net[self.base, 2] > 5]),
            batch(np.linalg.norm(net[self.lidar], axis=1).max()),
        )

    def step(self, action, cmd):
        target = self.nominal.copy()
        target[self.order] += self.scale * action
        target = target.clip(*self.m.jnt_range[1:].T)
        self._foot_ground = [False] * 4
        self._foot_z = [0.0] * 4
        for _ in range(SUBSTEPS):
            self.d.qfrc_applied[6:] = self.torque(target)
            mj.mj_step(self.m, self.d)
            self.contacts()
        mj.mj_forward(self.m, self.d)
        if self.info.name == "robocon":
            d = self.d
            rot = d.xmat[self.base].reshape(3, 3)
            yaw = float(np.arctan2(rot[1, 0], rot[0, 0]))
            self.track.referee.step(
                PERIOD, d.qpos[:3], d.xpos[self.feet], self._foot_ground, self._foot_z, yaw, d.qvel[:2]
            )
            self.track.tile.flat.fill_(not self.track.referee.inside_any_obstacle(d.qpos[:2]))
            self.track.passed = self.track.referee.finished
            if rot[2, 2] < 0.35 or d.qpos[2] < 0.13:
                return "翻倒"
            if abs(d.qpos[0]) > GROUND_LEN / 2 - 0.25 or abs(d.qpos[1]) > GROUND_WID / 2 - 0.25:
                return "越界"
            return ""
        # 遥控允许停下来观察，不设置训练的整局时间上限，保留各段航点超时。
        result = self.track.finish(torch.tensor([False]), batch(cmd), batch(self.d.qvel[3:6]))
        if result.reason.item():
            foot = result.foot.item()
            prefix = ("左前脚", "右前脚", "左后脚", "右后脚")[foot] + " · " if foot >= 0 else ""
            return prefix + REASONS[Failure(result.reason.item())]
        if result.success.item():
            # 通过也是一次训练截断。这里只放开赛道限制，不把成功交给主循环重置。
            self.track.passed = True
            self.track.select(False)
        elif result.truncated.item():
            return "平地越界"
        else:
            self.track.approach(self.d.qpos[0])
        return ""
