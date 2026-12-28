"""复用 JEPLO 的非重复扫描，模拟安装偏移和前腿动态遮挡。"""

import xml.etree.ElementTree as ET
from weakref import proxy

import numpy as np
import torch
import trimesh
import warp as wp
from isaaclab.utils.math import quat_mul
from isaaclab.utils.warp import convert_to_warp_mesh, raycast_dynamic_meshes

from go2_parkour.sensor.mid360_raycaster import Mid360RayCaster as BaseRayCaster

from ..assets import CDUT_DOG_URDF, FOOT_LINK_NAMES, POLICY_JOINT_NAMES
from .spherical_depth_generator import SphericalDepthGenerator


def _collision_mesh(link):
    """将 URDF 里的碰撞体合并到刚体局部坐标系，关节运动时只需更新刚体位姿。"""
    parts = []
    for collision in link.findall("collision"):
        shape = collision.find("geometry")[0]
        if shape.tag == "box":
            part = trimesh.creation.box(extents=np.fromstring(shape.get("size"), sep=" "))
        elif shape.tag == "cylinder":
            part = trimesh.creation.cylinder(float(shape.get("radius")), float(shape.get("length")), sections=24)
        elif shape.tag == "sphere":
            part = trimesh.creation.icosphere(subdivisions=2, radius=float(shape.get("radius")))
        else:
            raise ValueError(f"不支持的前腿碰撞体：{shape.tag}")
        origin = collision.find("origin")
        if origin is not None:
            rpy = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
            transform = trimesh.transformations.euler_matrix(*rpy)
            transform[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
            part.apply_transform(transform)
        parts.append(part)
    return trimesh.util.concatenate(parts)


class Mid360RayCaster(BaseRayCaster):
    """雷达光心随 base_link 运动，射线和深度投影共用同一个位姿。"""

    def setup_front_legs(self, robot):
        """左右前腿各四个刚体，所有环境共享同一套网格。"""
        names = [n for n in (*POLICY_JOINT_NAMES, *FOOT_LINK_NAMES) if n.startswith(("fl_", "fr_"))]
        indices, _ = robot.find_bodies(names, preserve_order=True)
        self._leg_ids = torch.tensor(indices, device=self.device)
        urdf = ET.parse(CDUT_DOG_URDF)
        self._leg_meshes = []  # Warp 使用网格地址，须保留网格本身
        for name in names:
            mesh = _collision_mesh(urdf.find(f"link[@name='{name}']"))
            self._leg_meshes.append(convert_to_warp_mesh(mesh.vertices, mesh.faces, self.device))
        ids = np.array([mesh.id for mesh in self._leg_meshes], dtype=np.uint64)
        self._mesh_ids = wp.array(np.tile(ids, (self.num_instances, 1)), dtype=wp.uint64, device=self.device)

    def mask_front_legs(self, data):
        """用本次扫描的光心、射线和前腿位姿，去掉被前腿挡住的地形点。"""
        # 重置后先刷新连杆位姿，再触发当前帧的地形扫描。
        pos = data.body_link_pos_w[:, self._leg_ids]
        quat = data.body_link_quat_w[:, self._leg_ids]
        hits = self.data.ray_hits_w
        _, leg_dist, *_ = raycast_dynamic_meshes(
            self._ray_starts_w, self._ray_directions_w, self._mesh_ids,
            pos, quat,
            max_dist=self.cfg.max_distance, return_distance=True,
        )
        # 近于测距下限的腿也能挡光。前腿在地形后方时，保留地形回波。
        terrain_dist = (hits - self._ray_starts_w).norm(dim=-1)
        hits.masked_fill_((leg_dist < terrain_dist).unsqueeze(-1), torch.inf)

    def _initialize_rays_impl(self):
        super()._initialize_rays_impl()
        self.mount_pos_b = self._offset_pos.expand(self.num_instances, 3).clone()
        self.depth = SphericalDepthGenerator(proxy(self))  # 避免传感器与深度图互相持有
        self._reset_mount(slice(None))

    def _reset_mount(self, ids):
        noise = torch.empty_like(self.mount_pos_b[ids]).uniform_(*self.cfg.mount_range)
        self.mount_pos_b[ids] = self._offset_pos + noise
        self.depth.reset(ids)

    def reset(self, env_ids=None):
        """只重置本回合结束的机器人，避免上个回合的点云进入新回合。"""
        super().reset(env_ids)
        self._reset_mount(slice(None) if env_ids is None else env_ids)

    def _update_ray_infos(self, env_ids):
        # 官方每次扫描都会重建射线。先替换局部起点，再由 Isaac Lab 转到世界系。
        self.ray_starts[env_ids] = self.mount_pos_b[env_ids, None, :]
        super()._update_ray_infos(env_ids)

        # 父类保存的是挂载刚体的位姿。改为本次扫描的实际光心和雷达朝向。
        base_quat = self._data.quat_w[env_ids]
        self._data.pos_w[env_ids] = self._ray_starts_w[env_ids, 0]
        self._data.quat_w[env_ids] = quat_mul(base_quat, self._offset_quat.expand_as(base_quat))
