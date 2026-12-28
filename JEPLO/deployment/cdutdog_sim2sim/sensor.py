"""自动适配当前模型 env.yaml 的 MID-360。地形用原始网格，前腿用当前 MuJoCo 连杆位姿。"""

from collections import deque

import mujoco as mj
import numpy as np
import torch
import trimesh
from config import AZIMUTH, DEPTH_INTERVAL, ELEVATION, LIDAR_POS, LIDAR_QUAT, MAX_RANGE
from config import HEIGHT as H
from config import WIDTH as W
from embreex.mesh_construction import TriangleMesh
from embreex.rtcore_scene import EmbreeScene
from go2_parkour.sensor.livox_scan_generator import LivoxScanGenerator
from go2_parkour.utils.depth_noise import perlin_2d_batch

FRONT = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
ROW, COL = np.indices((H, W))


def unit_rays(az, el):
    return np.stack((np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)), axis=-1)


def _quat_to_mat(q):
    w, x, y, z = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm([w, x, y, z])
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _default_cfg():
    return {
        "pos": LIDAR_POS,
        "rot": LIDAR_QUAT,
        "azimuth": AZIMUTH,
        "elevation": ELEVATION,
        "max_range": MAX_RANGE,
        "num_stacked": 7,
        "mount_range": (-0.008, 0.008),
        "occlusion_range": (0.0, 0.20),
        "delay_steps_range": (1, 3),
    }


class Mid360:
    def __init__(self, robot, parts, *, random_mask=False, random_mount=False, sensor_cfg=None):
        self.robot = robot
        self.random_mask = random_mask
        self.random_mount = random_mount
        self.scene = EmbreeScene()
        mesh = trimesh.util.concatenate(list(parts.values()))
        self.mesh = TriangleMesh(self.scene, mesh.vertices.astype("f"), mesh.faces.astype("i"))
        self._fov_key = None
        self.apply_cfg(sensor_cfg or _default_cfg())
        self.reset()

    def apply_cfg(self, cfg):
        """按当前模型的 env.yaml 同步光心外参、视场角与测距上限（与 Isaac Lab base_link + offset 一致）。"""
        self.cfg = cfg
        self.offset_pos = np.asarray(cfg["pos"], dtype=np.float64)
        self.offset_rot = _quat_to_mat(cfg["rot"])
        az = tuple(cfg["azimuth"])
        el = tuple(cfg["elevation"])
        self.az0, self.az1 = np.deg2rad(az)
        self.el0, self.el1 = np.deg2rad(el)
        self.daz = (self.az1 - self.az0) / W
        self.del_ = (self.el1 - self.el0) / H
        self.max_range = float(cfg["max_range"])
        self.num_stacked = int(cfg["num_stacked"])
        self.mount_range = tuple(cfg["mount_range"])
        self.occlusion_range = tuple(cfg["occlusion_range"])
        self.delay_steps_range = tuple(cfg["delay_steps_range"])
        self.bins = unit_rays(self.az0 + self.daz * (COL + 0.5), self.el0 + self.del_ * (ROW + 0.5))
        if self._fov_key != (az, el):
            self.scan = LivoxScanGenerator("mid360", 1, "cpu", az, el)
            self._fov_key = (az, el)

    def reset(self):
        self.scan.reset_index()
        self.scan.sample_rays()  # 与训练初始化时预取的扫描保持一致
        # 独立采样，切换遮挡或安装偏移不改变测距噪声和电机延迟。
        seeds = self.robot.rng.integers(2**32, size=3)
        self.rng, self.mask_rng, mount_rng = [np.random.default_rng(seed) for seed in seeds]
        lo_m, hi_m = self.mount_range
        self.shift = mount_rng.uniform(lo_m, hi_m, 3) if self.random_mount else np.zeros(3)
        lo_o, hi_o = self.occlusion_range
        self.occlusion = self.mask_rng.uniform(lo_o, hi_o) if self.random_mask else 0.0
        lo_d, hi_d = self.delay_steps_range
        self.ticks = 0
        self.delay_steps = int(self.mask_rng.integers(lo_d, hi_d + 1)) if (self.random_mask or self.random_mount) else min(max(2, lo_d), hi_d)
        hist_len = max(4, hi_d + 1)
        self.scans = np.ones((self.num_stacked, H, W), np.float32)
        self.step_agg = np.ones((hist_len, H, W), np.float32)
        self.frames = np.ones((2, H, W), np.float32)
        self.clouds = deque(maxlen=self.num_stacked)
        self.pose_hist = deque([None] * hist_len, maxlen=hist_len)
        self.blocked = self.projected = self.cloud = np.empty((0, 3))

    def rays(self):
        d = self.robot.d
        base_pos = d.xpos[self.robot.base]
        base_rot = d.xmat[self.robot.base].reshape(3, 3)
        origin = base_pos + base_rot @ (self.offset_pos + self.shift)
        rot = base_rot @ self.offset_rot
        local = self.scan.sample_rays()[1][0].numpy()
        rays = np.ascontiguousarray(local @ rot.T)
        n = len(rays)
        distance = self.scene.run(np.tile(origin.astype("f"), (n, 1)), rays.astype("f"), query="DISTANCE")
        # 仅屏蔽比地形更近的前腿回波，后腿、机身、装饰网格不参与这一步。
        ids, leg = np.empty(n, np.int32), np.empty(n)
        mj.mj_multiRay(self.robot.m, d, origin, rays.ravel(), FRONT, True, -1, ids, leg, None, n, self.max_range)
        hit = (distance > 0.1) & (distance <= self.max_range)
        cut = hit & (ids >= 0) & (leg < distance)
        keep = hit & ~cut
        self.cloud = origin + rays[keep] * distance[keep, None]
        self.blocked = origin + rays[cut] * distance[cut, None]
        self.clouds.append(self.cloud)
        return local[keep], distance[keep], origin, rot.copy()

    def project(self, rays, distance):
        # 与训练端同步：使用等宽 floor 分桶，不强制抹黑最底行。
        x, y, z = rays.T
        az = np.arctan2(y, x)
        el = np.arcsin(z.clip(-1, 1))
        ok = (el >= self.el0) & (el <= self.el1) & (az >= self.az0) & (az <= self.az1)
        col = np.clip(np.floor((az - self.az0) / self.daz).astype(int), 0, W - 1)
        row = np.clip(np.floor((el - self.el0) / self.del_).astype(int), 0, H - 1)
        grid = np.full((H, W), self.max_range, np.float32)
        np.minimum.at(grid, (row[ok], col[ok]), distance[ok])
        grid += self.rng.normal(0, 0.005, grid.shape)
        return np.clip(grid / self.max_range, 0, 1)

    def image(self, grid):
        # 前腿遮挡和测距噪声已在单次扫描中处理，传入步级延迟后的聚合图。
        grid = grid.copy()
        if not self.random_mask:
            return grid
        # 仅在测试抗干扰能力时，额外施加随机形状和 Perlin 遮挡。
        rng = self.mask_rng
        if rng.random() < 0.5:
            y, x = ROW - rng.uniform(0, H), COL - rng.uniform(0, W)
            a = rng.uniform(0, 2 * np.pi)
            u, v = np.cos(a) * x + np.sin(a) * y, -np.sin(a) * x + np.cos(a) * y
            kind = rng.integers(3)
            if kind == 0:
                mask = u * u + v * v <= rng.uniform(2.0, 3.5) ** 2
            elif kind == 1:
                mask = (abs(u) <= rng.uniform(2.0, 5.0)) & (abs(v) <= rng.uniform(1.25, 2.75))
            else:
                mask = np.maximum(abs(u), abs(v)) <= rng.uniform(1.5, 3.0)
            grid[mask] = 1
        z = torch.tensor([rng.uniform(0, 1e4)])
        perm = torch.from_numpy(rng.permutation(256)[None])
        noise = perlin_2d_batch(1, H, W, 8, z, perm, "cpu")[0].numpy()
        holes = (noise + 1) / 2 > 1 - self.occlusion
        grid[holes] = rng.uniform(0.9, 1, holes.sum())
        return grid

    def update(self):
        rays, ranges, origin, rot = self.rays()
        self.scans[self.ticks % self.num_stacked] = self.project(rays, ranges)
        self.step_agg[:-1] = self.step_agg[1:].copy()
        self.step_agg[-1] = self.scans.min(axis=0)
        self.pose_hist.append((origin, rot))
        if self.ticks % DEPTH_INTERVAL == 0:
            slot = -1 - self.delay_steps
            delayed_grid = self.step_agg[slot]
            self.frames[0] = self.frames[1].copy()
            self.frames[1] = self.image(delayed_grid)
            # 用生成该延迟图时的光心反投影，仅用于 Viser 显示。
            pose = self.pose_hist[slot]
            if pose is not None:
                p, r = pose
                valid = self.frames[1] < 1
                self.projected = p + (self.bins[valid] @ r.T) * (self.frames[1][valid, None] * self.max_range)
        self.ticks += 1
        return self.frames[None, :2]  # 双帧 10 Hz 输入，已含步级延迟
