"""ROBOCON 2027 V2.0 足式机器人挑战赛：完整 14m × 6m 障碍赛场地、实时裁判与全场路径控制器。"""

from dataclasses import dataclass

import numpy as np
import torch
import trimesh
from cdutdog_parkour.mdp import limit_command
from cdutdog_parkour.terrains.terrain_cfg import dimensions
from cdutdog_parkour.terrains.terrain_info import TerrainInfo
from cdutdog_parkour.terrains.terrains import _box, _pit, _stones, _tires

# 官方障碍赛场地尺寸：14.0 m × 6.0 m，原点居中。
ARENA_LEN = 14.0
ARENA_WID = 6.0
GROUND_LEN = 17.0  # 物理地面向外留 1.5 m 余量，避免手动驶出蓝线跌落
GROUND_WID = 9.0

# 绕桩 6 根竖桩与 3 个圆形必达区坐标（完全符合表 1：L 形、桩径 100mm、高 100mm、间距 900mm）
SLALOM_POSTS = np.array(
    [
        [3.25, -1.95],  # 1 (西端)
        [4.15, -1.95],  # 2
        [5.05, -1.95],  # 3
        [5.95, -1.95],  # 4 (拐角)
        [5.95, -1.05],  # 5
        [5.95, -0.15],  # 6 (北端)
    ],
    dtype=float,
)
SLALOM_CIRCLES = {
    "west": np.array([2.85, -1.95], dtype=float),    # 距桩1中心 400mm
    "corner": np.array([6.25, -2.25], dtype=float),  # 距桩4中心外侧 (+300, -300)mm
    "north": np.array([5.95, 0.25], dtype=float),    # 距桩6中心 400mm
}
SLALOM_CIRCLE_R = 0.15  # 必达区直径 300mm
SLALOM_POST_R = 0.05    # 竖桩直径 100mm
SLALOM_POST_H = 0.10    # 竖桩高度 100mm


def _dashed_rect(rect, z, dash=0.10, gap=0.07):
    """生成矩形虚线线段集合 (N, 2, 3)。"""
    x0, y0, x1, y1 = rect
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    segs = []
    for (ax, ay), (bx, by) in zip(corners, corners[1:] + corners[:1]):
        dx, dy = bx - ax, by - ay
        length = float(np.hypot(dx, dy))
        ux, uy = dx / length, dy / length
        s = 0.0
        while s < length - 1e-6:
            e = min(s + dash, length)
            segs.append([[ax + ux * s, ay + uy * s, z], [ax + ux * e, ay + uy * e, z]])
            s += dash + gap
    return np.array(segs, dtype=np.float32)


def _dashed_circle(center, radius, z, n_dashes=16):
    """生成圆形虚线线段集合 (N, 2, 3)。"""
    cx, cy = center
    segs = []
    step = 2.0 * np.pi / n_dashes
    for i in range(n_dashes):
        a0 = i * step
        a1 = a0 + step * 0.62
        segs.append(
            [
                [cx + radius * np.cos(a0), cy + radius * np.sin(a0), z],
                [cx + radius * np.cos(a1), cy + radius * np.sin(a1), z],
            ]
        )
    return np.array(segs, dtype=np.float32)


def _build_gap_mirrored(origin_x, origin_y):
    """生成图 1-2 朝向的 L 形沟壑组合：左下启动区2，向上(+Y)为20°斜坡，向右(+X)为36cm沟壑+3级台阶。"""
    w, d, h, g, angle = 0.80, 0.32, 0.12, 0.36, 20.0
    run = 3 * h / np.tan(np.deg2rad(angle))  # 0.9891 m

    rects = {
        "landing": (-w / 2, -w / 2, w / 2, w / 2),
        "step_3": (w / 2 + g, -w / 2, w / 2 + g + w, w / 2),
        "step_2": (w / 2 + g + w, -w / 2, w / 2 + g + w + d, w / 2),
        "step_1": (w / 2 + g + w + d, -w / 2, w / 2 + g + w + 2 * d, w / 2),
    }
    heights = {"landing": 3 * h, "step_3": 3 * h, "step_2": 2 * h, "step_1": h}

    parts = {}
    world_rects = {}
    for k, (x0, y0, x1, y1) in rects.items():
        wr = (x0 + origin_x, y0 + origin_y, x1 + origin_x, y1 + origin_y)
        parts[f"gap_{k}"] = _box(wr, heights[k])
        world_rects[k] = wr

    rx0, rx1 = origin_x - w / 2, origin_x + w / 2
    ry0, ry1 = origin_y + w / 2, origin_y + w / 2 + run
    profile = [(ry0, 0.0), (ry1, 0.0), (ry0, 3 * h)]
    pts = np.array([[u, y, z] for u in (rx0, rx1) for y, z in profile], dtype=float)
    parts["gap_ramp"] = trimesh.convex.convex_hull(pts)
    world_rects["ramp"] = (rx0, ry0, rx1, ry1)
    return parts, world_rects


def _build_frame(cx, cy):
    """生成限高框架（表 1：内高 290mm、内宽 800mm、长 800mm，绿色方管框架）。"""
    inner_w, inner_l, inner_h = 0.80, 0.80, 0.29
    bar = 0.035
    hx, hy = inner_l / 2 + bar / 2, inner_w / 2 + bar / 2
    parts = {}
    for idx, (sx, sy) in enumerate([(-1, -1), (1, -1), (-1, 1), (1, 1)]):
        x0, x1 = cx + sx * hx - bar / 2, cx + sx * hx + bar / 2
        y0, y1 = cy + sy * hy - bar / 2, cy + sy * hy + bar / 2
        parts[f"frame_leg_{idx}"] = _box((x0, y0, x1, y1), inner_h + bar)

    def _beam(rect, z0, z1):
        b = _box(rect, z1 - z0)
        return b.apply_translation([0.0, 0.0, z0])

    for idx, sy in enumerate([-1, 1]):
        x0, x1 = cx - hx - bar / 2, cx + hx + bar / 2
        y0, y1 = cy + sy * hy - bar / 2, cy + sy * hy + bar / 2
        parts[f"frame_top_x{idx}"] = _beam((x0, y0, x1, y1), inner_h, inner_h + bar)
    for idx, ox in enumerate([-hx, 0.0, hx]):
        x0, x1 = cx + ox - bar / 2, cx + ox + bar / 2
        y0, y1 = cy - hy + bar / 2, cy + hy - bar / 2
        parts[f"frame_top_y{idx}"] = _beam((x0, y0, x1, y1), inner_h, inner_h + bar)

    bbox = (cx - hx - bar / 2, cy - hy - bar / 2, cx + hx + bar / 2, cy + hy + bar / 2)
    return parts, bbox


def generate_arena(seed=42):
    """构建完整 ROBOCON 2027 障碍赛场地，返回 (parts, info)。"""
    rng = np.random.default_rng(seed)
    parts = {}
    zones = {}

    # 物理 + LiDAR 共用平坦地面 (顶面严格在 z=0)
    parts["ground"] = _box(
        (-GROUND_LEN / 2, -GROUND_WID / 2, GROUND_LEN / 2, GROUND_WID / 2), 0.05
    ).apply_translation([0.0, 0.0, -0.05])

    # 1. 砖木坑 (左上角: x ∈ [-6.40, -4.40], y ∈ [+0.40, +2.40])
    pit_parts = {}
    pit_info = TerrainInfo("pit", 8, dimensions("pit", 8, rng))
    _pit(pit_parts, pit_info, pit_info.params, rng)
    rot180 = trimesh.transformations.rotation_matrix(np.pi, [0, 0, 1])
    pit_shift = np.array([-4.40, 1.90, 0.0])
    for k, mesh in pit_parts.items():
        mesh.apply_transform(rot180)
        mesh.apply_translation(pit_shift)
        parts[f"pit_{k}"] = mesh
    zones["pit"] = {
        "top_arm": (-6.40, 1.40, -4.40, 2.40),
        "left_arm": (-6.40, 0.40, -5.40, 2.40),
        "bbox": (-6.40, 0.40, -4.40, 2.40),
        "corner": np.array([-5.90, 1.90]),
        "south_entry": np.array([-5.90, 0.40]),
        "east_exit": np.array([-4.40, 1.90]),
    }

    # 2. 单木桥 (上排中左: x ∈ [-3.20, -0.20], y ∈ [+1.70, +2.10], h=0.10; 距砖木坑 1.20m)
    bridge_rect = (-3.20, 1.70, -0.20, 2.10)
    parts["bridge_deck"] = _box(bridge_rect, 0.10)
    zones["bridge"] = {"bbox": bridge_rect, "y": 1.90, "x0": -3.20, "x1": -0.20}

    # 3. 高墙 (上排中右: x ∈ [+1.05, +1.13], y ∈ [+1.50, +2.30], h=0.30; 距单木桥 1.25m)
    wall_rect = (1.05, 1.50, 1.13, 2.30)
    parts["wall_body"] = _box(wall_rect, 0.30)
    zones["wall"] = {"bbox": wall_rect, "x": 1.09, "y": 1.90}

    # 4. 梅花桩 (上排右端: x ∈ [+2.55, +6.05], y ∈ [+1.50, +2.30], h=0.10; 距高墙 1.42m, 距东边界 0.95m)
    st_parts = {}
    st_info = TerrainInfo("stones", 8, dimensions("stones", 8, rng))
    _stones(st_parts, st_info, st_info.params)
    st_shift = np.array([2.55, 1.90, 0.0])
    stone_rects = {}
    for k, mesh in st_parts.items():
        mesh.apply_translation(st_shift)
        parts[f"stones_{k}"] = mesh
    for k, (x0, y0, x1, y1) in st_info.valid_regions.items():
        stone_rects[k] = (x0 + st_shift[0], y0 + st_shift[1], x1 + st_shift[0], y1 + st_shift[1])
    zones["stones"] = {
        "bbox": (2.55, 1.50, 6.05, 2.30),
        "rects": stone_rects,
        "y": 1.90,
        "x0": 2.55,
        "x1": 6.05,
    }

    # 5. 沟壑组合 (左下角: landing中心 (-5.90, -2.00), 台阶东边至 x=-3.70, 斜坡北边至 y=-0.6109)
    gap_parts, gap_rects = _build_gap_mirrored(-5.90, -2.00)
    parts.update(gap_parts)
    zones["gap"] = {
        "rects": gap_rects,
        "bbox": (-6.30, -2.40, -3.70, gap_rects["ramp"][3]),
        "landing_center": np.array([-5.90, -2.00]),
        "stairs_east": np.array([-3.70, -2.00]),
        "ramp_north": np.array([-5.90, gap_rects["ramp"][3]]),
    }

    # 6. 轮胎阵 (下排中左: 2×4矩阵, x ∈ [-2.45, -0.25], y ∈ [-2.40, -1.30])
    tire_parts = {}
    tire_info = TerrainInfo("tires", 8, dimensions("tires", 8, rng))
    _tires(tire_parts, tire_info, tire_info.params)
    tire_shift = np.array([-2.45, -1.85, 0.0])
    for k, mesh in tire_parts.items():
        mesh.apply_translation(tire_shift)
        parts[k] = mesh  # 保持 tire_* 前缀，直接复用 terrain.py 的 40 瓣精确凸分解
    zones["tires"] = {"bbox": (-2.45, -2.40, -0.25, -1.30), "y": -1.85, "x0": -2.45, "x1": -0.25}

    # 7. 限高框架 (下排中右: x ∈ [+0.95, +1.82], y ∈ [-2.38, -1.51], 内高 0.29m)
    frame_parts, frame_bbox = _build_frame(1.385, -1.945)
    parts.update(frame_parts)
    zones["frame"] = {"bbox": frame_bbox, "center": np.array([1.385, -1.945])}

    # 8. 绕桩 (下排右侧 L 形 6 根绿桩 + 3 个红色必达圆)
    for idx, (px, py) in enumerate(SLALOM_POSTS, start=1):
        cyl = trimesh.creation.cylinder(radius=SLALOM_POST_R, height=SLALOM_POST_H, sections=24)
        cyl.apply_translation([px, py, SLALOM_POST_H / 2])
        parts[f"slalom_post_{idx}"] = cyl
    zones["slalom"] = {
        "posts": SLALOM_POSTS.copy(),
        "circles": SLALOM_CIRCLES,
        "bbox": (2.70, -2.40, 6.40, 0.40),
    }

    # 启动区 1 & 启动区 2
    zones["start_1"] = (-0.40, -0.40, 0.40, 0.40)
    zones["start_2"] = gap_rects["landing"]

    # 纯视觉装饰（不进入 MuJoCo 物理碰撞，也不进入 Embree LiDAR 射线求交）
    dashed = [
        _dashed_rect(zones["start_1"], 0.004),
        _dashed_rect(zones["start_2"], 0.363),
    ]
    for c in SLALOM_CIRCLES.values():
        dashed.append(_dashed_circle(c, SLALOM_CIRCLE_R, 0.004))

    labels = [
        ("启动区 1", (0.0, 0.52, 0.05)),
        ("启动区 2", (-5.90, -2.56, 0.42)),
        ("砖木坑", (-5.40, 2.66, 0.22)),
        ("单木桥", (-1.70, 2.52, 0.22)),
        ("高墙", (1.09, 2.58, 0.38)),
        ("梅花桩", (4.30, 2.60, 0.22)),
        ("绕桩", (4.60, -2.72, 0.18)),
        ("限高框架(跳过)", (1.385, -2.66, 0.36)),
        ("轮胎阵", (-1.35, -2.68, 0.22)),
        ("沟壑组合", (-4.55, -2.66, 0.40)),
    ]

    decor = {
        "arena_floor": (-ARENA_LEN / 2, -ARENA_WID / 2, ARENA_LEN / 2, ARENA_WID / 2),
        "dashed_red": np.concatenate(dashed, axis=0),
        "wall_cap": (1.05, 1.50, 1.13, 2.30),
        "labels": labels,
    }

    info = TerrainInfo("robocon", 8, {"zones": zones, "decor": decor})
    info.route = np.array([[0.0, 0.0], [1.0, 0.0]])
    info.width = ARENA_WID
    info.valid_regions["arena"] = (-GROUND_LEN / 2, -GROUND_WID / 2, GROUND_LEN / 2, GROUND_WID / 2)
    info.goals = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    return parts, info


def _in_rect(xy, rect, pad=0.0):
    x0, y0, x1, y1 = rect
    return (x0 - pad <= xy[0] <= x1 + pad) and (y0 - pad <= xy[1] <= y1 + pad)


class RoboconReferee:
    """按 ROBOCON 2027 V2.0 障碍赛规则实时统计各障碍通过状态、用时与得分。"""

    SCORES = {
        "tires": ("轮胎阵", 150),
        "gap_stairs": ("沟壑·台阶", 75),
        "gap_jump": ("沟壑·跨沟", 150),
        "gap_ramp": ("沟壑·斜坡", 75),
        "pit": ("砖木坑", 150),
        "bridge": ("单木桥", 150),
        "wall": ("高墙", 150),
        "stones": ("梅花桩", 150),
        "slalom": ("绕桩", 150),
        "frame": ("限高框架", 150),
    }

    def __init__(self, zones, skip_frame=True):
        self.zones = zones
        self.skip_frame = skip_frame
        self.reset()

    def reset(self):
        self.elapsed = 0.0
        self.started = False
        self.finished = False
        self.passed = {k: False for k in self.SCORES}
        self.return_home = False
        self.home_still_steps = 0
        self.active_obstacle = "启动区 1"

        self.stones_hit = set()
        self.stones_active = False
        self.stones_bad = False

        self.bridge_entry_side = None
        self.bridge_bad = False

        self.wall_prev_x = None

        self.tires_entry_side = None
        self.tires_bad = False

        self.pit_entry_side = None
        self.pit_corner_seen = False
        self.pit_bad = False

        self.gap_steps_hit = set()
        self.gap_landing_hit = False
        self.gap_ramp_hit = False
        self.gap_bad = False

        self.slalom_circles = set()
        self.slalom_crossed_over = False

        self.frame_prev_x = None

    def inside_any_obstacle(self, xy):
        for key in ("pit", "bridge", "wall", "stones", "gap", "tires", "frame"):
            if _in_rect(xy, self.zones[key]["bbox"], pad=0.35):
                return True
        return False

    def step(self, dt, base_pos, foot_pos, foot_ground_touch, foot_contact_z, yaw, vel_xy):
        if not self.started and (np.linalg.norm(vel_xy) > 0.15 or np.linalg.norm(base_pos[:2]) > 0.18):
            self.started = True
        if self.started and not self.finished:
            self.elapsed += dt

        xy = base_pos[:2]
        self._update_active_name(xy)
        self._check_tires(xy, foot_pos, foot_ground_touch)
        self._check_gap(xy, foot_pos, foot_ground_touch, foot_contact_z)
        self._check_pit(xy, foot_pos, foot_ground_touch)
        self._check_bridge(xy, foot_pos, foot_ground_touch)
        self._check_wall(xy, base_pos[2])
        self._check_stones(xy, foot_pos, foot_ground_touch, foot_contact_z)
        self._check_slalom(xy, foot_pos)
        self._check_frame(xy, base_pos[2])

        target_keys = [k for k in self.SCORES if not (self.skip_frame and k == "frame")]
        if all(self.passed[k] for k in target_keys):
            if _in_rect(xy, self.zones["start_1"], pad=0.05) and np.linalg.norm(vel_xy) < 0.08:
                self.home_still_steps += 1
                if self.home_still_steps >= 25:
                    self.return_home = True
                    self.finished = True
            else:
                self.home_still_steps = 0

    def _update_active_name(self, xy):
        names = [
            ("tires", "轮胎阵"),
            ("gap", "沟壑组合"),
            ("pit", "砖木坑"),
            ("bridge", "单木桥"),
            ("wall", "高墙"),
            ("stones", "梅花桩"),
            ("slalom", "绕桩"),
            ("frame", "限高框架"),
        ]
        for k, label in names:
            if _in_rect(xy, self.zones[k]["bbox"], pad=0.25):
                self.active_obstacle = label
                return
        if _in_rect(xy, self.zones["start_1"], pad=0.10):
            self.active_obstacle = "启动区 1"
        else:
            self.active_obstacle = "场地平地转移"

    def _check_tires(self, xy, foot_pos, ground_touch):
        if self.passed["tires"]:
            return
        z = self.zones["tires"]
        x0, y0, x1, y1 = z["bbox"]
        inside = _in_rect(xy, z["bbox"])
        if inside:
            if self.tires_entry_side is None:
                self.tires_entry_side = "east" if abs(xy[0] - x1) < abs(xy[0] - x0) else "west"
                self.tires_bad = False
            out_feet = sum(
                1 for i in range(4) if ground_touch[i] and not _in_rect(foot_pos[i, :2], z["bbox"], pad=0.04)
            )
            if out_feet >= 2 and (x0 + 0.35 < xy[0] < x1 - 0.35):
                self.tires_bad = True
        elif self.tires_entry_side is not None:
            exited_west = self.tires_entry_side == "east" and xy[0] < x0 - 0.15 and y0 - 0.25 <= xy[1] <= y1 + 0.25
            exited_east = self.tires_entry_side == "west" and xy[0] > x1 + 0.15 and y0 - 0.25 <= xy[1] <= y1 + 0.25
            if (exited_west or exited_east) and not self.tires_bad:
                self.passed["tires"] = True
            elif xy[0] < x0 - 0.5 or xy[0] > x1 + 0.5 or xy[1] > y1 + 0.5:
                self.tires_entry_side = None
                self.tires_bad = False

    def _check_gap(self, xy, foot_pos, ground_touch, contact_z):
        z = self.zones["gap"]
        rects = z["rects"]
        if not _in_rect(xy, z["bbox"], pad=0.45):
            return
        for k, h in (("step_1", 0.12), ("step_2", 0.24), ("step_3", 0.36)):
            for i in range(4):
                if _in_rect(foot_pos[i, :2], rects[k], pad=0.03) and abs(contact_z[i] - h) < 0.045:
                    self.gap_steps_hit.add(k)
        for i in range(4):
            if _in_rect(foot_pos[i, :2], rects["landing"], pad=0.03) and abs(contact_z[i] - 0.36) < 0.045:
                self.gap_landing_hit = True
            if _in_rect(foot_pos[i, :2], rects["ramp"], pad=0.03) and contact_z[i] > 0.03:
                self.gap_ramp_hit = True
        if len(self.gap_steps_hit) == 3:
            self.passed["gap_stairs"] = True
        if self.gap_landing_hit and ("step_3" in self.gap_steps_hit):
            self.passed["gap_jump"] = True
        if self.gap_ramp_hit and self.gap_landing_hit and (xy[1] > rects["ramp"][3] + 0.05 or "step_3" in self.gap_steps_hit):
            self.passed["gap_ramp"] = True

    def _check_pit(self, xy, foot_pos, ground_touch):
        if self.passed["pit"]:
            return
        z = self.zones["pit"]
        in_pit = _in_rect(xy, z["top_arm"]) or _in_rect(xy, z["left_arm"])
        if in_pit:
            if self.pit_entry_side is None:
                d_s = abs(xy[1] - 0.40)
                d_e = abs(xy[0] - (-4.40))
                self.pit_entry_side = "south" if d_s < d_e else "east"
                self.pit_corner_seen = False
                self.pit_bad = False
            if np.linalg.norm(xy - z["corner"]) < 0.55:
                self.pit_corner_seen = True
        elif self.pit_entry_side is not None and self.pit_corner_seen:
            exited_east = self.pit_entry_side == "south" and xy[0] > -4.25 and 1.25 <= xy[1] <= 2.55
            exited_south = self.pit_entry_side == "east" and xy[1] < 0.25 and -6.55 <= xy[0] <= -5.25
            if (exited_east or exited_south) and not self.pit_bad:
                self.passed["pit"] = True

    def _check_bridge(self, xy, foot_pos, ground_touch):
        if self.passed["bridge"]:
            return
        z = self.zones["bridge"]
        x0, y0, x1, y1 = z["bbox"]
        inside = _in_rect(xy, z["bbox"], pad=0.05)
        if inside:
            if self.bridge_entry_side is None:
                self.bridge_entry_side = "west" if abs(xy[0] - x0) < abs(xy[0] - x1) else "east"
                self.bridge_bad = False
            if x0 + 0.35 < xy[0] < x1 - 0.35:
                if sum(1 for g in ground_touch if g) >= 2:
                    self.bridge_bad = True
        elif self.bridge_entry_side is not None:
            exited_east = self.bridge_entry_side == "west" and xy[0] > x1 + 0.15 and y0 - 0.3 <= xy[1] <= y1 + 0.3
            exited_west = self.bridge_entry_side == "east" and xy[0] < x0 - 0.15 and y0 - 0.3 <= xy[1] <= y1 + 0.3
            if (exited_east or exited_west) and not self.bridge_bad:
                self.passed["bridge"] = True
            elif abs(xy[1] - z["y"]) > 0.6:
                self.bridge_entry_side = None
                self.bridge_bad = False

    def _check_wall(self, xy, base_z):
        if self.passed["wall"]:
            return
        z = self.zones["wall"]
        x0, y0, x1, y1 = z["bbox"]
        if y0 - 0.10 <= xy[1] <= y1 + 0.10 and x0 - 0.6 <= xy[0] <= x1 + 0.6:
            if self.wall_prev_x is not None:
                crossed = (self.wall_prev_x < z["x"] <= xy[0]) or (self.wall_prev_x > z["x"] >= xy[0])
                if crossed:
                    self.passed["wall"] = True
            self.wall_prev_x = xy[0]
        else:
            self.wall_prev_x = None

    def _check_stones(self, xy, foot_pos, ground_touch, contact_z):
        if self.passed["stones"]:
            return
        z = self.zones["stones"]
        x0, y0, x1, y1 = z["bbox"]
        rects = z["rects"]
        if _in_rect(xy, z["bbox"], pad=0.10):
            self.stones_active = True
            for k in ("stone_1", "stone_2", "stone_3", "stone_4", "stone_5", "stone_6"):
                for i in range(4):
                    if _in_rect(foot_pos[i, :2], rects[k], pad=0.035) and abs(contact_z[i] - 0.10) < 0.045:
                        self.stones_hit.add(k)
            if x0 + 0.55 < xy[0] < x1 - 0.55:
                if sum(1 for g in ground_touch if g) >= 2:
                    self.stones_bad = True
        elif self.stones_active:
            if (xy[0] > x1 + 0.15 or xy[0] < x0 - 0.15) and y0 - 0.3 <= xy[1] <= y1 + 0.3:
                if len(self.stones_hit) == 6 and not self.stones_bad:
                    self.passed["stones"] = True

    def _check_slalom(self, xy, foot_pos):
        if self.passed["slalom"]:
            return
        for cname, cpos in SLALOM_CIRCLES.items():
            if np.linalg.norm(xy - cpos) < SLALOM_CIRCLE_R + 0.18:
                self.slalom_circles.add(cname)
        for p in SLALOM_POSTS:
            if np.linalg.norm(xy - p) < 0.22:
                self.slalom_crossed_over = True
        if self.slalom_circles == {"north", "corner", "west"} and not self.slalom_crossed_over:
            self.passed["slalom"] = True

    def _check_frame(self, xy, base_z):
        if self.passed["frame"]:
            return
        x0, y0, x1, y1 = self.zones["frame"]["bbox"]
        cx = 0.5 * (x0 + x1)
        if y0 <= xy[1] <= y1 and x0 - 0.5 <= xy[0] <= x1 + 0.5:
            if self.frame_prev_x is not None:
                if (self.frame_prev_x < cx <= xy[0]) or (self.frame_prev_x > cx >= xy[0]):
                    self.passed["frame"] = True
            self.frame_prev_x = xy[0]
        else:
            self.frame_prev_x = None

    @property
    def score(self):
        pts = sum(val for k, (_, val) in self.SCORES.items() if self.passed[k])
        if self.return_home and not self.skip_frame:
            pts += 150
        return pts

    @property
    def completed_count(self):
        gap_ok = self.passed["gap_stairs"] and self.passed["gap_jump"] and self.passed["gap_ramp"]
        others = sum(
            1 for k in ("tires", "pit", "bridge", "wall", "stones", "slalom") if self.passed[k]
        )
        return others + int(gap_ok) + (1 if (not self.skip_frame and self.passed["frame"]) else 0)

    def summary_html(self, auto_mode=False):
        gap_ok = self.passed["gap_stairs"] and self.passed["gap_jump"] and self.passed["gap_ramp"]
        items = [
            ("轮胎阵", self.passed["tires"]),
            ("沟壑组合", gap_ok),
            ("砖木坑", self.passed["pit"]),
            ("单木桥", self.passed["bridge"]),
            ("高墙", self.passed["wall"]),
            ("梅花桩", self.passed["stones"]),
            ("绕桩", self.passed["slalom"]),
        ]
        if self.skip_frame:
            items.append(("限高框架", None))
        else:
            items.append(("限高框架", self.passed["frame"]))

        chips = []
        for label, state in items:
            if state is True:
                bg, fg, mark = "#1a5247", "#7ef2dc", "✓"
            elif state is None:
                bg, fg, mark = "#2d3744", "#8a99aa", "⊘"
            else:
                bg, fg, mark = "#223041", "#b7c8d9", "·"
            chips.append(
                f'<span style="display:inline-block;padding:2px 6px;margin:2px;border-radius:5px;'
                f'background:{bg};color:{fg};font-size:11px">{mark} {label}</span>'
            )

        stones_note = f" (桩 {len(self.stones_hit)}/6)" if (self.stones_active and not self.passed["stones"]) else ""
        total_n = 7 if self.skip_frame else 8
        status = "🏁 全场完成 · 已返回启动区 1" if self.finished else f"当前：{self.active_obstacle}{stones_note}"
        mode_tag = "键盘竞速" if auto_mode else "手动遥控"
        return (
            f'<div style="padding:6px 9px;font-size:12px;line-height:1.5;color:#d6e4f0">'
            f'<div style="display:flex;justify-content:space-between;margin-bottom:4px">'
            f'<b style="color:#70d7c6">{mode_tag} · {self.completed_count}/{total_n}</b>'
            f'<span style="font-family:monospace;color:#f8cf6e">{self.elapsed:5.1f}s / {self.score}分</span>'
            f"</div>"
            f'<div style="color:#a9bfd2;margin-bottom:4px">{status}</div>'
            f'<div style="line-height:1.8">{"".join(chips)}</div>'
            f"</div>"
        )


import math


def _wrap(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def keys_to_cmd(keys, speed_cap, yaw_cap, flat):
    """与 Viser 键盘遥控完全同源的离散按键 → 速度指令转换。"""
    x = int("W" in keys) - int("S" in keys)
    y = int("A" in keys) - int("D" in keys)
    w = int("Q" in keys) - int("E" in keys)
    scale = speed_cap / max(1.0, math.hypot(x, y))
    raw = torch.tensor([[x * scale, y * scale, w * yaw_cap]], dtype=torch.float32)
    return limit_command(raw, flat)[0].numpy()


class RoboconPilot:
    """竞速版离散键盘控制器（跳过限高框架）：全程仅输出真实人类 QWEASD 按键组合与对应档位。"""

    SPEED_MAP = {
        "default": 1.00,
        "flat": 1.00,
        "slalom": 0.90,
        "center": 0.50,
        "tires": 0.80,
        "gap": 0.75,
        "gap_ramp": 0.95,
        "pit": 0.95,
        "bridge": 0.95,
        "wall": 0.85,
        "stones": 0.80,
    }
    YAW_MAP = {
        "default": 0.95,
        "fast_turn": 1.15,
        "obs_turn": 0.85,
        "line": 0.65,
        "tap": 0.55,
    }

    def __init__(self, zones):
        self.zones = zones
        self.segments = self._build_route()
        self.reset()

    def _build_route(self):
        return [
            # 0. 出启动区 1，快速右转冲向轮胎阵东口
            ("turn",   "右转出启动区",    -math.pi * 0.44, math.radians(15), "fast_turn"),
            ("gate",   "奔向轮胎阵",      (0.45, -1.85),   (0.0, -1.0), 0.16, "flat"),
            ("turn",   "对准轮胎阵",      math.pi,         math.radians(8),  "fast_turn"),
            # 1. 轮胎阵 (0.80 m/s)
            ("line",   "高速过轮胎阵",    (0.45, -1.85),   (-2.95, -1.85), 0.16, False, "tires"),
            # 2. 沟壑组合 (台阶上 + 跨沟 0.75 m/s → 启动区2原地右转 → 20°斜坡下 0.95 m/s)
            ("center", "台阶前对中",      (-3.10, -2.00),  math.pi, 0.055, math.radians(7.0)),
            ("line",   "上台阶跨沟壑",    (-3.10, -2.00),  (-5.86, -2.00), 0.12, False, "gap"),
            ("turn",   "启动区2右转90°",  math.pi / 2,     math.radians(10), "obs_turn"),
            ("line",   "高速下20°斜坡",   (-5.90, -2.00),  (-5.90, -0.15), 0.18, False, "gap_ramp"),
            # 3. 砖木坑 (0.95 m/s)
            ("line",   "高速入砖木坑",    (-5.90, -0.15),  (-5.90, 1.88),  0.14, False, "pit"),
            ("turn",   "砖木坑右转90°",   0.0,             math.radians(12), "obs_turn"),
            ("line",   "高速出砖木坑",    (-5.90, 1.90),   (-3.98, 1.90),  0.14, False, "pit"),
            # 4. 单木桥 (A/D 居中 + 0.18s 稳姿 + 0.95 m/s 疾驰)
            ("center", "单木桥前A/D对中", (-3.95, 1.90),   0.0, 0.035, math.radians(5.0)),
            ("stop",   "单木桥前稳姿",    9),
            ("line",   "高速过单木桥",    (-3.95, 1.90),   (0.35, 1.90),   0.18, True,  "bridge"),
            # 5. 高墙 (0.85 m/s 连续翻越)
            ("line",   "高速翻越高墙",    (0.35, 1.90),    (1.85, 1.90),   0.14, False, "wall"),
            # 6. 梅花桩 (A/D 对正 + 0.80 m/s 极速全踩)
            ("center", "梅花桩前A/D对中", (1.88, 1.90),    0.0, 0.025, math.radians(3.0)),
            ("line",   "高速过梅花桩",    (1.88, 1.90),    (6.35, 1.90),   0.18, True,  "stones"),
            # 7. 绕桩 (0.90 m/s 全向 W+A / W+D 疾速 S 型穿桩，与所有 6 根竖桩保持 >28 cm 净距)
            ("turn",   "右转面向绕桩",    -math.pi / 2,    math.radians(12), "fast_turn"),
            ("holo",   "绕桩·进北圆",     -math.pi / 2,    (5.95,  0.30), ( 0.0, -1.0), 0.16, "slalom"),
            ("holo",   "绕桩·W+A绕桩6",   -math.pi / 2,    (6.50, -0.18), ( 0.0, -1.0), 0.14, "slalom"),
            ("holo",   "绕桩·W+D绕桩5",   -math.pi / 2,    (5.34, -1.08), ( 0.0, -1.0), 0.14, "slalom"),
            ("holo",   "绕桩·W+A绕桩4外", -math.pi / 2,    (6.50, -1.78), ( 0.0, -1.0), 0.14, "slalom"),
            ("holo",   "绕桩·进拐角圆",   -math.pi / 2,    (6.30, -2.32), ( 0.0, -1.0), 0.14, "slalom"),
            ("turn",   "绕桩·拐角右转",    math.pi,        math.radians(12), "fast_turn"),
            ("holo",   "绕桩·绕过桩4南",   math.pi,        (5.82, -2.36), (-1.0,  0.0), 0.14, "slalom"),
            ("holo",   "绕桩·W+D绕桩3",    math.pi,        (5.16, -1.34), (-1.0,  0.0), 0.14, "slalom"),
            ("holo",   "绕桩·W+A绕桩2",    math.pi,        (4.24, -2.52), (-1.0,  0.0), 0.14, "slalom"),
            ("holo",   "绕桩·W+D绕桩1",    math.pi,        (3.34, -1.34), (-1.0,  0.0), 0.14, "slalom"),
            ("holo",   "绕桩·W+A进西圆",   math.pi,        (2.76, -1.96), (-1.0,  0.0), 0.16, "slalom"),
            # 8. 跳过限高框架，W+D 全速斜向冲刺回启动区 1 停稳
            ("holo",   "W+D绕开限高框架",  math.pi,        (2.05, -0.82), (-1.0,  0.0), 0.22, "flat"),
            ("holo",   "冲刺回启动区1",    math.pi,        (0.06,  0.00), (-1.0,  0.0), 0.14, "flat"),
            ("stop",   "启动区1停稳",      35),
        ]

    def reset(self):
        self.idx = 0
        self.stop_ticks = 0
        self.done = False
        self.active_keys = ""
        self.speed_cap = self.SPEED_MAP["default"]
        self.yaw_cap = self.YAW_MAP["default"]
        self._yaw_key = ""
        self._yaw_hold = 0
        self._yaw_cool = 0

    @property
    def current_label(self):
        if self.done or self.idx >= len(self.segments):
            return "全场完成"
        return self.segments[self.idx][1]

    def command(self, robot):
        if self.done or self.idx >= len(self.segments):
            self.active_keys = ""
            return np.zeros(3, dtype=np.float32)

        d = robot.d
        pos = d.qpos[:2]
        rot = d.xmat[robot.base].reshape(3, 3)
        yaw = float(math.atan2(rot[1, 0], rot[0, 0]))

        # 按进度推进航段
        while self.idx < len(self.segments):
            seg = self.segments[self.idx]
            kind = seg[0]
            if kind == "stop":
                break
            elif kind == "turn":
                if abs(_wrap(seg[2] - yaw)) <= seg[3]:
                    self.idx += 1
                    self._yaw_key = ""
                    self._yaw_hold = self._yaw_cool = 0
                    continue
                break
            elif kind == "center":
                tgt_xy = np.array(seg[2], float)
                des_yaw = seg[3]
                u = np.array([math.cos(des_yaw), math.sin(des_yaw)])
                n = np.array([-u[1], u[0]])
                lat_err = float(np.dot(tgt_xy - pos, n))
                yaw_err = _wrap(des_yaw - yaw)
                if abs(lat_err) <= seg[4] and abs(yaw_err) <= seg[5]:
                    self.idx += 1
                    self._yaw_key = ""
                    self._yaw_hold = self._yaw_cool = 0
                    continue
                break
            elif kind in ("gate", "holo"):
                tgt = np.array(seg[2] if kind == "gate" else seg[3], float)
                nrm = np.array(seg[3] if kind == "gate" else seg[4], float)
                nrm /= np.linalg.norm(nrm)
                tol = seg[4] if kind == "gate" else seg[5]
                dist = float(np.linalg.norm(tgt - pos))
                passed_plane = float(np.dot(pos - tgt, nrm)) >= -0.02 and dist < 0.25
                if dist <= tol or passed_plane:
                    self.idx += 1
                    continue
                break
            elif kind == "line":
                p0 = np.array(seg[2], float)
                p1 = np.array(seg[3], float)
                u = (p1 - p0) / np.linalg.norm(p1 - p0)
                rem = float(np.linalg.norm(p1 - p0) - np.dot(pos - p0, u))
                if rem <= seg[4]:
                    self.idx += 1
                    continue
                break

        if self.idx >= len(self.segments):
            self.done = True
            self.active_keys = ""
            return np.zeros(3, dtype=np.float32)

        seg = self.segments[self.idx]
        kind = seg[0]
        if self._yaw_hold > 0:
            self._yaw_hold -= 1
        if self._yaw_cool > 0:
            self._yaw_cool -= 1

        keys = set()
        spd = self.SPEED_MAP["default"]
        yw = self.YAW_MAP["default"]

        if kind == "stop":
            self.stop_ticks += 1
            if self.stop_ticks >= seg[2]:
                self.stop_ticks = 0
                if self.idx + 1 >= len(self.segments):
                    self.done = True
                else:
                    self.idx += 1
        elif kind == "turn":
            yw = self.YAW_MAP.get(seg[4], self.YAW_MAP["default"])
            err = _wrap(seg[2] - yaw)
            keys.add("Q" if err > 0 else "E")
        elif kind == "center":
            tgt_xy = np.array(seg[2], float)
            des_yaw = seg[3]
            u = np.array([math.cos(des_yaw), math.sin(des_yaw)])
            n = np.array([-u[1], u[0]])
            lat_err = float(np.dot(tgt_xy - pos, n))
            yaw_err = _wrap(des_yaw - yaw)
            yw = 0.60
            spd = self.SPEED_MAP["center"]
            if abs(yaw_err) > seg[5]:
                keys.add("Q" if yaw_err > 0 else "E")
            elif abs(lat_err) > seg[4]:
                keys.add("A" if lat_err > 0 else "D")
        elif kind == "holo":
            des_yaw = seg[2]
            tgt = np.array(seg[3], float)
            tag = seg[6]
            spd = self.SPEED_MAP.get(tag, self.SPEED_MAP["default"])
            yw = 0.65
            vec = tgt - pos
            bx = vec[0] * math.cos(yaw) + vec[1] * math.sin(yaw)
            by = -vec[0] * math.sin(yaw) + vec[1] * math.cos(yaw)
            if bx > 0.08:
                keys.add("W")
            elif bx < -0.15:
                keys.add("S")
            if by > 0.08:
                keys.add("A")
            elif by < -0.08:
                keys.add("D")
            if not keys:
                keys.add("W")
            yerr = _wrap(des_yaw - yaw)
            if self._yaw_hold == 0:
                if abs(yerr) > math.radians(8.5) and self._yaw_cool == 0:
                    self._yaw_key = "Q" if yerr > 0 else "E"
                    self._yaw_hold = 4
                    self._yaw_cool = 5
                elif abs(yerr) < math.radians(3.5) or (self._yaw_key == "Q" and yerr < 0) or (self._yaw_key == "E" and yerr > 0):
                    self._yaw_key = ""
            if self._yaw_key:
                keys.add(self._yaw_key)
        elif kind == "gate":
            tag = seg[5]
            spd = self.SPEED_MAP.get(tag, self.SPEED_MAP["default"])
            yw = self.YAW_MAP["default"]
            tgt = np.array(seg[2], float)
            vec = tgt - pos
            des = math.atan2(vec[1], vec[0])
            err = _wrap(des - yaw)
            if abs(err) < math.radians(52):
                keys.add("W")
            if abs(err) > math.radians(16):
                self._yaw_key = "Q" if err > 0 else "E"
                self._yaw_hold = max(self._yaw_hold, 4)
            elif self._yaw_hold == 0:
                if abs(err) > math.radians(7.0) and self._yaw_cool == 0:
                    self._yaw_key = "Q" if err > 0 else "E"
                    self._yaw_hold = 4
                    self._yaw_cool = 3
                elif abs(err) < math.radians(3.5) or (self._yaw_key == "Q" and err < 0) or (self._yaw_key == "E" and err > 0):
                    self._yaw_key = ""
            if self._yaw_key:
                keys.add(self._yaw_key)
        elif kind == "line":
            p0 = np.array(seg[2], float)
            p1 = np.array(seg[3], float)
            straight, tag = seg[5], seg[6]
            spd = self.SPEED_MAP.get(tag, self.SPEED_MAP["default"])
            yw = self.YAW_MAP["tap"] if straight else self.YAW_MAP["line"]
            u = (p1 - p0) / np.linalg.norm(p1 - p0)
            n = np.array([-u[1], u[0]])
            lat = float(np.dot(pos - p0, n))
            line_yaw = math.atan2(u[1], u[0])
            look = 1.40 if straight else 0.85
            des = line_yaw + math.atan2(-lat, look)
            err = _wrap(des - yaw)
            keys.add("W")
            trig = math.radians(4.0 if tag == "stones" else (5.5 if straight else 7.0))
            if self._yaw_hold == 0:
                if abs(err) > trig and self._yaw_cool == 0:
                    self._yaw_key = "Q" if err > 0 else "E"
                    self._yaw_hold = 4 if straight else 5
                    self._yaw_cool = 7 if straight else 4
                elif abs(err) < math.radians(2.2) or (self._yaw_key == "Q" and err < 0) or (self._yaw_key == "E" and err > 0):
                    self._yaw_key = ""
            if self._yaw_key:
                keys.add(self._yaw_key)

        self.active_keys = "".join(sorted(keys))
        self.speed_cap = spd
        self.yaw_cap = yw
        return keys_to_cmd(self.active_keys, spd, yw, robot.track.tile.flat.item())
