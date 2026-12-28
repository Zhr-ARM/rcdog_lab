"""用精确三角网格生成比赛地形。只在砖木坑内部使用局部高度场。"""

import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter

from .terrain_cfg import COURSES, FLAT_SIZE, LEVELS, SIZE, VARIANTS, dimensions
from .terrain_info import TerrainInfo


def _box(rect, height):
    """实体从地面 z=0 延伸到指定高度。"""
    x0, y0, x1, y1 = rect
    box = trimesh.creation.box([x1 - x0, y1 - y0, height])
    return box.apply_translation([(x0 + x1) / 2, (y0 + y1) / 2, height / 2])


def _block(parts, info, label, rect, height):
    # 网格、落脚范围、顶面高度共用同一份尺寸。
    parts[label] = _box(rect, height)
    info.valid_regions[label] = rect
    info.top_z[label] = height


def _stones(parts, info, p):
    w, length, h = p["platform"], p["length"], p["height"]
    k = w / 0.80
    info.route, info.width = [(0, 0), (length, 0)], w
    info.required_steps = tuple(f"stone_{i}" for i in range(1, 7))
    zones = info.valid_regions
    zones["start"] = (0, -w / 2, w, w / 2)
    zones["end"] = (length - w, -w / 2, length, w / 2)

    # 同侧桩心相距 60 cm。首尾两对踏板从平台边缘逐渐缩回比赛位置。
    dx, dy = (0.60 * k - p["gap"]) / 2, p["side"] / 2
    for i, label in enumerate(info.required_steps):
        x = (1.0 + 0.30 * i) * k
        y = (-1) ** i * w / 4
        # 比赛时，靠近同一端平台的两个桩距平台分别为 10 cm 和 40 cm。
        end_gap = (0.10 if i in (0, 5) else 0.40) * k * p["end_fraction"]
        left = w + end_gap if i < 2 else x - dx
        right = length - w - end_gap if i >= 4 else x + dx
        zones[label] = (left, y - dy, right, y + dy)
    info.top_z = dict.fromkeys(zones, h)

    # 连续踏面用整块碰撞体，避免内部接缝。六个必踩区域仍分别判定。
    if info.level == 0:
        parts["deck"] = _box((0, -w / 2, length, w / 2), h)
    elif info.level == 1:
        for key in ("start", "end"):
            parts[key] = _box(zones[key], h)
        for key, y in (("left", w / 4), ("right", -w / 4)):
            parts[key] = _box((w, y - dy, length - w, y + dy), h)
    else:
        for key, rect in zones.items():
            parts[key] = _box(rect, h)


def _gap(parts, info, p):
    w, d, h = p["width"], p["tread"], p["rise"]
    info.width = w
    # 分段练习在平台一侧留 2 m 平台，供单独出生和收步。完整关卡保留比赛尺寸。
    if info.section == "crossing":
        g = p["gap"]
        info.route = [(0, 0), (g, 0)]
        _block(parts, info, "takeoff", (-2, -w / 2, 0, w / 2), 3 * h)
        _block(parts, info, "landing", (g, -w / 2, g + 2, w / 2), 3 * h)
        return

    if info.section != "ramp":
        for i in range(2):
            _block(parts, info, f"step_{i + 1}", (i * d, -w / 2, (i + 1) * d, w / 2), (i + 1) * h)
        top_length = 2 if info.section == "stairs" else w
        _block(parts, info, "step_3", (2 * d, -w / 2, 2 * d + top_length, w / 2), 3 * h)
        info.required_steps = ("step_1", "step_2", "step_3")
        if info.section == "stairs":
            info.route = [(0, 0), (2 * d, 0)]
            return

    run = 3 * h / np.tan(np.deg2rad(p["angle"]))
    if info.section == "ramp":
        x, y = 0, 0
        info.route = [(w / 2, 0), (w / 2, run)]
        _block(parts, info, "landing", (0, -2, w, 0), 3 * h)
    else:
        x, y = 2 * d + w + p["gap"], w / 2
        info.route = [(0, 0), (x + w / 2, 0), (x + w / 2, y + run)]
        _block(parts, info, "landing", (x, -w / 2, x + w, w / 2), 3 * h)
        if p["gap"] == 0:
            # L0、L1 共用连续的碰撞面，仍分开记录第三级台阶和对岸平台。
            del parts["step_3"]
            parts["landing"] = _box((2 * d, -w / 2, x + w, w / 2), 3 * h)
    # 斜坡由两个直角三角形截面围成，坡脚与地面齐平。
    info.valid_regions["ramp"] = (x, y, x + w, y + run)
    profile = [(y, 0), (y + run, 0), (y, 3 * h)]
    points = [[u, y, z] for u in (x, x + w) for y, z in profile]
    parts["ramp"] = trimesh.convex.convex_hull(np.array(points))


def _tires(parts, info, p):
    d, r, h = p["outer"], p["inner"] / 2, p["height"]
    info.route, info.width = [(0, 0), (4 * d, 0)], 2 * d
    info.valid_regions["array"] = (0, -d, 4 * d, d)
    # 旋转带倒角的封闭截面，内孔和轮胎之间都保留真实地面。
    R = d / 2
    a = min((R - r) / 4, h / 4)
    profile = [
        (r + a, 0),
        (R - a, 0),
        (R, a),
        (R, h - a),
        (R - a, h),
        (r + a, h),
        (r, h - a),
        (r, a),
        (r + a, 0),
    ]
    tire = trimesh.creation.revolve(profile, sections=40)
    for i in range(4):
        for j in range(2):
            center = [(i + 0.5) * d, (j - 0.5) * d, 0]
            parts[f"tire_{2 * i + j + 1}"] = tire.copy().apply_translation(center)


def _pit(parts, info, p, rng):
    w, h, t = p["width"], p["rail"], 0.025
    info.route, info.width = [(0, 0), (1.5 * w, 0), (1.5 * w, 1.5 * w)], w
    info.valid_regions.update(first=(0, -w / 2, 2 * w, w / 2), second=(w, w / 2, 2 * w, 1.5 * w))

    # 以左下角为原点铺一张连续三角网，裁去左上角。两种填料沿拐角对角线分开。
    n = 20
    i, j = np.mgrid[0 : 2 * n + 1, 0 : 2 * n + 1]
    noise = rng.uniform(-1, 1, i.shape)
    bark = gaussian_filter(noise, 1.5)
    bark /= np.max(np.abs(bark))
    z = h * 0.65 + p["roughness"] / 2 * np.where(i + j <= 2 * n, noise, bark * 0.5)
    vertices = np.stack((i * w / n, j * w / n - w / 2, z), axis=-1).reshape(-1, 3)
    ids = np.arange(i.size).reshape(i.shape)
    a, b, c, e = ids[:-1, :-1], ids[1:, :-1], ids[:-1, 1:], ids[1:, 1:]
    keep = (i[:-1, :-1] >= n) | (j[:-1, :-1] < n)
    faces = np.stack([a, b, c, b, e, c], axis=-1)[keep].reshape(-1, 3)
    parts["fill"] = trimesh.Trimesh(vertices, faces)
    parts["fill"].remove_unreferenced_vertices()
    # 可视化与材料标记也采用同一条对角线。先记录再旋转，反向训练时材料不会互换。
    centers = parts["fill"].triangles_center
    parts["fill"].face_attributes["brick"] = centers[:, 0] + centers[:, 1] < 1.5 * w

    # 六段围栏也包含进出口的矮边，中央隔板连接内外拐角。
    walls = [
        (0, 0, 2 * w, t),
        (2 * w - t, t, 2 * w, 2 * w),
        (w, 2 * w - t, 2 * w - t, 2 * w),
        (w, w - t, w + t, 2 * w - t),
        (0, w - t, w, w),
        (0, t, t, w - t),
    ]
    for k, (x0, y0, x1, y1) in enumerate(walls):
        parts[f"rail_{k}"] = _box((x0, y0 - w / 2, x1, y1 - w / 2), h)
    length = np.sqrt(2) * (w - t)
    divider = _box((-length / 2, -t / 2, length / 2, t / 2), h)
    divider.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 4, [0, 0, 1]))
    parts["divider"] = divider.apply_translation([1.5 * w, 0, 0])


def _place(parts, info, reverse, mirror):
    """地块居中。反向时交换进出口，再旋转到初始朝向 +X，最后按需左右镜像。"""
    path = np.asarray(info.route, dtype=float)
    bounds = np.array(list(info.valid_regions.values()))
    center = (bounds[:, :2].min(0) + bounds[:, 2:].max(0)) / 2
    if reverse:
        if info.name == "stones":
            for mapping in (parts, info.valid_regions):
                if "start" in mapping:  # L0 的起终点共用同一整块踏面
                    mapping["start"], mapping["end"] = mapping["end"], mapping["start"]
        path = path[::-1]
        info.required_steps = info.required_steps[::-1]
    direction = path[1] - path[0]
    x, y = direction / np.linalg.norm(direction)
    rotation = np.array([[x, y], [-y, x]])
    if mirror:
        rotation[1] *= -1
    transform = np.eye(4)
    transform[:2, :2], transform[:2, 3] = rotation, -rotation @ center
    for mesh in parts.values():
        mesh.apply_transform(transform)
    for key, rect in info.valid_regions.items():
        corners = (np.reshape(rect, (2, 2)) - center) @ rotation.T
        info.valid_regions[key] = np.r_[corners.min(0), corners.max(0)]
    info.route = (path - center) @ rotation.T
    info.reverse, info.mirror = reverse, mirror


def _goals(info, parts, distance, count):
    """引导机身沿通道中心走，必踩面独立记录。拐点必须保留，避免切角。"""
    route = info.route.copy()
    route[0, 0] -= distance
    direction = route[-1] - route[-2]
    route[-1] += direction / np.linalg.norm(direction) * 1.1
    if len(route) == 2:
        xy = np.linspace(*route, count)
    else:
        start, bend, end = route
        lengths = np.linalg.norm(np.diff(route, axis=0), axis=1)
        k = int(np.clip(round((count - 1) * lengths[0] / lengths.sum()), 1, count - 2))
        xy = np.vstack([np.linspace(start, bend, k, endpoint=False), np.linspace(bend, end, count - k)])
    # 从正上方向网格求交。航点只是方向参考，落在两桩之间也不会生成虚拟踏板。
    origins = np.column_stack([xy, np.ones(count)])
    mesh = trimesh.util.concatenate(list(parts.values()))
    hits, ids, _ = mesh.ray.intersects_location(origins, np.tile([0, 0, -1], (count, 1)), multiple_hits=False)
    goals = np.column_stack([xy, np.zeros(count)])
    if len(ids):  # 薄墙的航点可能全在两侧平地
        goals[ids, 2] = hits[:, 2]
    return goals


def make_terrain(
    name,
    level=8,
    *,
    seed=2027,
    reverse=False,
    mirror=False,
    distance=1.1,
    num_goals=8,
    section="full",
    size=SIZE,
):
    """生成单块地形，返回 {部件名: Trimesh} 和 TerrainInfo。无需启动 Isaac Sim。"""
    if num_goals < 3 or not 0.8 <= distance <= 1.4:
        raise ValueError("至少需要 3 个航点，起点距入口应为 0.8–1.4 m")
    if section != "full" and (name != "gap" or section not in ("stairs", "crossing", "ramp")):
        raise ValueError("仅 gap 支持分段：stairs、crossing、ramp")
    rng = np.random.default_rng(seed)
    p = dimensions(name, level, rng)
    info = TerrainInfo(name, level, p, section=section)
    parts = {}
    if name == "stones":
        _stones(parts, info, p)
    elif name == "gap":
        _gap(parts, info, p)
    elif name == "tires":
        _tires(parts, info, p)
    elif name == "pit":
        _pit(parts, info, p, rng)
    elif name in ("bridge", "wall"):
        length = p["length"] if name == "bridge" else p["thickness"]
        w = p["width"]
        info.route, info.width = [(0, 0), (length, 0)], w
        _block(parts, info, name, (0, -w / 2, length, w / 2), p["height"])

    half = size / 2
    ground = (-half, -half, half, half)
    if name == "flat":
        info.route, info.width = np.array([[0, 0], [3, 0]]), size
        info.valid_regions["flat"] = ground
        info.goals = np.linspace([0, 0, 0], [3, 0, 0], num_goals)
    else:
        _place(parts, info, reverse, mirror)
        info.goals = _goals(info, parts, distance, num_goals)
    parts["ground"] = _box(ground, 0.05).apply_translation([0, 0, -0.05])
    return parts, info


def jeplo_terrain(difficulty, cfg, num_goals):
    """JEPLO 子地形接口。配置文件可按模块名重新找到此函数。"""
    row = round(difficulty * (LEVELS - 1))
    reverse, mirror, distance = VARIANTS[cfg.variant]
    seed = None if cfg.seed is None else [cfg.seed, row, cfg.column]
    size = cfg.size[0]
    parts, info = make_terrain(
        cfg.kind,
        row,
        seed=seed,
        reverse=reverse,
        mirror=mirror,
        distance=distance,
        num_goals=num_goals,
        size=size,
    )
    cfg.record(row, info)
    # 网格和原点以地块左下角为零点。航点相对原点，高度以格为单位。
    origin = np.array([size / 2, size / 2, 0.0])
    meshes = [mesh.apply_translation(origin) for mesh in parts.values()]
    heights = np.rint(info.goals[:, 2] / cfg.vertical_scale).astype(np.int16)
    edge = info.edge_mask(cfg.horizontal_scale, size)
    return meshes, origin, info.goals[:, :2], heights, edge, np.zeros_like(edge), np.zeros(num_goals)


def make_terrain_cfg(seed=2027, include_flat=True, *, flat_only=False):
    """在 AppLauncher 启动后调用。返回官方配置和在生成时填充的 [行, 列] 区域表。"""
    from go2_parkour.terrain.parkour_terrain_generator import ParkourTerrainGenerator
    from go2_parkour.terrain.parkour_terrain_generator_cfg import (
        ParkourSubTerrainBaseCfg,
        ParkourTerrainGeneratorCfg,
    )
    from isaaclab.utils import configclass

    # 官方生成器会复制配置。让每张地图拥有自己的记录表，不共享全局状态。
    @configclass
    class ColumnCfg(ParkourSubTerrainBaseCfg):
        kind: str = "flat"
        column: int = 0
        variant: int = 0
        function = jeplo_terrain

        def record(self, row, info):
            table[row, self.column] = info

    columns = [(name, i) for name in COURSES for i in range(len(VARIANTS))]
    size = FLAT_SIZE if flat_only else SIZE
    if flat_only:
        # 保留多行等大的平地，分散出生位置。行号不代表速度等级。
        columns = [("flat", 0)]
    elif include_flat:
        columns.append(("flat", 0))
    table = np.full((LEVELS, len(columns)), None, dtype=object)
    sub = {}
    for col, (name, i) in enumerate(columns):
        key = "parkour_flat" if name == "flat" else f"{name}_{i}"
        sub[key] = ColumnCfg(kind=name, column=col, variant=i, proportion=1.0, size=(size, size))
    cfg = ParkourTerrainGeneratorCfg(
        class_type=ParkourTerrainGenerator,
        seed=seed,
        size=(size, size),
        border_width=2.0,
        num_rows=LEVELS,
        num_cols=len(columns),
        num_goals=8,
        sub_terrains=sub,
        curriculum=True,
        random_difficulty=False,
        horizontal_scale=0.08,
        vertical_scale=0.005,
    )
    return cfg, table
