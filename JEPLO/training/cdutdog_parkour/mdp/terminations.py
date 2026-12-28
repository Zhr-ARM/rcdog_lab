"""地形表、逐物理步接触判定、每个控制步的结算。所有坐标单位为米。"""

import math
from dataclasses import dataclass
from enum import IntEnum
from types import SimpleNamespace

import numpy as np
import torch

from ..terrains import SIZE
from .rewards import StoneLandings

EPS = 2e-5  # 扣除世界原点后的 float32 舍入误差
MAX_FOOT_CONTACTS = 16  # 每个环境、每只脚保留的接触点数
SURFACE_TOL = 0.006  # 支撑面高度容差（m）
MIN_FORCE = 0.1  # N，只过滤接触求解器的微小残差
# 侧装 MID-360 的高墙接触仿真初值。短时重撞和持续顶住分别判定。
LIDAR_IMPACT_N = 130.0
LIDAR_SUPPORT_N = 4.0
LIDAR_SUPPORT_S = 0.040
FLAT_FALL_S = 0.30  # 平地允许短暂倾斜和下蹲
FLAT_TILT_COS = math.cos(math.radians(40))
EXIT_MIN_S = 0.6
EXIT_MAX_S = 1.5
EXIT_WINDOW_S = 0.4
EXIT_TILT_COS = math.cos(math.radians(20))
LONG_APPROACH_M = 2.0
EXTRA_WALK_S = 0.6  # 部分回合稳定离场后继续走，仍受原来的 1.5 秒总时限约束
WALL_MARGIN = 0.5  # 墙前、墙后各留半米调整
# 每段最短时限（秒），平地不计时。
WAYPOINT_SECONDS = {"stones": 5, "gap": 5, "bridge": 3, "wall": 6, "tires": 4, "pit": 4, "flat": math.inf}


class Failure(IntEnum):
    NONE = 0
    FORBIDDEN = 1  # 禁区落脚
    OFF_ROUTE = 2  # 从侧面绕过、切角或退回入口
    MISSED = 3  # 离场时缺少必做动作
    FALL = 4
    BODY_SUPPORT = 5
    OUT_OF_BOUNDS = 6
    CONTACT_DATA = 7  # 接触数据异常或容量不足，不计入课程
    WAYPOINT_TIMEOUT = 8  # 有平移指令，但未按时通过下一条计时线
    LIDAR_COLLISION = 9  # 雷达或支架撞击、持续支撑
    UNSTABLE_EXIT = 10  # 四脚出场后未能恢复稳定步态


@dataclass
class Contacts:
    """足序见 assets.FOOT_LINK_NAMES。点/法线 [N,4,K,3]，力 [N,4,K]，无接触处力为零。"""

    points_w: torch.Tensor
    normals_w: torch.Tensor
    force: torch.Tensor
    invalid: torch.Tensor | None = None  # 每个环境一个布尔值


def read_contacts(views, physics_dt=0.005, max_points=MAX_FOOT_CONTACTS):
    """四个独立的 PhysX 足端视图，每个只过滤地形。每个视图须按环境编号排列。"""
    points, normals, forces, errors = [], [], [], []
    for view in views:
        force, point, normal, _, count, start = view.get_contact_data(dt=physics_dt)
        if count.shape[1] != 1 or len(force) == 0:
            raise ValueError("每只脚须设置一个地形过滤器和非零接触容量")
        count, start = count.long(), start.long()
        offset = torch.arange(max_points, device=count.device)
        index = (start + offset).clamp(0, len(force) - 1)
        # 无效槽位的内容可能来自上一个物理步。截断或整池用满时不能当成没有违规。
        bad = (count > max_points) | ((count > 0) & (start + count > len(force)))
        errors.append(bad[:, 0] | (count.sum() >= len(force)))
        points.append(point[index])
        # 传感器和地形的配对顺序可能相反，统一为朝上的支撑面法线。
        facing = normal[index]
        normals.append(torch.where(facing[..., 2:] < 0, -facing, facing))
        forces.append(force[index, 0].abs().masked_fill(offset >= count, 0))
    if len(points) != 4:
        raise ValueError("应按左前、右前、左后、右后提供四个接触视图")
    return Contacts(
        torch.stack(points, 1), torch.stack(normals, 1), torch.stack(forces, 1), torch.stack(errors, 1).any(1)
    )


def _timing_segments(info):
    """将航点换算成从出生点算起的里程，供计时和奖励共用。"""
    lengths = np.linalg.norm(np.diff(info.goals[:, :2], axis=0), axis=1)
    marks = np.r_[0.0, lengths.cumsum()]
    if info.name == "wall":
        # 墙内的密集航点合为一段，只有进、出这段时才重新计时。
        a, b = info.route[:, 0] - info.spawn[0] + [-WALL_MARGIN, WALL_MARGIN]
        marks = np.r_[marks[marks < a - EPS], a, b, marks[marks > b + EPS]]

    # 终点按原有的离场成功条件结算。预留两条高墙边界，便于不同地形并行。
    gates = np.full(len(info.goals), np.inf)
    distances = np.zeros(len(gates) + 1)
    gates[: len(marks) - 2] = marks[1:-1]
    distances[: len(marks) - 1] = np.diff(marks)
    return gates, distances


def _tile(info):
    """只在建图时执行。把不同地形的必踩面补齐到 8 个槽位。"""
    name = info.name
    boxes = info.valid_regions
    labels = list(boxes)
    if name == "stones":
        labels = ["start", *info.required_steps, "end"]
    start, bend, end = info.route[0], info.route[1], info.route[-1]
    direction = end - info.route[-2]
    direction = direction / np.linalg.norm(direction)
    length = np.linalg.norm(np.diff(info.route, axis=0), axis=1).sum()
    gates, distances = _timing_segments(info)

    # 只奖励入口和出口之间的航点。平地不加分，高墙只奖成功离场。
    entry = start[0] - info.spawn[0]
    reward_gates = (gates > entry + EPS) & (gates < entry + length - EPS)
    if name in ("flat", "wall"):
        reward_gates[:] = False

    rect = np.zeros((8, 4))
    height = np.zeros(8)
    required = np.zeros(8, dtype=bool)
    ramp = np.zeros(8, dtype=bool)
    ramp_normal = np.array([0.0, 0.0, 1.0])
    ramp_center = np.zeros(3)
    for k, label in enumerate(labels):
        rect[k] = boxes[label]
        height[k] = info.top_z.get(label, 0)
        required[k] = name != "flat"
        if label == "ramp":
            # 从高平台指向坡脚，旋转或镜像后仍能得到正确的坡面法线。
            mid = rect[k].reshape(2, 2).mean(0)
            downhill = mid - np.reshape(boxes["landing"], (2, 2)).mean(0)
            angle = math.radians(info.params["angle"])
            ramp_normal = np.r_[downhill / np.linalg.norm(downhill) * math.sin(angle), math.cos(angle)]
            ramp_center = np.r_[mid, info.top_z["landing"] / 2]
            ramp[k] = True

    return {
        "start": start,
        "bend": bend,
        "end": end,
        "direction": direction,
        "bent": len(info.route) == 3,
        "length": length,
        "half": info.width / 2,
        "boundary": info.width / 2 if name == "flat" else SIZE / 2,
        "spawn": info.spawn,
        "goals": info.goals[:, :2],
        "gates": gates,
        "reward_gates": reward_gates,
        "distances": distances,
        "min_seconds": WAYPOINT_SECONDS[name],
        "flat": name == "flat",
        "stones": name == "stones",
        "bridge": name == "bridge",
        # L0–L3 不考核边距，L4、L5 分别启用 1/3、2/3，L6 起全量启用。
        "stone_blend": np.clip((info.level - 3) / 3, 0, 1) if name == "stones" else 0.0,
        "wall": name == "wall",
        "pit": name == "pit",
        "tires": name == "tires",
        "full": info.section == "full",
        "gap": name == "gap",
        "rail": info.params.get("rail", 0.0),
        "high_start": info.spawn[2] > 0,
        "high_end": info.goals[-1, 2] > 0,
        "exit_height": info.goals[-1, 2],
        "rect": rect,
        "height": height,
        "required": required,
        "ramp": ramp,
        "ramp_first": "ramp" in boxes and info.reverse,
        "ramp_normal": ramp_normal,
        "ramp_center": ramp_center,
    }


class TerrainTable:
    """将 make_terrain_cfg 填好的 info_grid 和生成器的 terrain_origins 一次搬到设备。"""

    def __init__(self, info_grid, terrain_origins, device="cpu"):
        grid = np.asarray(info_grid, dtype=object)
        if grid.ndim != 2 or any(info is None for info in grid.flat):
            raise ValueError("请在地形生成完成后传入二维 info_grid")
        tiles = [_tile(info) for info in grid.flat]
        self.has_obstacles = any(not tile["flat"] for tile in tiles)
        self.has_stones = any(tile["stones"] for tile in tiles)
        self.has_lanes = any(tile["bridge"] or tile["tires"] for tile in tiles)
        self.data = {}
        for key in tiles[0]:
            values = np.stack([tile[key] for tile in tiles])
            dtype = torch.bool if values.dtype == bool else torch.float32
            self.data[key] = torch.as_tensor(values, dtype=dtype, device=device).reshape(
                *grid.shape, *values.shape[1:]
            )
        origin = torch.as_tensor(terrain_origins, device=device, dtype=torch.float32)
        if origin.shape != (*grid.shape, 3):
            raise ValueError("terrain_origins 应为 [行数, 列数, 3]")
        self.data["origin"] = origin


@dataclass
class Result:
    """success 供地形课程统计，terminated 和 truncated 供 PPO 区分失败与截断。"""

    success: torch.Tensor
    failed: torch.Tensor
    truncated: torch.Tensor
    eligible: torch.Tensor
    reason: torch.Tensor
    foot: torch.Tensor
    substep: torch.Tensor
    new_waypoints: torch.Tensor  # 本控制步首次通过的障碍内部航点数
    stone_reward: torch.Tensor | float = 0.0  # 本控制步的首次踩桩、边距和后脚跟随奖励
    lidar_touch: torch.Tensor | None = None  # 本回合有轻触且未触发雷达保护
    safe_progress: torch.Tensor | float = 0.0  # 桥和轮胎阵按安全支撑时的新增里程计分
    bridge_edge_penalty: torch.Tensor | float = 0.0  # 独木桥足端距桥边 < 6 cm 的连续近边软罚

    @property
    def terminated(self):
        return self.failed


class CourseTracker:
    """reset → 每物理步 observe → 每控制步 finish。只重置 ids 对应的行。"""

    def __init__(self, table, num_envs, dt=0.02, decimation=4, *, training=False):
        self.table = table
        self.training = training and table.has_obstacles
        self.num_envs = num_envs
        self.device = table.data["origin"].device
        self.dt, self.decimation = dt, decimation
        self._step = 0
        self.tile = SimpleNamespace(
            **{key: data.new_empty((num_envs, *data.shape[2:])) for key, data in table.data.items()}
        )
        self._gate_ids = torch.arange(self.tile.gates.shape[1], device=self.device)

        def zeros(*shape, dtype=torch.bool):
            return torch.zeros((num_envs, *shape), device=self.device, dtype=dtype)

        self.drill = zeros()
        self.entered = zeros(4)
        self._ramp_touched = zeros(4)
        self.exited = zeros(4)
        self.hit = zeros(8)
        self._stone_reward = zeros(dtype=torch.float32)
        self._landings = StoneLandings(num_envs, self.device) if table.has_stones else None
        self._safe_progress = zeros(dtype=torch.float32)
        self._bridge_edge_penalty = zeros(dtype=torch.float32)
        self.started = zeros()
        self._left_approach = zeros()  # 仅用于奖励，独立于比赛的逐脚过线判定
        self.turned = zeros()
        self.support = zeros(4)
        self.stable = zeros(dtype=torch.long)
        # 恢复时限、姿态和承重按物理步计数。滚动窗口按控制步存储，避免每步搬移。
        self.recovery = zeros(dtype=torch.long)
        self.long_exit = zeros()
        self.walk_steps = zeros(dtype=torch.long)  # 首次满足全部离场条件后才开始计数
        self._extra_walk = math.ceil(EXTRA_WALK_S / dt)
        hz = decimation / dt
        self._min_exit = math.ceil(EXIT_MIN_S * hz)
        self._max_exit = math.ceil(EXIT_MAX_S * hz)
        self._stable_exit = math.ceil(EXIT_WINDOW_S * hz)
        self._min_load = math.ceil(0.04 * hz)
        window = math.ceil(EXIT_WINDOW_S / dt)
        self._window_index = 0
        self._loads = zeros(window, 4, dtype=torch.int32)
        self._load_steps = zeros(4, dtype=torch.int32)
        self._rotation = zeros(window, dtype=torch.float32)
        self.lidar_touch = zeros()
        self.lidar_steps = zeros(dtype=torch.long)
        self._lidar_support_steps = math.ceil(LIDAR_SUPPORT_S * decimation / dt)
        self.flat_tilt_steps = zeros(dtype=torch.long)
        self.flat_low_steps = zeros(dtype=torch.long)
        self.flat_low_xy = zeros(2, dtype=torch.float32)
        self._flat_fall_steps = math.ceil(FLAT_FALL_S / dt)
        self.progress = zeros(dtype=torch.float32)
        self.segment = zeros(dtype=torch.long)
        self.move_steps = zeros(dtype=torch.long)
        self.command_distance = zeros(dtype=torch.float32)
        self.reason = zeros(dtype=torch.long)
        self.foot = zeros(dtype=torch.long)
        self.substep = zeros(dtype=torch.long)
        self._flat_exit = zeros()
        self._invalid = zeros()

    def reset(self, ids, rows, cols, drill=False):
        """只在控制步之间调用。返回本批出生点的世界坐标（尚未加机身高度）。"""
        for key, data in self.table.data.items():
            getattr(self.tile, key)[ids] = data[rows, cols]
        self.drill[ids] = drill
        if self.training:
            self._sample_transitions(ids)
        if self._landings is not None:
            self._landings.reset(ids)
        for state in (
            self.entered,
            self._ramp_touched,
            self.exited,
            self.hit,
            self._stone_reward,
            self._safe_progress,
            self._bridge_edge_penalty,
            self.started,
            self._left_approach,
            self.turned,
            self.support,
            self.stable,
            self.recovery,
            self.walk_steps,
            self._loads,
            self._load_steps,
            self._rotation,
            self.lidar_touch,
            self.lidar_steps,
            self.flat_tilt_steps,
            self.flat_low_steps,
            self.flat_low_xy,
            self.progress,
            self.segment,
            self.move_steps,
            self.command_distance,
            self.reason,
            self._flat_exit,
            self._invalid,
        ):
            state[ids] = 0
        self.foot[ids] = self.substep[ids] = -1
        return self.tile.origin[ids] + self.tile.spawn[ids]

    def _sample_transitions(self, ids):
        """仅混训随机延长接近段和离场段，各占 20%。不改共享地形表或障碍内部航点。"""
        t = self.tile
        course = t.full[ids] & ~t.flat[ids] & ~self.drill[ids]
        approach, exit_walk = torch.rand((2, len(ids)), device=self.device) < 0.2
        self.long_exit[ids] = course & exit_walk & ~t.high_end[ids]
        # 只把第一段加长，所有计时线仍位于原来的世界坐标。
        distance = t.start[ids, 0] - t.spawn[ids, 0]
        extra = (LONG_APPROACH_M - distance).clamp_min(0) * (course & approach & ~t.high_start[ids])
        t.spawn[ids, 0] -= extra
        t.goals[ids, 0, 0] -= extra
        t.gates[ids] += extra[:, None]
        t.distances[ids, 0] += extra

    def _fail(self, mask, reason):
        """锁存首次故障。下一个物理步即使脚已经抬起，也不能清除。"""
        first = mask & (self.reason == Failure.NONE)
        self.reason.masked_fill_(first, int(reason))
        self.substep.masked_fill_(first, self._step)
        return first

    def _surfaces(self, p, normal, touch):
        """返回逐点合法标记、本步踩中的目标和坡脚接缝处的地面点。"""
        t = self.tile
        x, y, z = p.unbind(-1)
        x0, y0, x1, y1 = t.rect[:, None, None].unbind(-1)
        inside = (
            (x[..., None] >= x0 - EPS)
            & (x[..., None] <= x1 + EPS)
            & (y[..., None] >= y0 - EPS)
            & (y[..., None] <= y1 + EPS)
        )
        inside &= t.required[:, None, None]
        top = (z[..., None] - t.height[:, None, None]).abs() < SURFACE_TOL
        top &= normal[..., 2, None] > 0.90
        n = t.ramp_normal[:, None, None]
        offset = ((p - t.ramp_center[:, None, None]) * n).sum(-1)
        slope = offset.abs() < SURFACE_TOL
        slope &= (normal * n).sum(-1) > 0.997
        # 坡脚与地面重叠。只忽略坡内、坡高不超过 6 mm 的水平地面点，不算踩中斜坡。
        ramp_z = z - offset / n[..., 2]
        seam = (inside & t.ramp[:, None, None]).any(-1) & (ramp_z <= SURFACE_TOL)
        seam &= (z.abs() <= SURFACE_TOL) & (normal[..., 2] > 0.9999)
        plane = torch.where(t.ramp[:, None, None], slope[..., None], top)
        # 胎孔、胎缝和坑内不平整填料都允许支撑。
        free = (t.pit | t.tires)[:, None, None]
        legal = inside & (plane | free[..., None])
        support = legal & touch[..., None]
        hit = support.any((1, 2))
        # observe 随后会更新整回合的 hit，先用旧记录识别首次接触。
        substep_dt = self.dt / self.decimation
        if self._landings is not None:
            self._stone_reward += self._landings.reward(t, p, support, hit & ~self.hit, substep_dt=substep_dt)
        if self.table.has_lanes:
            # 只看通道外侧边界，胎孔和胎间地面仍然合法。取所有有效支撑点中最小的余量。
            side = t.half[:, None, None] - (y - t.start[:, None, None, 1]).abs()
            margin = side.masked_fill(~support[..., 0], torch.inf).amin((1, 2))
            safe = (margin / 0.06).clamp(0, 1)
            self._lane_safety = safe.masked_fill(~((t.bridge | t.tires) & hit[:, 0]), 0)
            # 独木桥足端安全带软罚：任意支撑脚触点距桥边 < 6 cm 时按二次方连续扣分，引导四脚微收踩进桥心安全带。
            bridge_support = support[..., 0] & t.bridge[:, None, None]
            foot_side = side.masked_fill(~bridge_support, 0.06).amin(2)
            bridge_err = ((0.06 - foot_side) / 0.06).clamp(0, 1)
            self._bridge_edge_penalty += 1.5 * bridge_err.square().sum(1) * substep_dt

        # 砖木坑的两种材料由穿过拐点的对角线分开，护栏和隔板不计为踩中填料。
        delta = p[..., :2] - t.bend[:, None, None]
        diagonal = delta[..., 0] + (delta * t.direction[:, None, None]).sum(-1)
        fill = inside.any(-1) & touch & (z > 0) & (z < t.rail[:, None, None] - 0.005)
        hit[:, 0] = torch.where(t.pit, (fill & (diagonal < 0)).any((1, 2)), hit[:, 0])
        hit[:, 1] = torch.where(t.pit, (fill & (diagonal > 0)).any((1, 2)), hit[:, 1])
        return legal.any(-1), hit, seam

    def _contacts(self, contacts):
        t = self.tile
        p = contacts.points_w - t.origin[:, None, None, :]
        normal = contacts.normals_w
        force = contacts.force
        valid = torch.isfinite(p).all(-1) & torch.isfinite(normal).all(-1)
        self._invalid |= (~torch.isfinite(force) | ((force > MIN_FORCE) & ~valid)).any((1, 2))
        if contacts.invalid is not None:
            self._invalid |= contacts.invalid
        self._fail(self._invalid, Failure.CONTACT_DATA)

        # 判断每个真实触点，不能先求均值。竖直侧壁摩擦不算足底支撑。
        touch = (force > MIN_FORCE) & valid & (normal[..., 2] > 0.4)
        self.support = touch.any(2)
        legal, hit, seam = self._surfaces(p, normal, touch)
        x = p[..., 0]
        # 前后脚独立过线。已上桥的脚不能再踩入口地面，未上桥的后脚可以。
        before = x < t.start[:, None, None, 0] - EPS
        rel = p[..., :2] - t.end[:, None, None]
        direction = t.direction[:, None, None]
        beyond = (rel * direction).sum(-1) > EPS
        lateral = (rel[..., 0] * direction[..., 1] - rel[..., 1] * direction[..., 0]).abs()
        # 出口线外已落到平地。保留中心通道约束，同时给窄桥下桥后的自然站宽留出余量（至少 ±0.35 m）。
        # 障碍内部（~beyond）与机身路线（off_route）仍严格按 t.half 判定；回踩障碍内仍按原规则判定。
        exit_half = torch.maximum(t.half, t.half.new_tensor(0.35))[:, None, None]
        after = beyond & ((lateral <= exit_half + EPS) | (self.walk_steps[:, None, None] > 0))
        # 高墙允许前脚收回到墙前调整区重新落脚，仍不能踩出通道。
        retry = t.wall[:, None, None] & (x >= t.start[:, None, None, 0] - WALL_MARGIN - EPS)
        retry &= lateral <= t.half[:, None, None] + EPS
        approach = before & (~self.entered[..., None] | retry) & ~t.high_start[:, None, None]
        departure = after & ~t.high_end[:, None, None]
        # 跌到地面才触发禁区判定，碰到桥沿或桩的侧壁不算踩地。
        ground = touch & (p[..., 2] <= SURFACE_TOL) & (normal[..., 2] > 0.90) & ~seam
        bad = (ground & ~(approach | departure | legal)).any(2) & ~t.flat[:, None]
        first = self._fail(bad.any(1), Failure.FORBIDDEN)
        self.foot = torch.where(first, bad.long().argmax(1), self.foot)
        # 轮胎阵按脚判断。脚底横跨入口时，等全部有效支撑点过线后再锁定。
        crossed = (touch & ~before & (legal | ground)).any(2)
        straddles = (touch & before).any(2)
        lock = crossed & ~(t.tires[:, None] & straddles)
        # 反向上坡时，脚尖可能先碰坡、脚跟再触地。抬脚或整脚过线且深入 2.5 cm 后锁定。
        uphill = t.ramp_first[:, None]
        self._ramp_touched |= uphill & (touch & legal).any(2)
        clear = (touch & legal & (x > t.start[:, None, None, 0] + 0.025)).any(2)
        ramp_lock = self._ramp_touched & (~self.support | (clear & ~straddles))
        self.entered |= torch.where(uphill, ramp_lock, lock)
        exit_touch = touch & after & (legal | ground)
        self.exited |= exit_touch.any(2)
        if self.table.has_obstacles:
            # 任一支撑点离开入口前的地面就退出接近段，抬脚或退回也不重新启用。
            self._left_approach |= (touch & ~(before & ground)).any((1, 2))
            # 每脚合并所有合法支撑点的竖直分力，剔除擦边和微小接触。
            load = (force * normal[..., 2]).masked_fill(~exit_touch, 0).sum(2)
            self._load_steps += load > 5.0
        return hit

    def _check_flat_fall(self, root, gravity_z):
        """每控制步检查一次。持续侧倒或趴低后走不动，按原有翻倒处理。"""
        flat = self.tile.flat
        tilted = flat & (gravity_z > -FLAT_TILT_COS)
        self.flat_tilt_steps = (self.flat_tilt_steps + 1) * tilted

        # 机身低于 20 cm 且 0.3 秒内未挪出 3 cm。恢复高度或正常移动就重新计时。
        xy = root[:, :2]
        moved = (xy - self.flat_low_xy).square().sum(1) >= 0.03**2
        restart = (self.flat_low_steps == 0) | moved
        self.flat_low_xy = torch.where(restart[:, None], xy, self.flat_low_xy)
        self.flat_low_steps = (self.flat_low_steps.masked_fill(restart, 0) + 1) * flat * (root[:, 2] < 0.20)
        self._fail(torch.maximum(self.flat_tilt_steps, self.flat_low_steps) >= self._flat_fall_steps, Failure.FALL)

    def observe(self, root_pos_w, feet_pos_w, contacts, gravity_b, body_support, lidar_force):
        """每个物理步检查足端、机身和雷达。lidar_force 为雷达和支架中较大的接触力（N）。"""
        t = self.tile
        root = root_pos_w - t.origin
        xy = root[:, :2]
        self._invalid |= ~torch.isfinite(lidar_force)
        hit = self._contacts(contacts)

        # 连续计时跨控制步，卸力即清零。轻触只记一次，随后升级为碰撞时不重复计。
        self.lidar_steps = (self.lidar_steps + 1) * (lidar_force >= LIDAR_SUPPORT_N)
        collision = (lidar_force >= LIDAR_IMPACT_N) | (self.lidar_steps >= self._lidar_support_steps)
        self.lidar_touch |= (lidar_force > MIN_FORCE) & (self.reason == Failure.NONE)
        self.lidar_touch &= ~collision
        self._fail(collision, Failure.LIDAR_COLLISION)
        self._fail(gravity_b[:, 2] > -0.07, Failure.FALL)
        self._fail(body_support, Failure.BODY_SUPPORT)
        # 平地正常走出地块只截断。障碍越界或跌出地面仍算失败。
        outside = (xy.abs() > t.boundary[:, None]).any(1)
        self._flat_exit |= outside & t.flat
        self._fail((outside & ~t.flat) | (root[:, 2] < -0.1), Failure.OUT_OF_BOUNDS)
        if self._step == self.decimation - 1:
            self._check_flat_fall(root, gravity_b[:, 2])

        # 地形生成器已把所有入口转向 +X。L 形第二段可能向左，也可能向右。
        s = xy[:, 0] - t.start[:, 0]
        d = xy - t.bend
        outgoing = (d * t.direction).sum(1)
        end_dist = ((xy - t.end) * t.direction).sum(1)
        self.started |= s >= 0
        in_corner = (d.abs() <= t.half[:, None] + EPS).all(1)
        self.turned |= t.bent & in_corner
        first_lane = (d[:, 1].abs() <= t.half + EPS) & (~t.bent | (d[:, 0] <= t.half + EPS))
        next_lane = self.turned & (d[:, 0].abs() <= t.half + EPS) & (outgoing >= -t.half)
        retreat = (s < -EPS) & ~(t.wall & (s >= -WALL_MARGIN - EPS))
        off = self.started & (retreat | ~(first_lane | next_lane))
        off &= ~((self.walk_steps > 0) & (end_dist > 0))
        self._fail(off & ~t.flat, Failure.OFF_ROUTE)

        # L 形拐角按对角线切换投影方向。只记最远进度，来回过线不能刷新时限。
        past_bend = self.turned & (d[:, 0] + outgoing >= 0)
        along = torch.where(t.bent & ~past_bend, d[:, 0].clamp_max(0), outgoing)
        distance = t.bend[:, 0] - t.spawn[:, 0] + along
        if self.table.has_lanes:
            # 只奖入口到出口之间的新增里程。原地停留、倒退和重复走同一段都不加分。
            entry = t.start[:, 0] - t.spawn[:, 0]
            advance = (distance.minimum(entry + t.length) - self.progress.maximum(entry)).relu()
            self._safe_progress += self._lane_safety * advance / t.length
        self.progress = torch.maximum(self.progress, distance)

        # 高墙允许攀过或跳过。必须从有效宽度内、墙顶上方跨过中线。
        above = (s >= t.length / 2) & (end_dist <= 0) & (root[:, 2] > t.height[:, 0])
        hit[:, 0] = torch.where(t.wall, above, hit[:, 0])
        hit &= (self.reason == Failure.NONE)[:, None]
        self.hit |= hit

        # 离场需要机身和四足都过线，每只脚至少在出口侧支撑过一次。
        feet = feet_pos_w[..., :2] - t.origin[:, None, :2]
        feet_out = ((feet - t.end[:, None]) * t.direction[:, None]).sum(2) > 0
        out = (end_dist > 0) & (feet_out & self.exited).all(1) & ~t.flat
        complete = (self.hit | ~t.required).all(1) & (~t.bent | self.turned)
        self._fail(out & ~complete, Failure.MISSED)
        if self.table.has_obstacles:
            # 首次完整出场后只计时一次。退回或倾斜会打断稳定窗口，不能刷新总时限。
            self.recovery += (self.recovery > 0) | (out & complete)
            steady = out & complete & (gravity_b[:, 2] < -EXIT_TILT_COS)
            self.stable = (self.stable + 1) * steady
        self._step += 1

    def approach_weight(self, root_pos_w, stopped):
        """返回入口平地奖励权重，以及允许约束站姿的停车环境。"""
        t = self.tile
        distance = t.start[:, 0] - (root_pos_w[:, 0] - t.origin[:, 0])
        safe = ~(t.flat | t.high_start | self.started | self._left_approach | self.lidar_touch)
        safe &= (distance > EPS) & (self.reason == Failure.NONE)
        # 行走时从 0.8 m 到 0.4 m 逐渐放开姿态。停稳且四脚都在平地时恢复全量。
        weight = ((distance - 0.4) / 0.4).clamp(0, 1)
        parked = safe & stopped & self.support.all(1)
        return (weight * safe).masked_fill(parked, 1.0), parked

    @property
    def recovery_weight(self):
        """纯平地全量启用。完全离场后才逐渐恢复平地奖励。"""
        return (self.recovery / self._min_exit).clamp_max(1).masked_fill(self.tile.flat, 1.0)

    def _finish_exit(self, angular_velocity):
        """按最近 0.4 秒的支撑、倾角和横滚俯仰角速度判定。允许交替落脚。"""
        if not self.table.has_obstacles:
            return torch.zeros_like(self.tile.flat)

        i = self._window_index
        self._loads[:, i] = self._load_steps
        self._load_steps.zero_()
        self._rotation[:, i] = angular_velocity[:, :2].square().sum(1)
        self._window_index = (i + 1) % self._rotation.size(1)

        loaded = (self._loads.sum(1) >= self._min_load).all(1)
        quiet = self._rotation.mean(1) <= 1.5**2
        ready = (self.recovery >= self._min_exit) & (self.stable >= self._stable_exit) & loaded & quiet
        self._fail((self.recovery >= self._max_exit) & ~ready, Failure.UNSTABLE_EXIT)
        return ready

    def _update_waypoints(self, command):
        """统计新航点，按实际下发的平移速度计时。停车、原地转向时暂停。"""
        t = self.tile
        # progress 只增不减。排除上一拍已过的线，一次跨过多个航点也能逐个计分。
        passed = self.progress[:, None] + EPS >= t.gates
        new = passed & (self._gate_ids >= self.segment[:, None])
        new_waypoints = (new & t.reward_gates).sum(1)
        segment = passed.sum(1)
        advanced = segment > self.segment
        self.segment = segment
        speed = command[:, :2].norm(dim=1)
        self.move_steps += speed > 0
        self.command_distance += speed * self.dt
        self.move_steps.masked_fill_(advanced, 0)
        self.command_distance.masked_fill_(advanced, 0)

        # 等价于 max(地形最短时限, 2 × 段长 / 平均指令速度)，中途变速也适用。
        length = t.distances.gather(1, segment[:, None]).squeeze(1)
        expired = (self.move_steps * self.dt >= t.min_seconds) & (self.command_distance + EPS >= 2 * length)
        return new_waypoints, expired

    def finish(self, timeout, command, angular_velocity):
        """每控制步结算一次。失败优先，成功和超时同一步发生时仍算通过。"""
        if self._step != self.decimation:
            raise RuntimeError(f"应采集 {self.decimation} 个物理步，实际 {self._step} 个")
        ready = self._finish_exit(angular_velocity)
        # 延长回合也只在最后结算一次。结束时仍须稳定，不延长原有恢复时限。
        self.walk_steps += (self.walk_steps > 0) | (self.long_exit & ready)
        continuing = self.long_exit & (self.walk_steps <= self._extra_walk) & (self.recovery < self._max_exit)
        ready &= ~continuing | timeout
        new_waypoints, expired = self._update_waypoints(command)
        # 保留本步已发生的违规，刚好通过或正常回合到时也不追加超时惩罚。
        late = expired & (self.recovery == 0) & ~timeout & (self.reason == Failure.NONE)
        self.reason.masked_fill_(late, int(Failure.WAYPOINT_TIMEOUT))
        failed = (self.reason != Failure.NONE) & ~self._invalid
        success = ready & ~failed & ~self._invalid
        truncated = (success | timeout | self._flat_exit | self._invalid) & ~failed
        # 结束回合的这一拍只结算成功或失败，不发航点奖和踩桩奖。
        new_waypoints.masked_fill_(failed | truncated, 0)
        stone_reward = self._stone_reward.masked_fill(failed | truncated, 0)
        self._stone_reward.zero_()
        safe_progress = self._safe_progress.masked_fill(failed | truncated, 0)
        self._safe_progress.zero_()
        bridge_edge_penalty = self._bridge_edge_penalty.masked_fill(failed | truncated, 0)
        self._bridge_edge_penalty.zero_()
        # 整项越障才参与课程。传感器异常只重置，不能计作失败或成功。
        course = self.tile.full & ~self.tile.flat & ~self.drill & ~self._invalid
        eligible = course & (failed | truncated)
        self._step = 0
        return Result(
            success,
            failed,
            truncated,
            eligible,
            self.reason.clone(),
            self.foot.clone(),
            self.substep.clone(),
            new_waypoints,
            stone_reward,
            self.lidar_touch.clone(),
            safe_progress,
            bridge_edge_penalty,
        )
