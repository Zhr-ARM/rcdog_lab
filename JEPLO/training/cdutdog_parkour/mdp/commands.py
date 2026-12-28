"""机身水平系 [vx, vy, wz]。速度单位 m/s，角速度单位 rad/s。"""

import math

import torch

from .curriculums import DIRECT, MAX_SPEED_LEVEL, OPERATOR, WAYPOINT, speed_limit
from .terminations import EPS

MAX_SPEED = 1.0  # 水平合速度上限，平地前后、左右都能达到
STICK_SPEED = 0.5  # 手柄默认档，按住提速键才用 MAX_SPEED
COURSE_SPEED = (0.5, 1.0)
GOAL_RADIUS = 0.5  # 官方航点切换半径（m）
BEND_RADIUS = 0.10  # L 形拐点要走到中心附近，避免提前切角
TURN_TOLERANCE = math.radians(12)
RESAMPLE_S = 4.0
MAX_YAW = 1.2
# 直接遥控保持 Viser 默认档，轻微纠偏靠短按 A/D 或 Q/E。
TAP_YAW = 0.6
YAW_THRESHOLD = math.radians(3)
SIDE_THRESHOLD = 0.04
DIAGONAL_SPEED = STICK_SPEED / math.sqrt(2)
# 按回合抽分区，区内只重采样速度和时长。两阶段的平地共用同一套比例。
STILL, LONGITUDINAL, ROTATION, LATERAL, MIXED = range(5)
FLAT_WEIGHTS = (10, 30, 15, 15, 30)


def limit_command(command, flat):
    """按水平合速度限幅，防止斜推超速。flat 为每个环境的布尔值。"""
    flat = torch.as_tensor(flat, dtype=torch.bool, device=command.device)
    vx, vy, wz = command.unbind(-1)
    vx = torch.where(flat, vx, vx.clamp_min(-0.4))
    vy = torch.where(flat, vy, vy.clamp(-0.4, 0.4))
    xy = torch.stack((vx, vy), -1)
    ratio = MAX_SPEED / xy.norm(dim=-1).clamp_min(MAX_SPEED)
    return torch.cat((xy * ratio[..., None], wz.clamp(-MAX_YAW, MAX_YAW)[..., None]), -1)


def joystick(stick, boost=False, deadzone=0.05, *, previous=None, dt=0.02, flat=None):
    """归一化摇杆 → 物理指令。指定 flat 后，障碍上提速也保留横移和后退限制。"""
    boost = torch.as_tensor(boost, dtype=torch.bool, device=stick.device)
    axes = stick.sign() * ((stick.abs() - deadzone) / (1 - deadzone)).clamp(0, 1)
    speed = torch.where(boost, MAX_SPEED, STICK_SPEED)
    axes[..., :2] *= speed[..., None]
    axes[..., 2] *= MAX_YAW
    target = limit_command(axes, boost if flat is None else flat)
    if previous is not None:
        # 可选切档平滑。两档满杆间过渡约 0.2 s，摇杆回中立即给零速目标。
        xy = target[..., :2]
        delta = xy - previous[..., :2]
        scale = (2.5 * dt / delta.norm(dim=-1, keepdim=True).clamp_min(1e-6)).clamp_max(1)
        moving = xy.norm(dim=-1, keepdim=True) > 0
        target[..., :2] = torch.where(moving, previous[..., :2] + scale * delta, xy)
    return target


def _sample_flat(mode, level):
    """为需要换段的平地环境生成指令、运动时长和点按时长。"""
    limit = speed_limit(level)
    yaw_limit = 0.6 + (MAX_YAW - 0.6) * level / MAX_SPEED_LEVEL
    kind, mag, rate, preset, sx, sy, sw, span, tap = torch.rand((9, len(mode)), device=mode.device)
    speed = 0.1 + (limit - 0.1) * mag
    turn = 0.1 + (yaw_limit - 0.1) * rate
    # 转速以连续采样为主，保留键盘的固定档位，1.2 rad/s 只在满级解锁。
    turn = torch.where(preset < 0.2, 0.6, turn)
    if level == MAX_SPEED_LEVEL:
        turn = torch.where(preset > 0.8, MAX_YAW, turn)
    turn = torch.where(sw < 0.5, -turn, turn)

    # 前后分区内，低速直行、随机前进、满速前进、随机后退各占 1/4。
    slow = (mode == LONGITUDINAL) & (kind < 0.25)
    low_speed = (2 + (mag * min(level + 1, 3)).floor()) / 10
    forward = torch.where(kind < 0.5, speed, torch.where(kind < 0.75, limit, -speed))
    vx = torch.where(slow, low_speed, forward) * (mode == LONGITUDINAL)
    side = torch.where(sy < 0.5, -speed, speed)
    vy = side * (mode == LATERAL)
    wz = turn * (mode == ROTATION)

    # 混合段：纵向+转向 50%、斜行 20%、横移+转向 15%、三轴 15%。
    mixed = mode == MIXED
    diagonal = (kind >= 0.5) & (kind < 0.7)
    side_turn = (kind >= 0.7) & (kind < 0.85)
    vx += torch.where(sx < 0.5, -speed, speed) * (mixed & ~side_turn)
    vy += side * (mixed & (kind >= 0.5))
    wz += turn * (mixed & ~diagonal)
    # 斜行时两轴平分合速度，低速课程也不能超限。
    scale = torch.where(mixed & (diagonal | (kind >= 0.85)), math.sqrt(0.5), 1.0)
    cmd = torch.stack((vx * scale, vy * scale, wz), 1)

    duration = torch.where(slow, 8 + 4 * span, 3 + 3 * span)
    duration = torch.where(mode == ROTATION, 2 + 3 * span, duration)
    duration = torch.where(mixed, 1 + 3 * span, duration)
    duration.masked_fill_(mode == STILL, torch.inf)
    # 部分混合段保持 vx，只点按一次转向或横移。松开后 vx 不能落入静止奖励死区。
    can_tap = mixed & (kind < 0.7) & (cmd[:, 0].abs() >= 0.1)
    pulse = torch.where(can_tap & (tap < 0.5), 0.1 + 0.8 * tap, 0.0)
    return cmd, duration, pulse


class Commands:
    """先重置地形，再重置指令。每个控制步只更新一次，奖励使用原来的 value。"""

    def __init__(self, tracker, *, flat_only=False):
        self.track = tracker
        self.flat_only = flat_only
        self.dt = tracker.dt
        n, device = tracker.num_envs, tracker.device
        self.ids = torch.arange(n, device=device)
        self.source = torch.zeros_like(self.ids)
        self.goal = torch.ones_like(self.ids)
        self.turning = torch.zeros_like(self.ids, dtype=torch.bool)
        self.delay = torch.zeros_like(self.ids)
        self.period = round(RESAMPLE_S / self.dt)
        self.ticks = torch.zeros_like(self.ids)
        self.speed = torch.zeros(n, device=device)
        self.cruise = torch.zeros_like(self.ids, dtype=torch.bool)
        self.stop_at = torch.zeros_like(self.ids)
        self.stop_steps = torch.zeros_like(self.ids)
        self.reaction = torch.zeros_like(self.ids)
        self.tap_at = torch.zeros_like(self.ids)
        self.tap_end = torch.zeros_like(self.ids)
        self.next_tap = torch.zeros_like(self.ids)
        self.tap = torch.zeros((n, 2), device=device)  # 直接遥控的 [横移, 转向]
        self.turn_offset = torch.zeros_like(self.speed)
        self.turn_angle = torch.full_like(self.speed, math.pi / 2)
        self.turn_rate = torch.ones_like(self.speed)
        self.distance = torch.zeros_like(self.speed)
        self.angle = torch.zeros_like(self.speed)
        self._flat_modes = torch.repeat_interleave(self.ids.new_tensor(FLAT_WEIGHTS), output_size=sum(FLAT_WEIGHTS))
        self.flat_mode = torch.zeros_like(self.ids)
        self.pause = torch.zeros_like(self.speed)
        self.pulse = torch.zeros_like(self.speed)
        self.hold = torch.zeros_like(self.speed)
        self.age = torch.zeros_like(self.speed)  # 当前摇杆指令已持续的时间
        self.still_steps = torch.zeros_like(self.ticks)  # 实际下发的连续零指令步数
        self.held = torch.zeros((n, 3), device=device)
        self.value = torch.zeros_like(self.held)
        self.history = torch.zeros((n, 5, 3), device=device)
        self.scale = self.value.new_tensor([2.0, 2.0, 0.25])

    def reset(self, ids, source):
        self.source[ids] = source
        self.goal[ids] = 1  # 第 0 个航点是出生位置
        self.turning[ids] = False
        self.delay[ids] = torch.randint_like(self.ids[ids], 5) * (source == OPERATOR)
        self.ticks[ids] = self.hold[ids] = self.age[ids] = 0
        draw = torch.randint_like(self.ids[ids], len(self._flat_modes))
        self.flat_mode[ids] = self._flat_modes[draw]
        self.pause[ids] = self.pulse[ids] = 0
        self.still_steps[ids] = 0
        self.distance[ids] = self.angle[ids] = 0
        if not self.flat_only:
            mode, offset, angle, rate = torch.rand((4, len(ids)), device=ids.device)
            # 直接遥控 30% 全程 W、60% 按偏差纠正、10% 入口停车后继续纠正。
            # 模拟操作手依旧一半固定档、一半变速。
            self.cruise[ids] = torch.where(source == DIRECT, mode < 0.30, mode < 0.50)
            self.turn_offset[ids] = (offset - 0.5) * 0.10
            self.turn_angle[ids] = math.pi / 2 + (angle - 0.5) * 0.12
            self.turn_rate[ids] = torch.where(rate < 0.5, 0.6, MAX_YAW)
        self.speed[ids] = self._speed(self.speed[ids], source, self.cruise[ids])
        if not self.flat_only:
            self._plan_course(ids, mode)
        self.held[ids] = self.value[ids] = self.history[ids] = 0

    def _plan_course(self, ids, mode):
        """开局只安排入口停车和反应延迟。方向键由行进中的实际偏差触发。"""
        t = self.track.tile
        duration, reaction = torch.rand((2, len(ids)), device=ids.device)
        # 所有来源各抽 10% 练停车。用已知起点距离、初始指令速度估算刹车时刻。
        stop = (mode >= 0.90) & t.full[ids] & ~t.flat[ids] & ~t.high_start[ids] & ~self.track.drill[ids]
        speed = self.speed[ids].clamp_min(COURSE_SPEED[0])
        self.speed[ids] = torch.where(stop, speed, self.speed[ids])
        approach = t.start[ids, 0] - t.spawn[ids, 0]
        self.stop_at[ids] = ((approach - 0.65).clamp_min(0) / speed / self.dt).round().long() * stop
        self.stop_steps[ids] = ((1 + 2 * duration) / self.dt).round().long() * stop

        self.reaction[ids] = ((0.10 + 0.04 * reaction) / self.dt).round().long()
        self.tap_at[ids] = self.tap_end[ids] = self.next_tap[ids] = 0
        self.tap[ids] = 0

    @staticmethod
    def _speed(like, source, cruise):
        # 航点保留官方 5% 停车。直接遥控始终按住同一档 W。
        speed = torch.empty_like(like).uniform_(*COURSE_SPEED)
        stop = torch.rand_like(like) >= 0.95
        operator = torch.where(cruise | stop, COURSE_SPEED[0], speed)
        moving = torch.where(source == DIRECT, STICK_SPEED, operator)
        return torch.where(source == WAYPOINT, speed.masked_fill(stop, 0), moving)

    def _waypoint(self, xy, yaw):
        """官方航点引导：把目标方向转到机身水平系，沿该方向分配平移速度。"""
        t = self.track.tile
        goals = t.goals
        target = goals[self.ids, self.goal]
        corner = t.bent & ((target - t.bend).abs() < EPS).all(1)
        distance = (target - xy).norm(dim=1)
        reached = torch.where(corner, distance <= BEND_RADIUS, distance < GOAL_RADIUS)
        advance = (self.source == WAYPOINT) & reached & ~self.turning
        self.turning |= advance & corner
        self.goal += advance
        self.goal.clamp_max_(goals.size(1) - 1)

        dx, dy = (goals[self.ids, self.goal] - xy).unbind(1)
        c, s = yaw.cos(), yaw.sin()
        x, y = c * dx + s * dy, c * dy - s * dx
        distance = torch.hypot(x, y)
        scale = self.speed / (distance + 1e-6)
        wz = torch.atan2(y, x).clamp(-1.0, 1.0)
        # 拐点只切换一次。按实际航向原地转向第二段（±Y），对准后再走。
        error = t.direction[:, 1] * (math.pi / 2) - yaw
        error = torch.atan2(error.sin(), error.cos())
        self.turning &= error.abs() >= TURN_TOLERANCE
        scale.masked_fill_(self.turning, 0)
        wz = torch.where(self.turning, error.sign(), wz)
        cmd = torch.stack((x * scale, y * scale, wz), 1)
        # 高墙等短地形的航点可能相距不到 0.5 m，只在终点收杆。
        finished = (self.goal == goals.size(1) - 1) & (distance < GOAL_RADIUS)
        return cmd.masked_fill(finished[:, None], 0)

    def _deviation(self, xy, yaw):
        """仅给模拟按键使用，误差不进入策略观测。正值表示需要向左修正。"""
        t = self.track.tile
        # 入口沿 +X，L 形出弯后沿 ±Y。
        outgoing = self.angle > 0
        sign = t.direction[:, 1]
        lateral = torch.where(outgoing, (xy[:, 0] - t.bend[:, 0]) * sign, t.start[:, 1] - xy[:, 1])
        error = outgoing * sign * (math.pi / 2) - yaw
        return lateral, torch.atan2(error.sin(), error.cos())

    def _operator(self, lateral, error):
        """模拟操作手可变速，也可同时横移和转向。"""
        # 小偏差不动杆。需要纠偏时点按一次，松开后再判断，避免一直微调。
        steer = error + 0.8 * lateral
        wz = steer.sign() * torch.where(steer.abs() < 0.22, 0.6, 1.2)
        wz.masked_fill_(steer.abs() < 0.04, 0)
        vy = (0.4 * lateral.sign()).masked_fill(lateral.abs() < 0.09, 0)
        return torch.stack((self.speed, vy, wz), 1)

    def _direct(self, lateral, error, blocked, to_bend):
        """固定按 W，先纠正朝向，再纠正位置。松键后重新观察，不预排反向按键。"""
        turn = error.abs() > YAW_THRESHOLD
        # 按当前朝向再走 0.3 秒就能回到中心附近时，避免多按一次横移。
        projected = lateral + STICK_SPEED * 0.3 * error.sin()
        side = ~turn & (lateral.abs() > SIDE_THRESHOLD) & (projected.abs() > 0.035)
        allowed = (self.source == DIRECT) & ~self.cruise & ~blocked
        # 反应延迟只作用于纠偏键。点按 80～100 ms，两次点按之间至少直行 240～320 ms。
        start = self.ticks + self.reaction
        width, gap = torch.rand((2, len(self.ids)), device=self.ids.device)
        end = start + ((0.08 + 0.02 * width) / self.dt).round().long()
        ready = end + ((0.24 + 0.08 * gap) / self.dt).round().long()
        # 预计按不完就要停车或拐弯时，保持 W，避免截成只有一两帧的短按。
        stopping = (self.ticks < self.stop_at) & (end > self.stop_at)
        distance = (end - self.ticks) * self.dt * STICK_SPEED
        corner = self.track.tile.bent & (self.angle == 0) & (to_bend <= distance + EPS)
        press = allowed & (turn | side) & (start >= self.next_tap) & ~stopping & ~corner
        keys = torch.stack((side * lateral.sign() * DIAGONAL_SPEED, turn * error.sign() * TAP_YAW), 1)
        self.tap = torch.where(press[:, None], keys, self.tap)
        self.tap_at = torch.where(press, start, self.tap_at)
        self.tap_end = torch.where(press, end, self.tap_end).masked_fill_(blocked, 0)
        self.next_tap = torch.where(press, ready, self.next_tap).masked_fill_(blocked, 0)

        active = allowed & (self.ticks >= self.tap_at) & (self.ticks < self.tap_end)
        vy, wz = (self.tap * active[:, None]).unbind(1)
        vx = torch.where(vy != 0, DIAGONAL_SPEED, STICK_SPEED)
        return torch.stack((vx, vy, wz), 1)

    def _flat(self, xy, yaw, level):
        """分区固定到回合结束。换向先停车，普通换段也保留少量松杆练习。"""
        t = self.track.tile
        ids = (t.flat & (self.hold <= 0)).nonzero().flatten()
        if len(ids):
            cmd, duration, pulse = _sample_flat(self.flat_mode[ids], level)
            reverse = (cmd * self.held[ids]).sum(1) < 0
            stop = (self.ticks[ids] > 0) & (reverse | (torch.rand_like(duration) < 0.15))
            self.pause[ids] = (0.6 + torch.rand_like(duration)) * stop
            self.held[ids], self.hold[ids], self.pulse[ids] = cmd, duration, pulse

        # 点按前后保持纵向速度，最后 0.5 秒松开纠偏按键。
        cmd = self.held.clone()
        outside = (self.hold > 0.5 + self.pulse) | (self.hold <= 0.5)
        cmd[:, 1:].masked_fill_(((self.pulse > 0) & outside)[:, None], 0)

        # 依据实际朝向判断是否正在向外走。距边界 0.5 m 时先停，再沿原轴反向。
        vx, vy = cmd[:, :2].unbind(1)
        c, s = yaw.cos(), yaw.sin()
        world = torch.stack((c * vx - s * vy, s * vx + c * vy), 1)
        near = xy.abs() >= t.boundary[:, None] - 0.5
        edge = (xy * world).masked_fill(~near, 0)
        outward = t.flat & (edge > EPS).any(1)
        # 角落里若正反两向都会出界，暂时收平移杆，保留转向和换段计时。
        corner = outward & (edge < -EPS).any(1)
        cmd[:, :2].masked_fill_(corner[:, None], 0)
        brake = outward & ~corner & (self.pause <= 0)
        self.held[:, :2] *= torch.where(brake, -1.0, 1.0)[:, None]
        self.pause.masked_fill_(brake, 0.6)
        stopped = self.pause > 0
        self.hold -= self.dt * (t.flat & ~stopped)
        self.pause = (self.pause - self.dt).clamp_min(0)
        return cmd.masked_fill_(stopped[:, None], 0)

    def _sticks(self, xy, yaw, speed_level, suspend_taps):
        """平地沿用原分区，障碍按来源生成按键，L 形拐弯优先。"""
        flat = self._flat(xy, yaw, speed_level)
        if self.flat_only:
            return flat
        t = self.track.tile
        operator = self.source == OPERATOR
        lateral, error = self._deviation(xy, yaw)
        sample = self._operator(lateral, error)
        pause = (torch.rand_like(yaw) < 0.03) & (self.stop_steps == 0)
        release = (self.held[:, 1:] != 0).any(1) | (self.held[:, 0] == 0)
        sample[:, 1:].masked_fill_(release[:, None], 0)
        sample.masked_fill_((pause & ~release)[:, None], 0)
        refresh = operator & (self.hold <= 0)
        self.held = torch.where(refresh[:, None], sample, self.held)
        draw = torch.rand_like(yaw)
        tap = (sample[:, 1:] != 0).any(1) | (sample[:, 0] == 0)
        interval = torch.where(tap, 0.08 + 0.12 * draw, 0.2 + 0.4 * draw)
        self.hold = torch.where(refresh, interval, self.hold) - self.dt * ~t.flat

        # L 形赛道只转一次。操作手看实际位置，直接遥控沿用指令里程和转角积分。
        x = torch.where(operator, xy[:, 0], t.spawn[:, 0] + self.distance - self.turn_offset)
        to_bend = t.bend[:, 0] - x
        at_bend = to_bend <= EPS
        remaining = torch.where(operator, math.pi / 2, self.turn_angle) - self.angle
        turning = t.bent & (self.source != WAYPOINT) & (at_bend | (self.angle > 0)) & (remaining > 1e-5)
        rate = turning * torch.where(operator, MAX_YAW, self.turn_rate)
        turn = torch.zeros_like(self.held)
        turn[:, 2] = rate * t.direction[:, 1]
        self.angle += rate * self.dt
        self.hold.masked_fill_(turning, 0)  # 出弯后立即按第二段重新纠偏
        # 停车、拐弯和离场时取消旧按键，起步后再按新方向判断偏差。
        blocked = t.flat | suspend_taps | turning | self.track.drill | (self.track.walk_steps > 0)
        remote = torch.where(operator[:, None], self.held, self._direct(lateral, error, blocked, to_bend))
        remote = torch.where(turning[:, None], turn, remote)
        return torch.where(t.flat[:, None], flat, remote)

    def step(self, root_pos_w, yaw, manual=None, *, speed_level=MAX_SPEED_LEVEL):
        """返回 [N,3] 物理指令。manual 是直接遥控的 [vx, vy, wz]，不经过自动纠偏。"""
        t = self.track.tile
        resample = (self.ticks > 0) & (self.ticks % self.period == 0)
        resample &= (self.source != DIRECT) & (self.ticks > self.stop_at + self.stop_steps)
        self.speed = torch.where(resample, self._speed(self.speed, self.source, self.cruise), self.speed)
        xy = root_pos_w[:, :2] - t.origin[:, :2]
        stop = (self.ticks >= self.stop_at) & (self.ticks < self.stop_at + self.stop_steps)
        sticks = self._sticks(xy, yaw, speed_level, stop | (manual is not None))
        direct = self.source == DIRECT
        if manual is not None:
            sticks = torch.where(direct[:, None], manual, sticks)

        # 摇杆沿用横移、后退限幅。航点使用完整方向向量，避免侧向分量被截短。
        guide = self._waypoint(xy, yaw)
        cmd = torch.where((self.source == WAYPOINT)[:, None], guide, limit_command(sticks, t.flat))
        practice = self.track.drill & ~(direct & (manual is not None))
        age = self.ticks * self.dt
        cmd[:, :2] *= torch.where(practice & (age < 0.6), 0.5, 1.0)[:, None]
        cmd.masked_fill_((practice & (age >= 1) & (age < 2))[:, None], 0)
        # 真手柄不插入任何停车或纠偏。停车期间计时器按实际零平移指令自动暂停。
        if manual is None and not self.flat_only:
            cmd.masked_fill_(stop[:, None], 0)
            # 通过后不再追最后一个航点，避免停在出口或转身往回走。
            walk = self.track.walk_steps > 0
            cmd[:, 0] = torch.where(walk, self.speed.clamp_min(COURSE_SPEED[0]), cmd[:, 0])
            cmd[:, 1:].masked_fill_(walk[:, None], 0)

        # 模拟操作手整条指令延迟 0–80 ms，直接遥控已在点按时处理反应时间，真手柄立即生效。
        self.history = self.history.roll(1, dims=1)
        self.history[:, 0] = cmd
        value = self.history[self.ids, self.delay]
        # 以实际下发的变化计时，停车、重新起步和点按结束后都重新留出加速时间。
        self.age = (self.age + self.dt).masked_fill((value != self.value).any(1) | (self.ticks == 0), 0)
        self.value = value
        self.still_steps = (self.still_steps + 1) * (self.value == 0).all(1)
        if manual is None:
            self.distance += direct * self.value[:, 0] * self.dt
        self.ticks += 1
        return self.value

    @property
    def observation(self):
        """只在这里缩放一次，航点和地形标签不输入策略。"""
        return self.value * self.scale
