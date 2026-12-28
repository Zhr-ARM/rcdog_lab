"""纯平地按学生速度跟踪升级。混合训练按固定配额分配项目，独立升降地形等级。"""

from collections import deque
from copy import deepcopy

import torch

from ..terrains import COURSES, LEVELS, VARIANTS, WEIGHTS
from .terminations import Failure

WAYPOINT, OPERATOR, DIRECT = range(3)
_STATE_KEYS = ("course", "level", "attempts", "wins")
# 每一行依次是航点引导、模拟操作手、直接遥控的比例。
SOURCE_PROBS = ((0.6, 0.3, 0.1), (0.3, 0.4, 0.3), (0.1, 0.3, 0.6))
WINDOW = 250  # 每 250 轮检查一次，样本不足时延长统计窗口
MIN_TRIALS = 100
REPORT_ITERS = 500
SPEED_ITERS = 100  # 纯平地每 100 轮独立评估一次，L0 到 L8 最快 800 轮
MAX_SPEED_LEVEL = 8
LOW_SPEEDS = (0.2, 0.3, 0.4)


def speed_limit(level):
    """L0～L8 对应 0.2～1.0 m/s，避免反复累加浮点数。"""
    return (level + 2) / 10


def _course_group(start, end, include_flat):
    """按累计比例取整，师生分组的平地数之和始终等于总配额。"""
    ratio = WEIGHTS["flat"] if include_flat else 0.0
    flat = round(end * ratio) - round(start * ratio)
    count = end - start
    weights = torch.tensor([WEIGHTS[name] for name in COURSES], dtype=torch.float64)
    edges = (weights.cumsum(0) / weights.sum() * (count - flat)).round().long()
    counts = torch.diff(edges, prepend=torch.tensor([0]), append=torch.tensor([count]))
    ids = torch.arange(len(counts)).repeat_interleave(counts)
    return ids[torch.randperm(count)]


class CommandStage:
    """一个项目一份。等级占比按学生环境统计，通过率按学生实际完成的回合统计。"""

    def __init__(self, phase=0):
        self.phase = phase  # 内部从 0 编号
        self.shift = 0  # 渐变方向，phase 是目标阶段
        self.streak = 0  # 正数为连续升级窗口，负数为连续降级窗口
        self.recent = deque(maxlen=500)
        self.trials = self._empty_trials()

    @staticmethod
    def _empty_trials():
        # 两个难度门槛 × 两种指令，每格存 [成功数, 尝试数]。
        return {level: {source: [0, 0] for source in (OPERATOR, DIRECT)} for level in (6, 8)}

    def record(self, level, source, success, stage):
        if level >= 8:
            self.recent.append((level, source, success))
        # 过渡期出生的回合只参与比赛成功率，不能决定下一次升降级。
        if self.shift or stage != self.phase or source == WAYPOINT:
            return
        for threshold, scores in self.trials.items():
            if level >= threshold:
                scores[source][0] += success
                scores[source][1] += 1

    def evaluate(self, total, reached6, reached8):
        if self.shift:
            self.shift = 0
            return
        if not total:
            return

        # 两种指令各满 100 次才结算该难度。L6 的降级检查不能清空 L8 的升级样本。
        ready = {}
        for level, scores in self.trials.items():
            if all(n >= MIN_TRIALS for _, n in scores.values()):
                ready[level] = scores
                self.trials[level] = {OPERATOR: [0, 0], DIRECT: [0, 0]}

        def passed(level, op, direct):
            scores = ready[level]
            ow, on = scores[OPERATOR]
            dw, dn = scores[DIRECT]
            return 100 * ow >= on * op and 100 * dw >= dn * direct

        # 覆盖率每 250 轮检查。None 表示该方向暂不结算，保留上一个有效窗口的结果。
        up = down = None
        if self.phase == 0 and 6 in ready:
            up = 100 * reached6 >= 70 * total and passed(6, 85, 75)
        elif self.phase == 1:
            if 8 in ready:
                up = 100 * reached8 >= 80 * total and passed(8, 95, 93)
            if 100 * reached6 < 50 * total:
                down = True
            elif 6 in ready:
                down = not passed(6, 75, 65)
        elif self.phase == 2:
            if 100 * reached8 < 60 * total:
                down = True
            elif 8 in ready:
                down = not passed(8, 85, 90)
        if down:  # 同时触发时优先处理退步
            self.streak = min(self.streak, 0) - 1
        elif up:
            self.streak = max(self.streak, 0) + 1
        elif (self.streak > 0 and up is False) or (self.streak < 0 and down is False):
            self.streak = 0
        if abs(self.streak) == 2:
            self.shift = self.streak // 2
            self.phase += self.shift
            self.streak = 0
            self.trials = self._empty_trials()  # 旧阶段的剩余样本不带入新阶段

    def state_dict(self):
        return {
            "phase": self.phase,
            "shift": self.shift,
            "streak": self.streak,
            "trials": deepcopy(self.trials),
            "recent": list(self.recent),
        }

    def load_state_dict(self, state):
        self.phase, self.shift, self.streak = state["phase"], state["shift"], state["streak"]
        self.trials = deepcopy(state["trials"])
        self.recent = deque(state["recent"], maxlen=500)


class Curriculum:
    """各环境独立调整地形难度，每个项目独立调整指令阶段。"""

    def __init__(
        self,
        num_envs,
        device="cpu",
        include_flat=True,
        *,
        flat_only=False,
        student_ratio=0.25,
        command_stages=None,
    ):
        self.flat_only = flat_only
        self.speed_level = 0 if flat_only else MAX_SPEED_LEVEL
        self.speed_iters = 0
        # 首行考核当前上限，随后三行分别考核低速直行。每轮只汇总实际学生环境。
        # 四列为速度误差和、有效步数、异常结束次数、结束总次数。
        self.low_speeds = torch.tensor(LOW_SPEEDS, device=device)
        self.speed_batch = torch.zeros((num_envs, 1 + len(LOW_SPEEDS), 4), device=device)
        self.speed_stats = torch.zeros_like(self.speed_batch[0])
        self.split = min(round(num_envs * student_ratio), num_envs - 1)
        if flat_only:
            self.course = torch.full((num_envs,), len(COURSES), dtype=torch.long, device=device)
        else:
            students = _course_group(0, self.split, include_flat)
            teachers = _course_group(self.split, num_envs, include_flat)
            self.course = torch.cat((students, teachers)).to(device)
        self.level = torch.zeros_like(self.course)
        self.stage = torch.zeros_like(self.course)
        self.source = torch.zeros_like(self.course)
        self.attempts = torch.zeros_like(self.course)
        self.wins = torch.zeros_like(self.course)
        # 每级达到指定成功次数升级，低于保级次数降级。L9 无法再升级。
        self._thresholds = self.course.new_tensor(
            [(20, 15, 8)] * 5 + [(20, 16, 10)] * 2 + [(20, 17, 12), (40, 38, 36), (40, 41, 36)]
        )
        # 沟壑 0、4 均为正向非镜像，平分该方向的份额。正反、左右各占一半。
        self._gap_variants = self.course.new_tensor([0, 4, 1, 1, 2, 2, 3, 3])
        self.stages = [CommandStage((command_stages or {}).get(name, 0)) for name in COURSES]
        self.window_iters = self.report_iters = 0
        self._coverage = self.course.new_zeros((len(COURSES) + 1, 3))
        self._pending = []  # 暂存本轮结束的回合，等 CTS 确定实际学生分组后再汇总
        self._bounds = torch.tensor(SOURCE_PROBS, device=device).cumsum(1)[:, :2]
        self._update_probs()
        # 每行一个地形，最后一行为平地。第 0 列为成功，末列为正常截断，中间按 Failure 编号。
        self.stats = self.course.new_zeros((len(COURSES) + 1, len(Failure) + 1))
        self.lidar_touches = self.course.new_zeros(len(COURSES) + 1)  # 旁计，不进通过率分母

    def sample(self, ids):
        """返回待重置环境的行、列和指令来源。纯平地的各行只用于分散出生点。"""
        if self.flat_only:
            return ids % LEVELS, torch.zeros_like(ids), torch.full_like(ids, DIRECT)
        course = self.course[ids]
        flat = course == len(COURSES)
        variant = torch.randint_like(course, len(VARIANTS))
        gap = self._gap_variants[torch.randint_like(course, len(self._gap_variants))]
        variant = torch.where(course == COURSES.index("gap"), gap, variant)
        column = course * len(VARIANTS) + variant * ~flat
        draw = torch.rand((len(ids), 1), device=course.device)
        source = (draw >= self._probs[course]).sum(1).masked_fill(flat, DIRECT)
        self.stage[ids] = self._stage_ids[course]
        self.source[ids] = source
        return self.level[ids], column, source

    def record(self, ids, result):
        """在换地块前调用。只统计整项，入口摔倒和超时也算一次尝试。"""
        if self.flat_only:
            return
        course = self.course[ids]
        success = result.success[ids]
        valid = result.eligible[ids] & (course != len(COURSES))
        # 同一回合只记一项。先违规后又发现接触数据异常时，按异常截断处理。
        reason = result.reason[ids]
        invalid = (reason != Failure.NONE) & result.truncated[ids]
        reason = reason.masked_fill(invalid, int(Failure.CONTACT_DATA))
        reason.masked_fill_((reason == Failure.NONE) & ~success, len(Failure))
        flat_done = (course == len(COURSES)) & (result.failed[ids] | result.truncated[ids])
        self.stats.index_put_((course, reason), (valid | invalid | flat_done).long(), accumulate=True)
        if result.lidar_touch is not None:
            touched = result.lidar_touch[ids] & (valid | flat_done) & ~invalid
            self.lidar_touches.index_add_(0, course, touched.long())

        # 必须在升降级之前保存难度。无效回合用 -1 标记，避免分母混入平地和数据异常。
        level = self.level[ids]
        self._pending.append(
            torch.stack(
                (
                    ids,
                    course,
                    level.masked_fill(~valid, -1),
                    self.source[ids],
                    success.long(),
                    self.stage[ids],
                ),
                1,
            )
        )
        window, promote, keep = self._thresholds[level].unbind(1)
        count = self.attempts[ids] + valid.long()
        wins = self.wins[ids] + (valid & success).long()
        full = valid & (count >= window)
        change = (wins >= promote).long() - (wins < keep).long()
        self.level[ids] = (level + full * change).clamp(0, LEVELS - 1)
        self.attempts[ids] = count.masked_fill(full, 0)
        self.wins[ids] = wins.masked_fill(full, 0)

    def record_speed(self, command, age, velocity, result):
        """换指令后留 0.5 秒加速。起步摔倒仍计入异常结束。"""
        target = command[:, :2]
        fast = target.norm(dim=1) >= 0.8 * speed_limit(self.speed_level)
        straight = (command[:, 1:] == 0).all(1)
        low = straight[:, None] & ((target[:, :1] - self.low_speeds).abs() < 0.01)
        valid = (age >= 0.5)[:, None] & torch.cat((fast[:, None], low), 1)
        error = (velocity[:, :2] - target).norm(dim=1)
        done = result.failed | result.truncated
        # 首行沿用全局异常率，低速各行只统计以该指令结束的回合。
        ended = torch.cat((done[:, None], done[:, None] & low), 1)
        self.speed_batch[:, :, 0] += torch.where(valid, error[:, None], 0.0)
        self.speed_batch[:, :, 1] += valid
        self.speed_batch[:, :, 2] += ended & (result.reason != Failure.NONE)[:, None]
        self.speed_batch[:, :, 3] += ended

    def _update_speed(self, students):
        self.speed_stats += self.speed_batch[students].sum(0)
        self.speed_batch.zero_()
        self.speed_iters += 1
        if self.speed_iters < SPEED_ITERS:
            return
        limit = speed_limit(self.speed_level)
        passed = True
        report = []
        for i, (speed, row) in enumerate(zip((limit, *LOW_SPEEDS), self.speed_stats.tolist())):
            if speed > limit:
                continue
            error, samples, failures, episodes = row
            label = f"{'上限' if i == 0 else '直行'} {speed:.1f}"
            if not samples or not episodes:
                passed = False
                report.append(f"{label} 样本不足")
                continue
            mean_error = error / samples
            passed &= mean_error <= max(0.05, 0.15 * speed) and failures / episodes < 0.05
            report.append(f"{label} 误差 {mean_error:.3f}，异常 {int(failures)}/{int(episodes)}")
        if passed:
            self.speed_level = min(self.speed_level + 1, MAX_SPEED_LEVEL)
        print("[cdutdog] 平地学生 " + " | ".join(report) + f" → L{self.speed_level}")
        self.speed_iters = 0
        self.speed_stats.zero_()

    def update_commands(self, students):
        """每轮只汇总一次。教师预热和部分学生参与时都使用 CTS 实际分组。"""
        if self.flat_only:
            self._update_speed(students)
            return
        students = students.to(self.level.device)
        level = self.level[students]
        counts = torch.stack((torch.ones_like(level), level >= 6, level >= 8), 1)
        self._coverage.index_add_(0, self.course[students], counts)
        if self._pending:
            # 一轮只传回结束的回合，按实际结束顺序维护各项目最近 500 次比赛成绩。
            batch = torch.cat(self._pending)
            self._pending.clear()
            student = torch.zeros_like(self.course, dtype=torch.bool)
            student[students] = True
            batch[:, 2].masked_fill_(~student[batch[:, 0]], -1)
            for _, course, difficulty, source, won, stage in batch.tolist():
                if difficulty >= 6:
                    self.stages[course].record(difficulty, source, won, stage)

        self.window_iters += 1
        if self.window_iters == WINDOW:
            for name, stage, coverage in zip(COURSES, self.stages, self._coverage.tolist()):
                stage.evaluate(*coverage)
                if stage.shift:
                    print(f"[cdutdog] {name} 指令 Stage {stage.phase - stage.shift + 1} → {stage.phase + 1}")
            self._coverage.zero_()
            self.window_iters = 0
            self._update_probs()
        elif self._blending:
            self._probs = self._start.lerp(self._target, self.window_iters / WINDOW)

    def _update_probs(self):
        """仅新回合采样使用新比例；-1 表示本回合在过渡期开始。"""
        phases = self.course.new_tensor([s.phase for s in self.stages] + [0])
        shifts = self.course.new_tensor([s.shift for s in self.stages] + [0])
        self._stage_ids = phases.masked_fill(shifts != 0, -1)
        self._start, self._target = self._bounds[phases - shifts], self._bounds[phases]
        self._blending = any(s.shift for s in self.stages)
        self._probs = self._start.lerp(self._target, self.window_iters / WINDOW)

    def state_dict(self):
        keys = (*_STATE_KEYS, "stats", "lidar_touches")
        state = {key: getattr(self, key).clone() for key in keys}
        state.update(
            flat_only=self.flat_only,
            speed_level=self.speed_level,
            speed_iters=self.speed_iters,
            speed_stats=self.speed_stats.clone(),
            stages=[s.state_dict() for s in self.stages],
            window_iters=self.window_iters,
            coverage=self._coverage.clone(),
            report_iters=self.report_iters,
        )
        return state

    def load_state_dict(self, state):
        if state.get("flat_only", False) != self.flat_only:
            raise ValueError("跨训练模式只迁移网络权重，不恢复旧课程")
        if self.flat_only:
            self.speed_level = state["speed_level"]
            self.speed_iters = state["speed_iters"]
            if state["speed_stats"].shape != self.speed_stats.shape or self.speed_iters >= SPEED_ITERS:
                # 老断点没有分档数据，只重开统计窗口，保留已学速度。
                self.speed_iters = 0
                self.speed_stats.zero_()
            else:
                self.speed_stats.copy_(state["speed_stats"])
            self.speed_batch.zero_()
            return
        allocation = self.course.clone()
        for key in _STATE_KEYS:
            target = getattr(self, key)
            if state[key].shape != target.shape:
                raise ValueError("恢复课程时并行环境数量必须一致")
            target.copy_(state[key])
        self._pending.clear()
        self.lidar_touches.zero_()
        if "stages" in state:
            for stage, saved in zip(self.stages, state["stages"], strict=True):
                stage.load_state_dict(saved)
            self.window_iters = state["window_iters"]
            self._coverage.copy_(state["coverage"])
        else:
            # 老断点只有全局阶段。保留已有等级，新指令窗口从头计数。
            self.stages = [CommandStage(state.get("phase", 0)) for _ in COURSES]
            self.window_iters = 0
            self._coverage.zero_()
            changed = (self.course == COURSES.index("gap")) & (self.level < 8)
            if "phase" not in state:
                changed |= self.course != COURSES.index("wall")
            self.attempts.masked_fill_(changed, 0)
            self.wins.masked_fill_(changed, 0)
        self.report_iters = state.get("report_iters", 0)
        self.stats.zero_()
        if "stats" in state:
            stats = state["stats"]
            # 旧断点末列始终为正常截断，在它前面补齐后来新增的失败原因。
            missing = self.stats.size(1) - stats.size(1)
            if missing > 0:
                zeros = stats.new_zeros(stats.size(0), missing)
                stats = torch.cat((stats[:, :-1], zeros, stats[:, -1:]), dim=1)
            self.stats.copy_(stats)
        if "lidar_touches" in state:
            self.lidar_touches.copy_(state["lidar_touches"])
        self._restore_quotas(allocation)
        self._update_probs()

    def _restore_quotas(self, allocation):
        """兼容旧版约 10% 平地的混合断点。只调整超额环境，其他环境保留原进度。"""
        for group in (slice(0, self.split), slice(self.split, None)):
            current, target = self.course[group], allocation[group]
            quota = torch.bincount(target, minlength=len(COURSES) + 1)
            extra = torch.bincount(current, minlength=len(quota)) - quota
            if not extra.any():
                continue
            # 同一项目优先保留高等级的环境。
            ids = []
            for i, n in enumerate(extra.tolist()):
                if n > 0:
                    pool = (current == i).nonzero().flatten()
                    ids.append(pool[self.level[group][pool].argsort()[:n]])
            ids = torch.cat(ids)
            current[ids] = torch.arange(len(quota), device=current.device).repeat_interleave(
                (-extra).clamp_min(0)
            )
            for values in (self.level, self.attempts, self.wins, self.stage):
                values[group][ids] = 0
            print(f"[cdutdog] 按当前配额重新分配 {len(ids)} 个环境，其余地形进度保留")
