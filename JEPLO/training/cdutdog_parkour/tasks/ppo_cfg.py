"""CDUT 的 CTS 训练入口，处理平地权重迁移、课程升级和 TensorBoard 记录。"""

from copy import deepcopy
from pathlib import Path

import torch
from go2_parkour.tasks.go2_loco_ppo_cfg import Go2LocoPPOCfg
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlPpoAlgorithmCfg
from rsl_rl.runners.on_policy_runner_teacher_cts import OnPolicyRunnerTeacherCTS
from torch.utils.tensorboard import SummaryWriter

from ..mdp import Failure
from ..mdp.curriculums import REPORT_ITERS, WINDOW
from ..terrains import COURSES

# 两段式教师兜底退火：
# 1) 第一段：全部 6 项教师达 L8.0+ 且至少 5 项学生达 L7.5+ -> 温和降噪 0.01 -> 0.004（压落脚抖动同时保探索）；
# 2) 第二段：全部 6 项学生（含梅花桩）均达 L8.0+ -> 精修降噪 0.004 -> 0.001。
ENTROPY_TEACHER_GATE = 8.0
ENTROPY_TEACHER_HOLD = 7.5
ENTROPY_STAGE1_STUDENT_LEVEL = 7.5
ENTROPY_STAGE1_STUDENT_COUNT = 5
ENTROPY_STAGE1_TARGET = 0.004
ENTROPY_STAGE2_STUDENT_LEVEL = 8.0
ENTROPY_STAGE2_HOLD = 7.5
ENTROPY_FINAL = 0.001
ENTROPY_ANNEAL_ITERS = 4000


class FlatReference(torch.nn.Module):
    """混训时保护平地直行和静止站姿。参考网络、记忆不参与部署。"""

    def __init__(self, runner):
        super().__init__()
        alg, env = runner.alg, runner.env.unwrapped
        self.actor = deepcopy(alg.policy.actor)
        self.encoder = deepcopy(alg.policy.student_encoder)
        self.estimator = deepcopy(runner._estimator)
        self.requires_grad_(False).eval()
        self.encoder_lr = runner.alg_cfg["student_encoder_learning_rate"]
        self.batches = alg.num_mini_batches
        self.batch = 0

        # 课程分组固定。CTS 预热时，只有实际切换到学生的行才参与模仿。
        course = env.curriculum.course[:alg.target_student_num_envs]
        self.ids = (course == len(COURSES)).nonzero().flatten()
        n = len(self.ids)
        self.hidden = torch.zeros(n, self.estimator.get_hidden_dim(), device=runner.device)
        shape = (runner.num_steps_per_env, n)
        self.history = self.hidden.new_zeros((*shape, alg.policy.student_proprio_hist_dim))
        self.feature = self.hidden.new_zeros((*shape, self.estimator.get_feature_dim()))
        self.target = self.hidden.new_zeros((*shape, runner.env.num_actions))
        self.mask = self.hidden.new_zeros(shape)
        self.standing = self.hidden.new_zeros(shape)

    def schedule(self, alg, iteration):
        # 交接前 200 轮逐步放开，PPO 每个小批次自适应调节时也要服从上限。
        progress = min(iteration / 200, 1.0)
        alg.lr_cap = 1e-6 + 9.9e-5 * progress if progress < 1 else None
        if alg.lr_cap is not None:
            alg.learning_rate = min(alg.learning_rate, alg.lr_cap)
            for group in alg.optimizer.param_groups:
                group["lr"] = alg.learning_rate
        for group in alg.optimizer_student_encoder.param_groups:
            group["lr"] = self.encoder_lr * (0.01 + 0.99 * progress)

    def record(self, alg, env, obs, depth, feature, update_depth):
        """与在线策略使用同一帧观测，参考 GRU 独立推进，不能复用混训隐状态。"""
        if not len(self.ids):
            return
        ids, step = self.ids, alg.storage.step
        history = alg.policy.extract_student_proprio_hist(obs[ids])
        if update_depth:
            _, hidden = self.estimator(history, depth[ids], self.hidden)
            self.hidden.copy_(hidden)
        latent = self.encoder(history, self.hidden)
        current = history[:, :alg.policy.student_proprio_dim]
        self.history[step] = history
        self.feature[step] = feature[ids]
        self.target[step] = self.actor(torch.cat((current, latent), 1))
        cmd = env.commands.value[ids]
        straight = (cmd[:, 0] >= 0.1) & (cmd[:, 1:] == 0).all(1)
        data = env.robot.data
        stable = (ids < alg.student_num_envs) & (data.projected_gravity_b[ids, 2] < -0.94)
        self.mask[step] = stable & straight & (env.commands.age[ids] >= 0.5)
        # 零指令持续一秒且四脚站稳才模仿，刹车和恢复平衡时不约束动作。
        self.standing[step] = (
            stable & (cmd == 0).all(1) & (env.commands.age[ids] >= 1.0) & env.tracker.support[ids].all(1)
            & (data.root_com_lin_vel_b[ids].norm(dim=1) < 0.1) & (data.root_ang_vel_b[ids].norm(dim=1) < 0.25)
        )

    def reset(self, done):
        self.hidden.masked_fill_(done[self.ids, None], 0)

    def loss(self, policy, *, encoder):
        # 一轮遍历同一批平地样本。PPO 只更新动作网络，学生阶段只更新编码器。
        if not len(self.ids):
            return 0.0
        rows = slice(self.batch, None, self.batches)
        self.batch = (self.batch + 1) % self.batches
        obs = self.history[rows]
        inputs = policy.get_student_actor_obs(obs, self.feature[rows], detach_latent=not encoder)
        diff = policy.actor(inputs) - self.target[rows]
        error = diff.square().mean(-1)

        def mean_error(mask):
            weight = mask[rows]
            return (error * weight).sum() / weight.sum().clamp_min(1)

        # 分别归一化，保持直行约束原强度。站姿只用四分之一权重。
        mse = mean_error(self.mask) + 0.25 * mean_error(self.standing)
        return (0.01 if encoder else 0.05) * mse


class CdutDogRunner(OnPolicyRunnerTeacherCTS):
    """在官方每轮日志回调中读取实际分组，兼容纯教师预热和学生比例渐增。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._base_entropy_coef = float(self.alg.entropy_coef)
        self._entropy_stage1_active = False
        self._entropy_stage1_steps = 0
        self._entropy_stage2_active = False
        self._entropy_stage2_steps = 0

    def _apply_entropy_anneal(self):
        stage1_target = min(self._base_entropy_coef, ENTROPY_STAGE1_TARGET)
        if not self._entropy_stage1_active:
            self.alg.entropy_coef = self._base_entropy_coef
            return
        p1 = min(self._entropy_stage1_steps / ENTROPY_ANNEAL_ITERS, 1.0)
        coef = self._base_entropy_coef + (stage1_target - self._base_entropy_coef) * p1
        if self._entropy_stage2_active and p1 >= 1.0:
            p2 = min(self._entropy_stage2_steps / ENTROPY_ANNEAL_ITERS, 1.0)
            coef = stage1_target + (ENTROPY_FINAL - stage1_target) * p2
        self.alg.entropy_coef = coef

    def _update_entropy_anneal(self, teacher_means, student_means, iteration):
        if (
            len(teacher_means) != len(COURSES)
            or len(student_means) != len(COURSES)
            or any(level < 0 for level in teacher_means)
            or any(level < 0 for level in student_means)
        ):
            return
        min_t = min(teacher_means)
        min_s = min(student_means)
        ready_s = sum(level >= ENTROPY_STAGE1_STUDENT_LEVEL for level in student_means)
        if (
            not self._entropy_stage1_active
            and min_t >= ENTROPY_TEACHER_GATE
            and ready_s >= ENTROPY_STAGE1_STUDENT_COUNT
        ):
            self._entropy_stage1_active = True
            print(
                f"[cdutdog] 第 {iteration} 轮：6 项教师均达 L{ENTROPY_TEACHER_GATE:.1f}+（最低 {min_t:.2f}）"
                f"且 {ready_s}/{len(COURSES)} 项学生达 L{ENTROPY_STAGE1_STUDENT_LEVEL:.1f}+，"
                f"启动第一段温和退火（entropy_coef: {self._base_entropy_coef:.4f} → {ENTROPY_STAGE1_TARGET:.4f}）"
            )
        if not self._entropy_stage2_active and min_t >= ENTROPY_TEACHER_GATE and min_s >= ENTROPY_STAGE2_STUDENT_LEVEL:
            self._entropy_stage1_active = True
            self._entropy_stage2_active = True
            print(
                f"[cdutdog] 第 {iteration} 轮：6 项学生均达 L{ENTROPY_STAGE2_STUDENT_LEVEL:.1f}+（最低 {min_s:.2f}），"
                f"解锁第二段精修退火（entropy_coef → {ENTROPY_FINAL:.4f}）"
            )
        if self._entropy_stage1_active and min_t >= ENTROPY_TEACHER_HOLD:
            if self._entropy_stage1_steps < ENTROPY_ANNEAL_ITERS:
                self._entropy_stage1_steps = min(self._entropy_stage1_steps + 1, ENTROPY_ANNEAL_ITERS)
            elif self._entropy_stage2_active and min_s >= ENTROPY_STAGE2_HOLD:
                self._entropy_stage2_steps = min(self._entropy_stage2_steps + 1, ENTROPY_ANNEAL_ITERS)
        self._apply_entropy_anneal()

    def load(self, path, load_optimizer=True):
        """同阶段沿用官方续训。平地转越障只读取网络，使用新环境和新优化器。"""
        if not load_optimizer:
            return super().load(path, load_optimizer=False)
        checkpoint = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        state = checkpoint.get("curriculum_state") or {}
        was_flat = state.get("curriculum", {}).get("flat_only", False)
        flat_only = self.env.unwrapped.cfg.flat_only
        if was_flat == flat_only:
            del checkpoint
            infos = super().load(path)
            # 续训时抬升已塌缩的自适应学习率到新下限，保证策略可继续有效更新。
            if self.alg.lr_cap is None and self.alg.learning_rate < self.alg.min_learning_rate:
                old_lr = self.alg.learning_rate
                self.alg.learning_rate = self.alg.min_learning_rate
                for group in self.alg.optimizer.param_groups:
                    group["lr"] = self.alg.learning_rate
                print(f"[cdutdog] 续训学习率由 {old_lr:.2e} 抬升至下限 {self.alg.learning_rate:.2e}")
            if not flat_only and isinstance(infos, dict):
                if "flat_reference" in infos:
                    self.alg.reference = FlatReference(self)
                    self.alg.reference.load_state_dict(infos["flat_reference"])
                    print("[cdutdog] 已恢复冻结的平地参考策略 FlatReference")
                anneal = infos.get("entropy_anneal")
                if isinstance(anneal, dict):
                    if "stage1_active" in anneal:
                        self._entropy_stage1_active = bool(anneal.get("stage1_active", False))
                        self._entropy_stage1_steps = int(anneal.get("stage1_steps", 0))
                        self._entropy_stage2_active = bool(anneal.get("stage2_active", False))
                        self._entropy_stage2_steps = int(anneal.get("stage2_steps", 0))
                    else:
                        self._entropy_stage1_active = bool(anneal.get("active", False))
                        self._entropy_stage1_steps = int(anneal.get("steps", 0))
                        self._entropy_stage2_active = self._entropy_stage1_active
                        self._entropy_stage2_steps = 0
                    self._apply_entropy_anneal()
            return infos
        if flat_only:
            raise ValueError("这是混合训练断点。续训请设 flat_only=False，平地从头训练请去掉 --resume。")

        # train.py 在创建新 runner 后调用此处，不能恢复平地的轮数、课程和优化器动量。
        self.alg.policy.load_state_dict(checkpoint["model_state_dict"])
        missing, unexpected = self._estimator.load_state_dict(checkpoint["estimator_state_dict"], strict=False)
        bad_missing = [k for k in missing if not k.startswith("height_decoder.")]
        if bad_missing or unexpected:
            raise RuntimeError(f"平地迁移感知网络不匹配。Missing: {bad_missing}. Unexpected: {unexpected}.")
        self.alg.reference = FlatReference(self)
        print("[cdutdog] 已冻结平地参考策略，混训从第 0 轮、障碍 L0 开始，前 200 轮限制更新幅度")
        return checkpoint.get("infos")

    def save(self, path, infos=None):
        # 把参考权重和噪声退火进度随混训断点一起保存。续训无需重新寻找旧平地目录。
        merged = dict(infos or {})
        if self.alg.reference is not None:
            merged["flat_reference"] = self.alg.reference.state_dict()
        merged["entropy_anneal"] = {
            "stage1_active": self._entropy_stage1_active,
            "stage1_steps": self._entropy_stage1_steps,
            "stage2_active": self._entropy_stage2_active,
            "stage2_steps": self._entropy_stage2_steps,
        }
        super().save(path, merged)

    def learn(self, num_learning_iterations):
        self._writers = {"train": SummaryWriter(self.log_dir, flush_secs=10)} if self.log_dir else {}
        try:
            return super().learn(num_learning_iterations)
        finally:
            for writer in self._writers.values():
                writer.close()

    def log(self, locs, *args, **kwargs):
        super().log(locs, *args, **kwargs)
        env = self.env.unwrapped
        mean = env.mean_reward()
        if mean is not None:
            self._writers["train"].add_scalar("Train/mean_reward", mean, locs["it"])

        # 此时本轮采样已结束，尚未保存断点。使用实际学生分组，兼容教师预热。
        curriculum = env.curriculum
        curriculum.update_commands(self.alg.student_env_idxs)
        writer = self._writers["train"]
        writer.add_scalar("Policy/entropy_coef", self.alg.entropy_coef, locs["it"])
        writer.add_scalar("Policy/mean_noise_std", self.alg.policy.action_std.mean().item(), locs["it"])
        writer.add_scalar("Loss/learning_rate", self.alg.learning_rate, locs["it"])
        loss_dict = locs.get("loss_dict") or {}
        for key in (
            "student_encoder",
            "student_encoder_height",
            "student_encoder_privileged",
            "jepa_total_loss",
            "jepa_height_recon_loss",
        ):
            if key in loss_dict:
                writer.add_scalar(f"Loss/{key}", loss_dict[key], locs["it"])
        if curriculum.flat_only:
            writer.add_scalar("Curriculum/speed_level", curriculum.speed_level, locs["it"])
            return
        teacher_means = self._log_levels("teacher", self.alg.teacher_env_idxs, locs["it"])
        student_means = self._log_levels("student", self.alg.student_env_idxs, locs["it"])
        self._update_entropy_anneal(teacher_means, student_means, locs["it"])
        for name, stage in zip(COURSES, curriculum.stages):
            if stage.recent:
                rate = sum(won for _, _, won in stage.recent) / len(stage.recent)
                self._writers["train"].add_scalar(f"SuccessRate/{name}", rate, locs["it"])
        curriculum.report_iters += 1
        if curriculum.report_iters == REPORT_ITERS:
            self._print_stats(curriculum, locs["it"])
            curriculum.stats.zero_()
            curriculum.lidar_touches.zero_()
            curriculum.report_iters = 0

    @staticmethod
    def _print_stats(curriculum, iteration):
        """师生合计，仅输出到终端。接触异常不计入通过率，平地不计算通关。"""
        print(f"\n[cdutdog] 第 {iteration + 1 - REPORT_ITERS}–{iteration} 轮，师生合计")
        print(
            "地形         通过/有效  通过率     禁区     偏离     漏踩     摔倒     机身     越界"
            " 接触异常 航点超时 雷达碰撞 离场不稳 正常截断 | 雷达轻触（旁计）"
        )
        rows = zip((*COURSES, "flat"), curriculum.stats.tolist(), curriculum.lidar_touches.tolist())
        for name, counts, touches in rows:
            valid = sum(counts) - counts[Failure.CONTACT_DATA]
            score = f"{counts[0]}/{valid}" if name != "flat" else "-"
            rate = f"{counts[0] / valid:.1%}" if valid and name != "flat" else "-"
            details = "".join(f"{n:9d}" for n in counts[1:])
            print(f"{name:6} {score:>15} {rate:>7}{details} | {touches:8d}")

        print("学生最近 500 次比赛级尝试，按实际等级和指令来源分开显示成功数/尝试数")
        for name, stage in zip(COURSES, curriculum.stages):
            phase = f"Stage {stage.phase - stage.shift + 1}"
            if stage.shift:
                phase += f" → {stage.phase + 1} ({curriculum.window_iters / WINDOW:.0%})"
            cells = []
            for level in (8, 9):
                for source, label in enumerate(("航点", "操作手", "遥控")):
                    wins = [w for lv, src, w in stage.recent if lv == level and src == source]
                    cells.append(f"L{level}{label} {sum(wins)}/{len(wins)}")
            print(name, phase, *cells)

    def _log_levels(self, role, ids, iteration):
        if not len(ids):
            return []
        curriculum = self.env.unwrapped.curriculum
        ids = ids.to(curriculum.level.device)
        levels = curriculum.level[ids].float()
        # 最后一格留给平地。未分到环境的项目保持 -1，本轮不画点。
        means = levels.new_full((len(COURSES) + 1,), -1)
        means.scatter_reduce_(0, curriculum.course[ids], levels, reduce="mean", include_self=False)

        # 两个子目录使用相同标签，TensorBoard 会把师生曲线画在同一张图中。
        if role not in self._writers:
            self._writers[role] = SummaryWriter(str(Path(self.log_dir) / role), flush_secs=10)
        course_means = means[:-1].tolist()
        for name, level in zip(COURSES, course_means):
            if level >= 0:
                self._writers[role].add_scalar(f"TerrainLevel/{name}", level, iteration)
        return course_means


@configclass
class CdutDogAlgorithmCfg(RslRlPpoAlgorithmCfg):
    # 全程保留教师+学生全部环境训练学生编码器，避免高难度障碍数据饥饿。
    distill_all_envs: bool = True
    # 防止自适应 KL 在中后期把学习率压到 3e-5 以下导致更新停滞。
    min_learning_rate: float = 5.0e-5


@configclass
class CdutDogPPOCfg(Go2LocoPPOCfg):
    class_name = f"{__name__}:CdutDogRunner"
    experiment_name = "cdutdog_parkour"
    algorithm = CdutDogAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=6,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        distill_all_envs=True,
        min_learning_rate=5.0e-5,
    )
