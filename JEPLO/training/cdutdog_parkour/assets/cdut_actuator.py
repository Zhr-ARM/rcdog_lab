"""J60 电机模型。所有关节使用位置 PD 控制，小腿额外考虑转速对力矩的影响。"""

from __future__ import annotations

import torch
from isaaclab.actuators import IdealPDActuator, IdealPDActuatorCfg
from isaaclab.utils import LinearInterpolation, configclass
from isaaclab.utils.types import ArticulationActions

from . import LEG_NAMES, POLICY_JOINT_NAMES


class CdutActuator(IdealPDActuator):
    """同一条腿的三个关节共用一个指令延迟。"""

    cfg: CdutActuatorCfg

    def __init__(self, cfg: CdutActuatorCfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        names = self.joint_names
        if sorted(names) != sorted(POLICY_JOINT_NAMES):
            raise ValueError(f"需要完整的 12 个 CDUT 关节，实际收到 {names}")

        # 按名称找每个关节所属的腿和四个小腿关节，兼容不同的导入顺序。
        leg_ids = [LEG_NAMES.index(name.split("_")[0]) for name in names]
        calf_ids = [names.index(f"{leg}_calf_joint") for leg in LEG_NAMES]
        self._leg_ids = torch.tensor(leg_ids, device=self._device)
        self._calf_ids = torch.tensor(calf_ids, device=self._device)

        low, high = cfg.delay_ms
        step_ms = cfg.physics_dt * 1000
        if not (step_ms > 0 and 0 <= low <= high <= step_ms and cfg.jitter_ms >= 0):
            raise ValueError("指令延迟必须在一个物理步内，抖动幅度不能为负")
        if not 0 <= cfg.calf_brake_scale <= 1:
            raise ValueError("小腿制动系数应在 0 到 1 之间")

        # 保留标称增益。每次重置从原值采样，避免多次相乘后越漂越远。
        self._kp0 = self.stiffness.clone()
        self._kd0 = self.damping.clone()
        self.strength = torch.ones_like(self.stiffness)
        self._delay_ms = torch.empty((self._num_envs, len(LEG_NAMES)), device=self._device)
        self._delay_ms.uniform_(*cfg.delay_ms)
        self._last_target = torch.zeros_like(self.computed_effort)
        self._has_target = torch.zeros((self._num_envs, 1), dtype=torch.bool, device=self._device)

        self._drive_curve = LinearInterpolation(
            torch.tensor(cfg.calf_speed_points), torch.tensor(cfg.calf_drive_points), self._device
        )
        self._brake_limit = cfg.calf_drive_points[0] * cfg.calf_brake_scale

    def reset(self, env_ids=None):
        """每回合各关节独立采样 Kp、Kd 和电机强度，各腿独立采样延迟。"""
        rows = slice(None) if env_ids is None else env_ids
        factors = self.strength.new_empty((3, *self.strength[rows].shape))
        kp, kd, strength = factors.uniform_(*self.cfg.motor_scale)
        self.stiffness[rows] = self._kp0[rows] * kp
        self.damping[rows] = self._kd0[rows] * kd
        self.strength[rows] = strength
        self._delay_ms[rows] = torch.empty_like(self._delay_ms[rows]).uniform_(*self.cfg.delay_ms)
        self._has_target[rows] = False

    def _clip_effort(self, effort: torch.Tensor) -> torch.Tensor:
        # 先缩放 PD 请求力矩，再执行关节硬限矩和后续的小腿转速限矩。
        return super()._clip_effort(effort * self.strength)

    def compute(
        self, control_action: ArticulationActions, joint_pos: torch.Tensor, joint_vel: torch.Tensor
    ) -> ArticulationActions:
        """每个物理步依次处理指令延迟、PD 力矩和小腿限矩。"""
        control_action.joint_positions = self._delay_target(control_action.joint_positions)
        result = super().compute(control_action, joint_pos, joint_vel)
        self._limit_calf_torque(result.joint_efforts, joint_vel)
        return result

    def _delay_target(self, target: torch.Tensor) -> torch.Tensor:
        # 例如物理步长 5 ms、延迟 3 ms，则旧目标占 60%，新目标占 40%。
        jitter = self.cfg.jitter_ms
        noise = torch.empty_like(self._delay_ms).uniform_(-jitter, jitter)
        delay_ms = (self._delay_ms + noise).clamp(*self.cfg.delay_ms)
        old_weight = delay_ms[:, self._leg_ids] / (self.cfg.physics_dt * 1000)
        delayed = torch.lerp(target, self._last_target, old_weight * self._has_target)
        self._last_target.copy_(target)
        self._has_target.fill_(True)
        return delayed

    def _limit_calf_torque(self, effort: torch.Tensor, joint_vel: torch.Tensor) -> None:
        # 力矩与转速反向时为制动。超过空载转速后，驱动力矩降为零，仍可制动。
        speed = joint_vel[:, self._calf_ids]
        torque = effort[:, self._calf_ids]
        braking = speed * torque < 0
        drive_limit = self._drive_curve.compute(speed.abs()).clamp_min_(0.0)
        limit = torch.where(braking, self._brake_limit, drive_limit)
        effort[:, self._calf_ids] = torque.clamp(-limit, limit)


@configclass
class CdutActuatorCfg(IdealPDActuatorCfg):
    """电机延迟和小腿力矩曲线。"""

    class_type: type = CdutActuator
    motor_scale: tuple[float, float] = (0.9, 1.1)  # Kp、Kd、强度分别独立采样
    physics_dt: float = 0.005  # 物理步长（s），与环境保持一致
    delay_ms: tuple[float, float] = (1.0, 5.0)
    jitter_ms: float = 1.0  # 每步叠加 ±1 ms 抖动，最终延迟仍限制在上述范围内

    # 24 V 下的 J60-10 峰值驱动曲线，转速与力矩逐点对应。低速段和制动系数为估计值。
    calf_speed_points: tuple[float, ...] = (0.0, 5.015949164, 7.5, 7.745)  # rad/s
    calf_drive_points: tuple[float, ...] = (61.0, 14.54027661, 2.14966687, 0.0)  # N·m
    calf_brake_scale: float = 0.5  # 最大制动力矩 = 61 × 0.5 = 30.5 N·m
