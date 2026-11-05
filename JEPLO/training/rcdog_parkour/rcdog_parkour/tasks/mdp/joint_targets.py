"""Joint target envelopes and slew limits shared by RCDog training semantics.

Targets are limited every physics step. These are model-derived bounds, not
measured cable-safe bounds, and do not guarantee actual joint velocity limits.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch


class JointTargetLimiter:
    """Stateful position-target limiter; quaternion/COM frames are irrelevant.

    Limits have shape [environments, joints, 2]. ``reset`` initializes from
    measured joint positions projected into the target envelope. That initial
    projection is deliberately exempt from the slew limit. ``apply`` returns
    owned mutable state; callers retaining a history must clone it.
    """

    def __init__(self, joint_position_limits, velocity_limits, dt,
                 limit_factor=0.9, absolute_clip=(-100.0, 100.0)):
        limits = torch.as_tensor(joint_position_limits)
        if limits.ndim != 3 or limits.shape[-1] != 2 or not limits.is_floating_point():
            raise ValueError("joint_position_limits must be a floating [N,J,2] tensor")
        if not bool(torch.isfinite(limits).all()) or not bool((limits[..., 0] < limits[..., 1]).all()):
            raise ValueError("joint position limits must be finite, increasing pairs")
        if not math.isfinite(float(limit_factor)) or not 0.0 < float(limit_factor) <= 1.0:
            raise ValueError("limit_factor must be finite and in (0,1]")
        if not math.isfinite(float(dt)) or float(dt) <= 0.0:
            raise ValueError("dt must be finite and positive")
        if (len(absolute_clip) != 2 or not all(math.isfinite(float(x)) for x in absolute_clip)
                or absolute_clip[0] >= absolute_clip[1]):
            raise ValueError("absolute_clip must be a finite increasing pair")
        rates = torch.as_tensor(velocity_limits, dtype=limits.dtype, device=limits.device)
        if rates.shape not in (limits.shape[1:2], limits.shape[:2]):
            raise ValueError("velocity_limits must have shape [J] or [N,J]")
        if not bool(torch.isfinite(rates).all()) or not bool((rates > 0.0).all()):
            raise ValueError("target velocity limits must be finite and positive")
        center = limits.mean(dim=-1)
        half = (limits[..., 1] - limits[..., 0]) * (0.5 * float(limit_factor))
        self.lower = torch.clamp(center - half, min=float(absolute_clip[0]))
        self.upper = torch.clamp(center + half, max=float(absolute_clip[1]))
        if not bool((self.lower < self.upper).all()):
            raise ValueError("absolute clip and per-joint envelope do not overlap")
        self.max_delta = rates.expand_as(self.lower).clone() * float(dt)
        self.absolute_clip = tuple(float(x) for x in absolute_clip)
        self.target = torch.zeros_like(self.lower)
        self.initialized = torch.zeros(limits.shape[0], dtype=torch.bool, device=limits.device)
        self._fully_initialized = False

    def _check_positions(self, positions):
        if not isinstance(positions, torch.Tensor) or positions.shape != self.target.shape:
            raise ValueError("joint positions must match [N,J] limiter state")
        if positions.device != self.target.device or positions.dtype != self.target.dtype:
            raise ValueError("joint positions must match limiter dtype and device")

    def reset(self, actual_q, env_ids=None):
        self._check_positions(actual_q)
        ids = (torch.arange(len(self.target), device=self.target.device) if env_ids is None
               else torch.as_tensor(env_ids, dtype=torch.long, device=self.target.device).flatten())
        if ids.numel() == 0:
            return
        selected = actual_q[ids]
        if not bool(torch.isfinite(selected).all()):
            raise ValueError("nonfinite measured joint position at reset")
        bounded = torch.maximum(torch.minimum(selected, self.upper[ids]), self.lower[ids])
        with torch.no_grad():
            self.target[ids] = bounded
            self.initialized[ids] = True
        self._fully_initialized = bool(self.initialized.all())

    def apply(self, desired):
        self._check_positions(desired)
        if not self._fully_initialized:
            raise RuntimeError("reset all limiter environments before applying targets")
        # Check before clipping: infinities must not become plausible targets.
        if not bool(torch.isfinite(desired).all()):
            raise ValueError("nonfinite desired joint position")
        bounded = desired.clamp(*self.absolute_clip)
        bounded = torch.maximum(torch.minimum(bounded, self.upper), self.lower)
        delta = torch.maximum(torch.minimum(bounded - self.target, self.max_delta), -self.max_delta)
        with torch.no_grad():
            self.target.copy_(torch.maximum(torch.minimum(self.target + delta, self.upper), self.lower))
        return self.target


def restore_saved_joint_target_contract(cfg, env_yaml_path):
    """Restore playback controller semantics without editing a saved run.

    New training uses current defaults. Playback uses the source run's scale,
    absolute clip, and optional limiter contract. Old exports stay unfiltered.
    BaseLoader reads configuration data without resolving Python object tags.
    """
    import yaml
    path = Path(env_yaml_path)
    data = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
    if not isinstance(data, dict):
        raise ValueError("saved environment configuration must be a mapping")
    names = ('joint_target_limit_factor', 'joint_target_velocity_limits')
    present = [name in data for name in names]
    if present[0] != present[1]:
        raise ValueError("incomplete saved joint target limiter contract")
    null_values = ('', 'null', 'Null', 'NULL', 'none', 'None', 'NONE', '~', None)
    if not any(present) or all(data.get(name) in null_values for name in names):
        cfg.joint_target_limit_factor = None
        cfg.joint_target_velocity_limits = None
    else:
        if any(data.get(name) in null_values for name in names):
            raise ValueError("incomplete saved joint target limiter contract")
        cfg.joint_target_limit_factor = float(data[names[0]])
        cfg.joint_target_velocity_limits = tuple(float(x) for x in data[names[1]])
    if 'action_scale' in data:
        cfg.action_scale = float(data['action_scale'])
    # Missing/null override belongs to an older all-joint scalar contract.
    hip_scale = data.get('hip_action_scale')
    cfg.hip_action_scale = None if hip_scale in null_values else float(hip_scale)
    if 'action_target_clip' in data:
        cfg.action_target_clip = tuple(float(x) for x in data['action_target_clip'])
    cfg.validate_interfaces()
