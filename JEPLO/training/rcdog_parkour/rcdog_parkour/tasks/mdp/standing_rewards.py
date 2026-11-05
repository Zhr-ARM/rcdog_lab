"""Default-joint-pose penalty for stationary commands, without simulator imports.

The output is an unweighted rate. The environment applies its weight and
integrates over the control step once. A standing command remains standing
while the robot moves or falls, so its pose penalty stays active on terminal
steps and during recovery from external pushes.
"""

from __future__ import annotations

import math

import torch


@torch.no_grad()
def standing_command_mask(command_xy, command_yaw, flat_mask, cfg) -> torch.Tensor:
    """Select finite, near-zero XY/yaw commands on the configured terrain.

    This same mask gates the standing L2 pose term and excludes the generic
    joint-pose L1 terms. Actual robot velocity, contact and failure state do
    not change whether a command is standing.
    """
    lin_threshold = float(cfg.stand_still_lin_command_threshold)
    yaw_threshold = float(cfg.stand_still_yaw_command_threshold)
    if not all(math.isfinite(value) and value >= 0.0 for value in (lin_threshold, yaw_threshold)):
        raise ValueError("Standing command thresholds must be finite and nonnegative.")

    num_envs = command_xy.shape[0]
    yaw = command_yaw.reshape(num_envs)
    flat = flat_mask.reshape(num_envs)
    stationary = (
        torch.isfinite(command_xy).all(dim=1)
        & torch.isfinite(yaw)
        & (torch.linalg.vector_norm(command_xy, dim=1) <= lin_threshold)
        & (yaw.abs() <= yaw_threshold)
    )
    if cfg.stand_still_flat_only:
        stationary &= torch.isfinite(flat) & flat.bool()
    return stationary


@torch.no_grad()
def standing_reward_rates(joint_pos, default_joint_pos, standing_mask) -> dict[str, torch.Tensor]:
    """Return sum((q - q_default)**2) only for the supplied standing mask.

    Defaults may be a single joint vector or one vector per environment.
    Nonfinite pose inputs or overflow disable this rate only for the affected
    environment; unrelated body motion cannot switch off the pose objective.
    """
    default_pos = torch.broadcast_to(default_joint_pos, joint_pos.shape)
    error = torch.square(joint_pos - default_pos).sum(dim=1)
    finite = (
        torch.isfinite(joint_pos).all(dim=1)
        & torch.isfinite(default_pos).all(dim=1)
        & torch.isfinite(error)
    )
    return {"stand_still_pose_l2": torch.where(standing_mask & finite, error, 0.0)}
