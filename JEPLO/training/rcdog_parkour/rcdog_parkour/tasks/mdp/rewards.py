# Reward formulas adapted from JEPLO go2_loco_rewards.py and Go2LocoEnv.
# Copyright (c) 2026 Qihao Yuan. See the JEPLO LICENSE for terms.

"""RCDog reward formulas and a side-effect-free reward-rate collector.

The base terms retain the previous JEPLO reward definitions. Obstacle-forward
terms allow small autonomous steering under a forward command. Parameters are
read from ``RCDogRewardCfg``. There are no LiDAR reconstruction rewards: JEPA
losses are handled by the training model.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from .standing_rewards import standing_command_mask, standing_reward_rates

if TYPE_CHECKING:
    from ..rcdog_rewards_cfg import RCDogRewardCfg


LEGACY_REWARD_NAMES = (
    "track_lin_vel_xy_exp",
    "track_ang_vel_z_exp",
    "lin_vel_z_l2",
    "ang_vel_xy_l2",
    "joint_acc_l2",
    "joint_power",
    "joint_torques_l2",
    "base_height_l2",
    "action_rate_l2",
    "action_smoothness_l2",
    "undesired_contacts",
    "joint_pos_limits",
    "feet_regulation",
    "hip_pos_penalty_l1",
    "joint_pos_penalty_l1",
)

GAIT_REWARD_NAMES = ("feet_air_time", "gait_frequency")
STANDING_REWARD_NAMES = ("stand_still_pose_l2",)
REWARD_NAMES = LEGACY_REWARD_NAMES + GAIT_REWARD_NAMES + STANDING_REWARD_NAMES + (
    "stone_first_contact", "stone_single_ground_contact", "stone_foot_placement_l2",
    "obstacle_forward_progress", "obstacle_forward_speed_exp",
    "obstacle_cross_track_l2", "obstacle_heading_error_l2",
)


def validate_gait_reward_config(cfg) -> None:
    """Reject ambiguous units and invalid timing/force windows before simulation."""
    positive = (
        "gait_frequency_hz", "gait_period_std_s", "feet_air_time_std_s",
        "feet_air_time_min_s", "feet_air_time_max_s", "gap_air_time_min_s",
        "gap_air_time_max_s", "gait_max_period_s", "gait_contact_on_force_n",
    )
    nonnegative = (
        "feet_air_time", "gait_frequency", "gait_moving_threshold",
        "gait_min_forward_speed", "gait_landing_height_tolerance_m", "gait_contact_off_force_n",
        "stand_still_lin_command_threshold", "stand_still_yaw_command_threshold",
    )
    for name in positive + nonnegative:
        value = getattr(cfg, name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number")
        if value < 0 or (name in positive and value == 0):
            raise ValueError(f"{name} must be {'positive' if name in positive else 'nonnegative'}")
    if not isinstance(cfg.gait_frequency_flat_only, bool):
        raise ValueError("gait_frequency_flat_only must be a bool")
    if not isinstance(cfg.stand_still_flat_only, bool):
        raise ValueError("stand_still_flat_only must be a bool")
    for name in STANDING_REWARD_NAMES:
        value = getattr(cfg, name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value > 0:
            raise ValueError(f"{name} must be finite and nonpositive")
    if type(cfg.gait_events_per_cycle) is not int or cfg.gait_events_per_cycle != 2:
        raise ValueError("gait_events_per_cycle must be 2 to preserve the configured single-leg period")
    for name in ("gait_contact_debounce_steps", "gait_reward_warmup_iterations"):
        value = getattr(cfg, name)
        minimum = 1 if name == "gait_contact_debounce_steps" else 0
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    duty = cfg.gait_duty_factor
    upright = cfg.gait_min_upright_cos
    if isinstance(duty, bool) or not isinstance(duty, (int, float)) or not math.isfinite(duty) or not 0 < duty < 1:
        raise ValueError("gait_duty_factor must be in (0,1)")
    if isinstance(upright, bool) or not isinstance(upright, (int, float)) or not math.isfinite(upright) or not 0 < upright <= 1:
        raise ValueError("gait_min_upright_cos must be in (0,1]")
    period = cfg.gait_events_per_cycle / cfg.gait_frequency_hz
    air = (1.0 - duty) * period
    if not cfg.feet_air_time_min_s <= air <= cfg.feet_air_time_max_s < period <= cfg.gait_max_period_s:
        raise ValueError("Air-time window must contain (1-duty)*events_per_cycle/frequency and end before the full gait period")
    if not cfg.gap_air_time_min_s < cfg.gap_air_time_max_s < cfg.gait_max_period_s:
        raise ValueError("Gap air-time window must be ordered and shorter than the maximum period")
    if not cfg.gait_contact_off_force_n < cfg.gait_contact_on_force_n:
        raise ValueError("Contact off force must be below the contact on force")
    if cfg.stand_still_lin_command_threshold > cfg.gait_moving_threshold:
        raise ValueError("Standing command threshold must not overlap the moving-gait threshold")


def linear_schedule(iteration: int, initial: float, final: float, start_iteration: int, end_iteration: int) -> float:
    """Linearly interpolate a weight, clamping outside the curriculum interval."""
    if iteration < start_iteration:
        return initial
    if iteration >= end_iteration:
        return final
    progress = (iteration - start_iteration) / (end_iteration - start_iteration)
    return initial + progress * (final - initial)


def reward_weights(cfg: RCDogRewardCfg, iteration: int) -> dict[str, float]:
    """Return all configured weights at an optimizer iteration, without mutation."""
    weights = {
        name: getattr(cfg, name)
        for name in REWARD_NAMES
        if name not in ("lin_vel_z_l2", "base_height_l2")
    }
    for name in ("lin_vel_z_l2", "base_height_l2"):
        weights[name] = linear_schedule(
            iteration,
            getattr(cfg, f"{name}_initial"),
            getattr(cfg, f"{name}_final"),
            getattr(cfg, f"{name}_start_iteration"),
            getattr(cfg, f"{name}_end_iteration"),
        )
    warmup = cfg.gait_reward_warmup_iterations
    scale = min(1.0, max(0.0, iteration / warmup)) if warmup else 1.0
    for name in GAIT_REWARD_NAMES:
        weights[name] *= scale
    return {name: weights[name] for name in REWARD_NAMES}


def track_lin_vel_xy_exp(command: torch.Tensor, root_lin_vel_b: torch.Tensor, std: float = 0.5) -> torch.Tensor:
    error = torch.sum(torch.square(command[:, :2] - root_lin_vel_b[:, :2]), dim=1)
    return torch.exp(-error / std**2)


def track_ang_vel_z_exp(command: torch.Tensor, root_ang_vel_b: torch.Tensor, std: float = 0.5) -> torch.Tensor:
    error = torch.square(command[:, 2] - root_ang_vel_b[:, 2])
    return torch.exp(-error / std**2)


def action_smoothness_l2(
    action: torch.Tensor, previous_action: torch.Tensor, previous_previous_action: torch.Tensor
) -> torch.Tensor:
    """Preserve the original element-wise masking of empty action history."""
    difference = torch.square(action - 2.0 * previous_action + previous_previous_action)
    difference *= previous_action != 0
    difference *= previous_previous_action != 0
    return torch.sum(difference, dim=1)


def base_height(root_pos_w: torch.Tensor, ray_hits_w: torch.Tensor, target_height: float) -> torch.Tensor:
    """Height above the local mean scan; invalid scans fall back to the target."""
    ray_hits_z = ray_hits_w[..., 2]
    invalid = (
        torch.isnan(ray_hits_z).any(dim=1)
        | torch.isinf(ray_hits_z).any(dim=1)
        | (torch.max(torch.abs(ray_hits_z), dim=1).values > 1.0e6)
    )
    base_z = root_pos_w[:, 2]
    ground_z = torch.mean(ray_hits_z, dim=1)
    ground_z = torch.where(invalid, base_z - target_height, ground_z)
    return base_z - ground_z


def undesired_contacts(net_contact_forces_w_history: torch.Tensor, threshold: float) -> torch.Tensor:
    contact = torch.max(torch.norm(net_contact_forces_w_history, dim=-1), dim=1).values > threshold
    return torch.sum(contact, dim=1).float()


def feet_regulation(
    feet_pos_w: torch.Tensor,
    base_pos_w: torch.Tensor,
    feet_lin_vel_w: torch.Tensor,
    measured_base_height: torch.Tensor,
    gravity: tuple[float, float, float],
    base_height_target: float,
    height_ratio: float = 0.025,
) -> torch.Tensor:
    """Horizontal foot-speed penalty with an exponential near-ground weight."""
    gravity_w = torch.tensor(gravity, device=feet_pos_w.device, dtype=feet_pos_w.dtype)
    down_w = gravity_w / torch.norm(gravity_w)
    delta_feet_w = feet_pos_w - base_pos_w.unsqueeze(1)
    feet_to_base_height = torch.sum(delta_feet_w * down_w.view(1, 1, 3), dim=-1)
    feet_height = torch.clamp(measured_base_height.unsqueeze(1) - feet_to_base_height, min=0.0)
    speed_sq = feet_lin_vel_w[..., :2].pow(2).sum(dim=-1)
    return (speed_sq * torch.exp(-feet_height / (height_ratio * base_height_target))).sum(dim=-1)


def hip_pos_penalty_l1(
    joint_pos: torch.Tensor,
    default_joint_pos: torch.Tensor,
    command: torch.Tensor,
    stand_still_scale: float = 1.0,
    command_threshold: float = 0.1,
) -> torch.Tensor:
    command_large = torch.any(torch.abs(command[:, [1, 2]]) > command_threshold, dim=1)
    deviation = torch.linalg.norm(joint_pos - default_joint_pos, dim=1, ord=1)
    return torch.where(command_large, deviation, stand_still_scale * deviation)


def joint_pos_penalty_l1(
    joint_pos: torch.Tensor,
    default_joint_pos: torch.Tensor,
    command: torch.Tensor,
    root_lin_vel_b: torch.Tensor,
    stand_still_scale: float = 1.0,
    velocity_threshold: float = 0.1,
    command_threshold: float = 0.1,
) -> torch.Tensor:
    command_norm = torch.linalg.norm(command, dim=1)
    body_speed = torch.linalg.norm(root_lin_vel_b[:, :2], dim=1)
    deviation = torch.linalg.norm(joint_pos - default_joint_pos, dim=1, ord=1)
    moving = torch.logical_or(command_norm > command_threshold, body_speed > velocity_threshold)
    return torch.where(moving, deviation, stand_still_scale * deviation)


def obstacle_forward_reward_rates(env, command: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Reward route-relative progress without turning route truth into a command.

    The same rule applies to every stones/tires forward episode, irrespective of
    how its commands were sampled. Near-zero lateral/yaw commands permit small
    autonomous corrections; explicit lateral/turn commands restore the original
    tracking terms and fade out this route supervision. All new rates are zero
    when the forward command is released, and standing earns no progress bonus.
    """
    cfg = env.cfg.rewards
    robot = env._robot.data
    delta = env._env_goals[:, -1, :2] - env._env_goals[:, 0, :2]
    route_length = torch.linalg.vector_norm(delta, dim=1)
    tangent = delta / route_length.clamp_min(1.0e-6).unsqueeze(1)
    normal = torch.stack((-tangent[:, 1], tangent[:, 0]), dim=1)
    target_speed = torch.linalg.vector_norm(command[:, :2], dim=1)
    moving = ((env._stepping_stones_mask | env._tires_mask)
              & (command[:, 0] > cfg.obstacle_forward_command_threshold)
              & (route_length > 1.0e-6))
    manual_steering = torch.maximum(
        command[:, 1].abs() / cfg.obstacle_explicit_lateral_command,
        command[:, 2].abs() / cfg.obstacle_explicit_yaw_command,
    ).clamp(0.0, 1.0)
    route_strength = moving.float() * (1.0 - manual_steering)
    tracking_scale = 1.0 - (1.0 - cfg.obstacle_forward_tracking_scale) * route_strength

    # COM speed matches the existing body-frame XY tracking convention. The
    # target is the final, slew-limited command, including during start/stop.
    along_speed = (robot.root_com_lin_vel_w[:, :2] * tangent).sum(dim=1)
    speed_ratio = along_speed / target_speed.clamp_min(cfg.obstacle_forward_command_threshold)
    moving_fraction = speed_ratio.clamp(0.0, 1.0)
    speed_error = (along_speed - target_speed) / cfg.obstacle_forward_speed_std
    cross_track = ((robot.root_pos_w[:, :2] - env._env_goals[:, 0, :2]) * normal).sum(dim=1)
    # IsaacLab quaternions are wxyz; yaw's forward axis is independent of the
    # world's route direction, including reversed routes and rotated scenes.
    w, x, y, z = robot.root_quat_w.unbind(dim=1)
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y.square() + z.square()))
    route_yaw = torch.atan2(tangent[:, 1], tangent[:, 0])
    yaw_delta = yaw - route_yaw
    yaw_error = torch.atan2(torch.sin(yaw_delta), torch.cos(yaw_delta))
    normalized_yaw_error = (yaw_error / math.radians(cfg.obstacle_heading_std_deg)).clamp(-3.0, 3.0)
    rates = {
        "obstacle_forward_progress": route_strength * speed_ratio.clamp(-1.0, 1.0),
        "obstacle_forward_speed_exp": route_strength * torch.exp(-speed_error.square()) * moving_fraction,
        "obstacle_cross_track_l2": route_strength * (cross_track / cfg.obstacle_cross_track_scale_m).square(),
        "obstacle_heading_error_l2": route_strength * normalized_yaw_error.square(),
    }
    return rates, tracking_scale


def stone_foot_placement_l2(env, command: torch.Tensor) -> torch.Tensor:
    """Guide low feet toward any safe top surface without fixing a foot sequence."""
    cfg = env.cfg.rewards
    xy, sole_z = env._foot_soles()
    bounds = torch.cat((env._stone_bounds, env._stone_platforms), dim=1)
    margin = cfg.stone_foot_placement_margin_m
    # Bounds are [x_low, x_high, y_low, y_high], all in world coordinates.
    low = bounds[:, None, :, [0, 2]] + margin
    high = bounds[:, None, :, [1, 3]] - margin
    outside = torch.maximum(low - xy[:, :, None], xy[:, :, None] - high).clamp_min(0.0)
    distance_sq = outside.square().sum(dim=-1).amin(dim=-1)
    top = env._obstacle_height[:, None]
    below_top = (top - sole_z).clamp_min(0.0)
    scale = cfg.stone_foot_placement_scale_m
    error = ((distance_sq + below_top.square()) / scale**2).clamp(max=4.0)
    above = (sole_z - top - cfg.stone_foot_placement_swing_free_m).clamp_min(0.0)
    height_weight = torch.exp(-(above / cfg.stone_foot_placement_swing_fade_m).square())
    obstacle = env._obstacle_bounds
    inside_x = (xy[..., 0] > obstacle[:, None, 0]) & (xy[..., 0] < obstacle[:, None, 1])
    moving = env._stepping_stones_mask & (command[:, 0] > cfg.obstacle_forward_command_threshold)
    return moving.float() * (inside_x * height_weight * error).mean(dim=1)


def compute_reward_rates(env) -> dict[str, torch.Tensor]:
    """Read environment tensors and return unweighted reward rates.

    Weighting, ``step_dt``, and episode logging belong to the environment, so
    they are applied exactly once and share the same configured term names.
    """
    cfg = env.cfg.rewards
    robot = env._robot.data
    command = torch.cat([env._cmd_lin_vel, env._cmd_ang_vel], dim=-1)
    standing = standing_command_mask(
        env._cmd_lin_vel, env._cmd_ang_vel, env._flat_terrain_mask, cfg
    )
    measured_height = robot.root_pos_w[:, 2] - env._support_surface_z
    out_of_limits = -(robot.joint_pos - robot.soft_joint_pos_limits[:, :, 0]).clip(max=0.0)
    out_of_limits += (robot.joint_pos - robot.soft_joint_pos_limits[:, :, 1]).clip(min=0.0)
    height_error = torch.square(measured_height - cfg.base_height_target)
    height_error = torch.where(env._stepping_stones_mask | env._tires_mask, 0.0, height_error)
    if not cfg.base_height_penalty_on_gaps:
        height_error = height_error * (~env._gap_terrain_mask)

    obstacle_rates, tracking_scale = obstacle_forward_reward_rates(env, command)
    rates = {
        "track_lin_vel_xy_exp": tracking_scale * track_lin_vel_xy_exp(command, robot.root_com_lin_vel_b, cfg.track_lin_vel_xy_std),
        "track_ang_vel_z_exp": tracking_scale * track_ang_vel_z_exp(command, robot.root_ang_vel_b, cfg.track_ang_vel_z_std),
        "lin_vel_z_l2": torch.square(robot.root_lin_vel_b[:, 2]),
        "ang_vel_xy_l2": torch.sum(torch.square(robot.root_ang_vel_b[:, :2]), dim=1),
        "joint_acc_l2": torch.sum(torch.square(robot.joint_acc), dim=1),
        "joint_power": torch.sum(torch.abs(robot.joint_vel * robot.applied_torque), dim=1),
        "joint_torques_l2": torch.sum(torch.square(robot.applied_torque), dim=1),
        "base_height_l2": height_error,
        # Convert discrete contact events to rates before the common step_dt integration.
        "stone_first_contact": env._new_stone_contacts / env.step_dt,
        "stone_single_ground_contact": env._stone_single_ground_contact.float() / env.step_dt,
        "stone_foot_placement_l2": stone_foot_placement_l2(env, command),
        "action_rate_l2": torch.sum(torch.square(env._actions - env._previous_actions), dim=1),
        "action_smoothness_l2": action_smoothness_l2(
            env._actions, env._previous_actions, env._previous_previous_actions
        ),
        "undesired_contacts": undesired_contacts(
            env._contact_sensor.data.net_forces_w_history[:, :, env._undesired_contact_body_ids_cs],
            cfg.undesired_contact_threshold,
        ),
        "joint_pos_limits": torch.sum(out_of_limits, dim=1),
        "feet_regulation": feet_regulation(
            robot.body_pos_w[:, env._feet_ids_bd],
            robot.root_pos_w,
            robot.body_lin_vel_w[:, env._feet_ids_bd],
            measured_height,
            env.cfg.sim.gravity,
            cfg.base_height_target,
            cfg.feet_regulation_height_ratio,
        ),
        "hip_pos_penalty_l1": hip_pos_penalty_l1(
            robot.joint_pos[:, env._hip_ids_jt],
            robot.default_joint_pos[:, env._hip_ids_jt],
            command,
            cfg.hip_stand_still_scale,
            cfg.hip_command_threshold,
        ),
        "joint_pos_penalty_l1": joint_pos_penalty_l1(
            robot.joint_pos[:, env._thigh_calf_ids_jt],
            robot.default_joint_pos[:, env._thigh_calf_ids_jt],
            command,
            robot.root_lin_vel_b,
            cfg.joint_stand_still_scale,
            cfg.joint_velocity_threshold,
            cfg.joint_command_threshold,
        ),
    }
    rates.update(obstacle_rates)
    # The thin wall permits climbing: release only its local movement/contact penalties.
    for name in ("base_height_l2", "undesired_contacts", "lin_vel_z_l2", "ang_vel_xy_l2"):
        rates[name] = torch.where(env._wall_climb_mask, 0.0, rates[name])
    # During standing, pose error belongs only to the dedicated L2 term.
    # Reuse the exact same command/terrain mask, including during push recovery.
    for name in ("hip_pos_penalty_l1", "joint_pos_penalty_l1"):
        rates[name] = torch.where(standing, 0.0, rates[name])
    # The stateful touchdown tracker advances once in _get_rewards, never in
    # observation reads. Keeping this collector pure also permits diagnostics.
    timing_rates = getattr(env, "_gait_reward_rates", {})
    for name in GAIT_REWARD_NAMES:
        rates[name] = timing_rates.get(name, torch.zeros_like(height_error))
    rates.update(standing_reward_rates(robot.joint_pos, robot.default_joint_pos, standing))
    return rates
