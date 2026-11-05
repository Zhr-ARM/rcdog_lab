"""Contact-event gait rewards with no phase observation or simulator imports.

``gait_events_per_cycle / gait_frequency_hz`` sets each foot's target cycle:
2 / 2.5 gives 0.8 s. The rewards impose no phase relationship between feet
and do not guarantee alternating diagonal-pair landings.

Both outputs are *rates*. The environment must multiply them by its
control-step duration exactly once. Event rewards use the measured cycle
duration divided by ``dt`` so rapid contact events cannot earn a larger reward
merely by occurring more often. Timing and landing events share one debounced
contact stream. Call ``update`` once after each control step, and ``reset`` on
episode resets.
"""

from __future__ import annotations

import math

import torch


class FootTimingRewards:
    """Track FL, FR, RL, RR foot timing independently for a batch of robots."""

    def __init__(self, num_envs: int, device):
        self.num_envs = num_envs
        self.device = torch.device(device)
        feet_shape = (num_envs, 4)
        self._contact = torch.zeros(feet_shape, dtype=torch.bool, device=self.device)
        self._transition_steps = torch.zeros(feet_shape, dtype=torch.long, device=self.device)
        self._baseline_valid = torch.zeros_like(self._contact)
        self._has_liftoff = torch.zeros_like(self._contact)
        self._cycle_s = torch.zeros(feet_shape, device=self.device)
        self._air_s = torch.zeros(feet_shape, device=self.device)
        self._last_support_z = torch.zeros(feet_shape, device=self.device)
        self._liftoff_z = torch.zeros(feet_shape, device=self.device)
        self._previous_command = torch.zeros((num_envs, 2), device=self.device)
        self._previous_flat = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self._previous_gap = torch.zeros_like(self._previous_flat)
        self._have_previous = torch.zeros_like(self._previous_flat)
        # Diagnostics refer to the most recent debounced landing. A zero period
        # indicates a landing without a complete, continuously eligible cycle.
        self.last_period_s = torch.zeros(feet_shape, device=self.device)
        self.last_air_time_s = torch.zeros(feet_shape, device=self.device)
        self.valid_touchdown = torch.zeros_like(self._contact)

    def reset(self, env_ids=None):
        """Clear only the selected environments, including contact debouncing."""
        ids = slice(None) if env_ids is None else env_ids
        for value in vars(self).values():
            if isinstance(value, torch.Tensor):
                value[ids] = 0

    @torch.no_grad()
    def update(
        self,
        contact_forces_w,
        feet_pos_w,
        projected_gravity_b,
        command_xy,
        velocity_xy,
        flat_mask,
        gap_mask,
        failed,
        dt: float,
        cfg,
    ) -> dict[str, torch.Tensor]:
        """Return foot-air-time and frequency reward rates.

        Support uses upward world force with hysteresis and consecutive-sample
        debouncing. Initial landings establish a baseline without a bonus.
        Standing, failure, loss of upright posture, terrain-type changes, and
        large command changes invalidate the complete cycle. Small continuous
        waypoint-command changes are allowed. Actual forward speed gates only
        payment, allowing timing state to develop while the robot accelerates.
        Gap landing height is checked against the last actual
        supporting foot height, before the contact-debounce delay.
        """
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("Gait reward dt must be finite and positive.")
        frequency = float(cfg.gait_frequency_hz)
        events_per_cycle = float(cfg.gait_events_per_cycle)
        duty_factor = float(cfg.gait_duty_factor)
        if frequency <= 0.0 or events_per_cycle <= 0.0 or not 0.0 < duty_factor < 1.0:
            raise ValueError("Gait frequency/events must be positive and duty factor must be between 0 and 1.")
        if cfg.gait_period_std_s <= 0.0 or cfg.feet_air_time_std_s <= 0.0:
            raise ValueError("Gait reward Gaussian widths must be positive.")
        debounce = int(cfg.gait_contact_debounce_steps)
        if debounce < 1 or cfg.gait_contact_on_force_n <= cfg.gait_contact_off_force_n:
            raise ValueError("Gait contact debouncing requires >=1 steps and on force greater than off force.")

        flat = flat_mask.bool()
        gap = gap_mask.bool()
        command_speed = torch.linalg.vector_norm(command_xy, dim=-1)
        finite = (
            torch.isfinite(contact_forces_w).all(dim=(1, 2))
            & torch.isfinite(feet_pos_w).all(dim=(1, 2))
            & torch.isfinite(projected_gravity_b).all(dim=1)
            & torch.isfinite(command_xy).all(dim=1)
            & torch.isfinite(velocity_xy).all(dim=1)
        )
        healthy = finite & ~failed.bool() & (-projected_gravity_b[:, 2] > cfg.gait_min_upright_cos)
        eligible = healthy & (command_speed > cfg.gait_moving_threshold) & ~(flat & gap)
        previous_speed = torch.linalg.vector_norm(self._previous_command, dim=-1)
        command_change = torch.linalg.vector_norm(command_xy - self._previous_command, dim=-1)
        # Do not reset on the small, continuous changes of a waypoint command.
        # Resampling can also explicitly reset the corresponding environments.
        command_jump = command_change > torch.clamp(0.5 * previous_speed, min=0.2)
        terrain_change = (flat != self._previous_flat) | (gap != self._previous_gap)
        invalidate = ~eligible | (self._have_previous & (command_jump | terrain_change))
        self._baseline_valid[invalidate] = False
        self._has_liftoff[invalidate] = False
        self._cycle_s[invalidate] = 0.0
        self._cycle_s += self._baseline_valid * dt

        previous_contact = self._contact.clone()
        force_z = contact_forces_w[:, :, 2]
        desired_contact = torch.where(
            previous_contact,
            force_z > cfg.gait_contact_off_force_n,
            force_z >= cfg.gait_contact_on_force_n,
        )
        changing = desired_contact != previous_contact
        self._transition_steps = torch.where(changing, self._transition_steps + 1, 0)
        transition = self._transition_steps >= debounce
        self._contact = torch.where(transition, desired_contact, previous_contact)
        self._transition_steps[transition] = 0
        touchdown = ~previous_contact & self._contact
        liftoff = previous_contact & ~self._contact

        supporting = self._contact & (force_z > cfg.gait_contact_off_force_n)
        self._last_support_z = torch.where(supporting, feet_pos_w[:, :, 2], self._last_support_z)
        self._liftoff_z = torch.where(liftoff, self._last_support_z, self._liftoff_z)
        self._has_liftoff |= liftoff & self._baseline_valid & eligible[:, None]
        period = self._cycle_s
        air_time = self._air_s
        max_period = float(cfg.gait_max_period_s)
        # Downward steps and slopes are legitimate outside gap terrain. On a
        # gap, a deep landing relative to the old support usually means falling
        # onto the ditch floor rather than completing the crossing.
        safe_landing = ~gap[:, None] | (
            feet_pos_w[:, :, 2] >= self._liftoff_z - cfg.gait_landing_height_tolerance_m
        )
        min_air = torch.where(gap, cfg.gap_air_time_min_s, cfg.feet_air_time_min_s)[:, None]
        max_air = torch.where(gap, cfg.gap_air_time_max_s, cfg.feet_air_time_max_s)[:, None]
        forward_speed = torch.sum(velocity_xy * command_xy, dim=1) / command_speed.clamp_min(1.0e-6)
        pay = eligible & (forward_speed > cfg.gait_min_forward_speed)
        valid = (
            touchdown
            & self._baseline_valid
            & self._has_liftoff
            & pay[:, None]
            & (period > 0.0)
            & (period <= max_period + 1.0e-6)
            & (air_time >= min_air - 1.0e-6)
            & (air_time <= max_air + 1.0e-6)
            & safe_landing
        )

        target_period = events_per_cycle / frequency
        target_air_time = (1.0 - duty_factor) * target_period
        normal_air_score = torch.exp(-torch.square((air_time - target_air_time) / cfg.feet_air_time_std_s))
        air_score = torch.where(gap[:, None], torch.ones_like(normal_air_score), normal_air_score)
        frequency_score = torch.exp(-torch.square((period - target_period) / cfg.gait_period_std_s))
        cadence_terrain = ~gap
        if cfg.gait_frequency_flat_only:
            cadence_terrain &= flat
        normalization = period.clamp(min=0.0, max=max_period) / dt / 4.0
        air_reward = torch.sum(torch.where(valid, normalization * air_score, 0.0), dim=1)
        frequency_reward = torch.sum(
            torch.where(valid & cadence_terrain[:, None], normalization * frequency_score, 0.0), dim=1
        )

        self.valid_touchdown.copy_(valid)
        self.last_period_s = torch.where(
            touchdown, torch.where(self._baseline_valid, period, 0.0), self.last_period_s
        )
        self.last_air_time_s = torch.where(touchdown, air_time, self.last_air_time_s)

        # Landing ends the old cycle and can establish the next baseline.
        self._baseline_valid = torch.where(touchdown, eligible[:, None], self._baseline_valid)
        self._has_liftoff &= ~touchdown
        self._cycle_s = torch.where(touchdown, 0.0, self._cycle_s)
        self._air_s = torch.where(self._contact, 0.0, self._air_s + dt)
        self._previous_command.copy_(command_xy)
        self._previous_flat.copy_(flat)
        self._previous_gap.copy_(gap)
        self._have_previous[:] = True
        return {
            "feet_air_time": air_reward,
            "gait_frequency": frequency_reward,
        }
