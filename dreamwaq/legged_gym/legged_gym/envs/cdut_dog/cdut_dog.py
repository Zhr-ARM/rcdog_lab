import torch
from isaacgym.torch_utils import quat_apply, torch_rand_float

from legged_gym.envs.base.legged_robot import LeggedRobot


class CdutDog(LeggedRobot):
    """CDUT Dog environment subclass.

    Preserves LeggedRobot's dual-delay DR (obs_delay_range + substep action_delay_range_ms),
    while isolating CDUT-Dog-specific 45-dim noise alignment, per-episode motor encoder
    zero-position offset randomization, command deadzone sampling, and reward customizations.
    """

    def _init_buffers(self):
        super()._init_buffers()
        self.hip_indices = torch.tensor(
            [i for i, name in enumerate(self.dof_names) if "hip" in name],
            dtype=torch.long,
            device=self.device,
        )
        self.is_standing_cmd = torch.zeros(
            self.num_envs,
            dtype=torch.bool,
            device=self.device,
            requires_grad=False,
        )
        self.motor_zero_offset = torch.zeros(
            self.num_envs,
            self.num_dof,
            dtype=torch.float,
            device=self.device,
            requires_grad=False,
        )
        if getattr(self.cfg.domain_rand, "randomize_motor_zero_offset", False):
            self._resample_motor_zero_offset(self.env_idx_arange)

    def _resample_motor_zero_offset(self, env_ids):
        """Sample per-episode constant encoder zero-position offset [rad]."""
        if len(env_ids) == 0:
            return
        offset_min, offset_max = getattr(
            self.cfg.domain_rand, "motor_zero_offset_range", [-0.05, 0.05]
        )
        self.motor_zero_offset[env_ids] = (
            torch.rand_like(self.motor_zero_offset[env_ids])
            * (float(offset_max) - float(offset_min))
            + float(offset_min)
        )

    def reset_idx(self, env_ids):
        super().reset_idx(env_ids)
        if len(env_ids) == 0:
            return
        if hasattr(self, "is_standing_cmd"):
            stand_reset = env_ids[self.is_standing_cmd[env_ids]]
            if len(stand_reset) > 0:
                self.commands[stand_reset, :3] = 0.0
        if getattr(self.cfg.domain_rand, "randomize_motor_zero_offset", False):
            self._resample_motor_zero_offset(env_ids)
        else:
            self.motor_zero_offset[env_ids] = 0.0

    def _post_physics_step_callback(self):
        super()._post_physics_step_callback()
        if hasattr(self, "is_standing_cmd") and torch.any(self.is_standing_cmd):
            self.commands[self.is_standing_cmd, :3] = 0.0

    def compute_observations(self):
        super().compute_observations()
        if getattr(self.cfg.domain_rand, "randomize_motor_zero_offset", False):
            pos_scale = (
                self.obs_scales.dof_pos
                if bool(self.cfg.normalization.fixed_norm)
                else 1.0
            )
            dof_pos_start = 9 if (self.cenet or self.base or self.estnet) else 12
            self.obs_buf[:, dof_pos_start : dof_pos_start + self.num_dof] += (
                self.motor_zero_offset * pos_scale
            )

    def _compute_torques(self, actions):
        """Compute PD torques with per-episode encoder zero-position offset."""
        if (
            self.cfg.control.control_type == "P"
            and getattr(self.cfg.domain_rand, "randomize_motor_zero_offset", False)
        ):
            actions_scaled = actions * self.action_scales
            if self.cfg.domain_rand.randomize_p_gains:
                self.p_gains_randomized = (
                    self.p_gains.clone() * self.p_gains_randomness
                )
            else:
                self.p_gains_randomized = self.p_gains.clone()

            if self.cfg.domain_rand.randomize_d_gains:
                self.d_gains_randomized = (
                    self.d_gains.clone() * self.d_gains_randomness
                )
            else:
                self.d_gains_randomized = self.d_gains.clone()

            dof_pos_measured = self.dof_pos + self.motor_zero_offset
            torques = (
                self.p_gains_randomized
                * (actions_scaled + self.default_dof_pos - dof_pos_measured)
                - self.d_gains_randomized * self.dof_vel
            )

            if self.cfg.domain_rand.randomize_motor_strength:
                torques = torques.clone() * self.motor_strength_randomness

            return torch.clip(torques, -self.torque_limits, self.torque_limits)

        return super()._compute_torques(actions)

    def _get_noise_scale_vec(self, cfg):
        """Return noise scale vector strictly aligned with 45-dim CENet obs_buf.

        Layout (fixed_norm=False -> raw physical units, no obs_scales multiplication):
          [ 0: 3] base_ang_vel
          [ 3: 6] projected_gravity
          [ 6: 9] commands (no noise)
          [ 9:21] dof_pos
          [21:33] dof_vel
          [33:45] last_actions (no noise)
        """
        noise_vec = torch.zeros_like(self.obs_buf[0])
        self.add_noise = self.cfg.noise.add_noise
        noise_scales = self.cfg.noise.noise_scales
        noise_level = self.cfg.noise.noise_level

        fixed_norm = bool(self.cfg.normalization.fixed_norm)
        ang_s = self.obs_scales.ang_vel if fixed_norm else 1.0
        pos_s = self.obs_scales.dof_pos if fixed_norm else 1.0
        vel_s = self.obs_scales.dof_vel if fixed_norm else 1.0

        assert noise_vec.shape[0] == 45, (
            f"CdutDog._get_noise_scale_vec expects 45-dim CENet obs, got {noise_vec.shape[0]}"
        )
        noise_vec[0:3] = noise_scales.ang_vel * noise_level * ang_s
        noise_vec[3:6] = noise_scales.gravity * noise_level
        noise_vec[6:9] = 0.0  # commands
        noise_vec[9:21] = noise_scales.dof_pos * noise_level * pos_s
        noise_vec[21:33] = noise_scales.dof_vel * noise_level * vel_s
        noise_vec[33:45] = 0.0  # last_actions
        return noise_vec

    def _resample_commands(self, env_ids):
        """Sample velocity commands with a 0.1 m/s linear velocity deadzone."""
        self.commands[env_ids, 0] = torch_rand_float(
            self.command_ranges["lin_vel_x"][0],
            self.command_ranges["lin_vel_x"][1],
            (len(env_ids), 1),
            device=self.device,
        ).squeeze(1)
        self.commands[env_ids, 1] = torch_rand_float(
            self.command_ranges["lin_vel_y"][0],
            self.command_ranges["lin_vel_y"][1],
            (len(env_ids), 1),
            device=self.device,
        ).squeeze(1)

        if self.cfg.commands.heading_command:
            self.commands[env_ids, 3] = torch_rand_float(
                self.command_ranges["heading"][0],
                self.command_ranges["heading"][1],
                (len(env_ids), 1),
                device=self.device,
            ).squeeze(1)
        else:
            self.commands[env_ids, 2] = torch_rand_float(
                self.command_ranges["ang_vel_yaw"][0],
                self.command_ranges["ang_vel_yaw"][1],
                (len(env_ids), 1),
                device=self.device,
            ).squeeze(1)

        # Deadzone: set small linear velocity commands (< 0.1 m/s) to zero
        lin_deadzone = float(getattr(self.cfg.commands, "lin_vel_deadzone", 0.1))
        self.commands[env_ids, :2] *= (
            torch.norm(self.commands[env_ids, :2], dim=1) > lin_deadzone
        ).unsqueeze(1)

        if not hasattr(self, "is_standing_cmd"):
            self.is_standing_cmd = torch.zeros(
                self.num_envs, dtype=torch.bool, device=self.device, requires_grad=False
            )

        if not self.cfg.commands.inference_policy:
            zero_prob = float(getattr(self.cfg.commands, "zero_cmd_prob", 0.0))
            if zero_prob > 0.0 and len(env_ids) > 0:
                stand_mask = torch.rand(len(env_ids), device=self.device) < zero_prob
                self.is_standing_cmd[env_ids] = stand_mask
                stand_ids = env_ids[stand_mask]
                if len(stand_ids) > 0:
                    self.commands[stand_ids, :3] = 0.0
                    if self.cfg.commands.heading_command:
                        forward = quat_apply(
                            self.base_quat[stand_ids], self.forward_vec[stand_ids]
                        )
                        self.commands[stand_ids, 3] = torch.atan2(
                            forward[:, 1], forward[:, 0]
                        )
            else:
                self.is_standing_cmd[env_ids] = False
        else:
            self.is_standing_cmd[env_ids] = False

        if self.cfg.commands.inference_policy:
            if self.cfg.commands.inference_command == "x":
                self.commands[env_ids, 0] = 1.0
                self.commands[env_ids, 1] = 0.0
                self.commands[env_ids, 2] = 0.0
                self.commands[env_ids, 3] = 0.0
            elif self.cfg.commands.inference_command == "y":
                self.commands[env_ids, 0] = 0.0
                self.commands[env_ids, 1] = 1.0
                self.commands[env_ids, 2] = 0.0
                self.commands[env_ids, 3] = 0.0
            elif self.cfg.commands.inference_command == "mix":
                self.commands[env_ids, 0] = torch_rand_float(
                    self.command_ranges["lin_vel_x"][0],
                    self.command_ranges["lin_vel_x"][1],
                    (len(env_ids), 1),
                    device=self.device,
                ).squeeze(1)
                self.commands[env_ids, 1] = torch_rand_float(
                    self.command_ranges["lin_vel_y"][0],
                    self.command_ranges["lin_vel_y"][1],
                    (len(env_ids), 1),
                    device=self.device,
                ).squeeze(1)
                self.commands[env_ids, 3] = torch_rand_float(
                    self.command_ranges["heading"][0],
                    self.command_ranges["heading"][1],
                    (len(env_ids), 1),
                    device=self.device,
                ).squeeze(1)

    # ------------------------------------------------------------------
    # CDUT-Dog custom / overridden reward functions
    # ------------------------------------------------------------------

    def _reward_stand_still(self):
        """Penalize pose deviation & joint motion at zero command with terrain-flatness gating.

        Uses external terrain height span under the 4 feet (un-hackable by body tilting):
          - Flat ground / platforms (span <= 3cm): 100% pose deviation penalty + velocity damping
          - Stairs / steep slopes (span >= 10cm): smooth ramp down to 15% pose weight + full velocity damping
        """
        lin_deadzone = float(getattr(self.cfg.commands, "lin_vel_deadzone", 0.1))
        ang_deadzone = float(getattr(self.cfg.commands, "ang_vel_deadzone", 0.1))
        lin_still = torch.norm(self.commands[:, :2], dim=1) < lin_deadzone
        ang_still = torch.abs(self.commands[:, 2]) < ang_deadzone
        mask = (lin_still & ang_still).float()

        feet_h = getattr(self, "measured_heights_under_feet", None)
        if isinstance(feet_h, torch.Tensor) and feet_h.ndim == 2:
            h_span = feet_h.max(dim=1).values - feet_h.min(dim=1).values
            flat_span = float(getattr(self.cfg.rewards, "stand_still_flat_span_m", 0.03))
            stair_span = float(getattr(self.cfg.rewards, "stand_still_stair_span_m", 0.10))
            min_w = float(getattr(self.cfg.rewards, "stand_still_stair_weight", 0.15))
            denom = max(stair_span - flat_span, 1e-4)
            pose_weight = torch.clamp(
                1.0 - (1.0 - min_w) * (h_span - flat_span).clamp(min=0.0) / denom,
                min=min_w,
                max=1.0,
            )
        else:
            pose_weight = 1.0

        vel_w = float(getattr(self.cfg.rewards, "stand_still_vel_weight", 0.05))
        foot_w = float(getattr(self.cfg.rewards, "stand_still_unloaded_foot_weight", 1.0))
        min_fz = max(float(getattr(self.cfg.rewards, "stand_still_min_foot_force_n", 5.0)), 1e-3)

        pose_err = torch.sum(torch.abs(self.dof_pos - self.default_dof_pos), dim=1)
        vel_err = torch.sum(torch.abs(self.dof_vel), dim=1)
        # Smoothly penalize any lifted or unloaded foot (fz < 5N) across ALL terrains (eliminates 3-legged stand)
        fz = self.contact_forces[:, self.feet_indices, 2].clamp(min=0.0)
        unloaded_feet_err = torch.sum((1.0 - fz / min_fz).clamp(min=0.0, max=1.0), dim=1)
        return (pose_weight * pose_err + vel_w * vel_err + foot_w * unloaded_feet_err) * mask

    def _reward_hip_pos(self):
        """Penalize hip roll joint deviation from default pose (prevents inward stance)."""
        if len(self.hip_indices) == 0:
            return torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        return torch.sum(
            torch.square(
                self.dof_pos[:, self.hip_indices]
                - self.default_dof_pos[:, self.hip_indices]
            ),
            dim=1,
        )

    def _reward_feet_stumble(self):
        """Penalize feet hitting vertical surfaces (bridges base _reward_stumble naming)."""
        f_xy = torch.norm(self.contact_forces[:, self.feet_indices, :2], dim=2)
        f_z = torch.abs(self.contact_forces[:, self.feet_indices, 2])
        return torch.any((f_xy > 5.0 * f_z) & (f_xy > 1.0), dim=1).float()

    def _reward_feet_air_time(self):
        """Reward clean swing duration above feet_air_time_target (default 0.16s for trot)."""
        contact = self.contact_forces[:, self.feet_indices, 2] > 1.0
        contact_filt = torch.logical_or(contact, self.last_contacts)
        self.last_contacts = contact
        first_contact = (self.feet_air_time > 0.0) * contact_filt
        self.feet_air_time += self.dt
        air_target = float(getattr(self.cfg.rewards, "feet_air_time_target", 0.5))
        air_diff = torch.clamp(self.feet_air_time - air_target, min=-0.25, max=0.25)
        rew_air_time = torch.sum(air_diff * first_contact, dim=1)
        lin_deadzone = float(getattr(self.cfg.commands, "lin_vel_deadzone", 0.1))
        ang_deadzone = float(getattr(self.cfg.commands, "ang_vel_deadzone", 0.1))
        moving = (torch.norm(self.commands[:, :2], dim=1) > lin_deadzone) | (
            torch.abs(self.commands[:, 2]) > ang_deadzone
        )
        rew_air_time *= moving
        self.feet_air_time *= ~contact_filt
        return rew_air_time

    def _reward_feet_slip(self):
        """Penalize horizontal foot velocity while foot is in ground contact (anti-scuffing)."""
        contact = torch.norm(self.contact_forces[:, self.feet_indices, :3], dim=-1) > 1.0
        foot_vel_xy_sq = torch.sum(torch.square(self.feet_vel[:, :, :2]), dim=-1)
        return torch.sum(foot_vel_xy_sq * contact.float(), dim=-1)
