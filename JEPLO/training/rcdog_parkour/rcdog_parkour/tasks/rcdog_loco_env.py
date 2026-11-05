"""RCDog execution hooks with robot-owned, explicit training parameters.

The shared JEPLO environment still creates the scene and manages resets,
terrain goals and visualization. RCDog owns observations, commands, rewards
and termination thresholds here. Flat and rough use the same perception path.
"""
from __future__ import annotations

import torch
import isaaclab.utils.math as math_utils
from go2_parkour.tasks.go2_loco_env import Go2LocoEnv
from go2_parkour.tasks.command_curriculum import update_direct_command_max_distance
from .rcdog_loco_env_cfg import RCDogLocoEnvCfg
from .mdp.rewards import base_height, compute_reward_rates, reward_weights
from .mdp.joint_targets import JointTargetLimiter
from .mdp.gait_rewards import FootTimingRewards
from .robocon_terrains import gap_combo_layout, stepping_stones_layout, tires_layout, tire_segment_geometry, _route


class RCDogLocoEnv(Go2LocoEnv):
    cfg: RCDogLocoEnvCfg

    def __init__(self, cfg, render_mode=None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        # Resolve hip indices from the articulation, not a presumed policy order.
        self._joint_action_scale = torch.full(
            (self._num_actions,), float(cfg.action_scale),
            dtype=self._actions.dtype, device=self.device,
        )
        if cfg.hip_action_scale is not None:
            self._joint_action_scale[self._hip_ids_jt] = float(cfg.hip_action_scale)
        commands = cfg.commands
        self._cmd_commands_low = torch.tensor(
            [commands.lin_vel_x[0], commands.lin_vel_y[0], commands.ang_vel_z[0]], device=self.device)
        self._cmd_commands_high = torch.tensor(
            [commands.lin_vel_x[1], commands.lin_vel_y[1], commands.ang_vel_z[1]], device=self.device)
        self._cmd_not_zero_out_prob = torch.tensor(commands.nonzero_probability, device=self.device)
        self._foot_timing_rewards = FootTimingRewards(self.num_envs, self.device)
        self._gait_reward_rates = {
            name: torch.zeros(self.num_envs, device=self.device)
            for name in ("feet_air_time", "gait_frequency")
        }
        self._joint_target_limiter = None
        if cfg.joint_target_limit_factor is not None:
            self._joint_target_limiter = JointTargetLimiter(
                self._robot.data.joint_pos_limits,
                cfg.joint_target_velocity_limits,
                self.physics_dt,
                limit_factor=cfg.joint_target_limit_factor,
                absolute_clip=cfg.action_target_clip,
            )
            self._joint_target_limiter.reset(self._robot.data.joint_pos)
        self._update_reward_weights()

        # Per-environment statistics: teacher success cannot promote a student.
        settings = cfg.terrain_settings
        self._level_attempts = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._level_successes = torch.zeros_like(self._level_attempts)
        self._l4_count = torch.zeros_like(self._level_attempts)
        self._l4_outcomes = torch.zeros(
            (self.num_envs, settings.advanced_unlock_window), dtype=torch.bool, device=self.device)
        self._stone_frontier_levels = self._terrain.terrain_levels.clone()
        self._stone_review_episode = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._stone_l4_success = torch.zeros_like(self._stone_review_episode)
        self._stone_ground_events = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._stone_touched_ground = torch.zeros_like(self._stone_review_episode)
        self._intent_clean_counts = torch.zeros((self.num_envs, 5), dtype=torch.long, device=self.device)
        self._intent_clean_outcomes = torch.zeros(
            (self.num_envs, 5, settings.stone_clean_window), dtype=torch.bool, device=self.device)
        self._intent_entry_stage = torch.zeros((self.num_envs, 5), dtype=torch.long, device=self.device)
        self._route_success = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._route_has_moved = torch.zeros_like(self._route_success)
        self._route_finish_time = torch.zeros(self.num_envs, device=self.device)
        self._route_fall_time = torch.zeros_like(self._route_finish_time)
        self._route_stall_time = torch.zeros_like(self._route_finish_time)
        self._route_progress = torch.zeros(self.num_envs, device=self.device)
        self._terrain_type_masks = {
            name: torch.as_tensor(self._env_terrain_names[:, -1] == name, device=self.device)
            for name in cfg.terrain.terrain_generator.sub_terrains
        }
        self._route_half_width = torch.zeros(self.num_envs, device=self.device)
        self._route_reversed = torch.zeros_like(self._route_success)
        self._gap_full_route = torch.ones_like(self._route_success)
        self._gap_crossed = torch.zeros_like(self._route_success)
        self._wall_crossed = torch.zeros_like(self._route_success)
        self._bridge_entered = torch.zeros_like(self._route_success)
        self._bridge_crossed = torch.zeros_like(self._route_success)
        self._gap_step_contacts = torch.zeros((self.num_envs, 3), dtype=torch.bool, device=self.device)
        self._stone_contacts = torch.zeros((self.num_envs, 6), dtype=torch.bool, device=self.device)
        self._stone_exit_contact = torch.zeros_like(self._route_success)
        self._new_stone_contacts = torch.zeros(self.num_envs, device=self.device)
        self._stone_single_ground_contact = torch.zeros_like(self._route_success)
        self._stone_ground_contacts = torch.zeros((self.num_envs, 4), dtype=torch.bool, device=self.device)
        self._stone_bounds = torch.zeros((self.num_envs, 6, 4), device=self.device)
        self._stone_platforms = torch.zeros((self.num_envs, 2, 4), device=self.device)
        self._tire_centers = torch.zeros((self.num_envs, 8, 2), device=self.device)
        self._tire_radii = torch.ones((self.num_envs, 2), device=self.device)
        self._discrete_entered = torch.zeros_like(self._route_success)
        self._discrete_crossed = torch.zeros_like(self._route_success)
        self._discrete_at_exit = torch.zeros_like(self._route_success)
        self._obstacle_bounds = torch.zeros((self.num_envs, 4), device=self.device)
        self._obstacle_height = torch.zeros(self.num_envs, device=self.device)
        self._gap_platforms = torch.zeros((self.num_envs, 2, 4), device=self.device)
        self._gap_stair_edges = torch.zeros((self.num_envs, 3), device=self.device)
        self._gap_ramp = torch.zeros((self.num_envs, 4), device=self.device)
        self._support_surface_z = torch.zeros(self.num_envs, device=self.device)
        self._wall_climb_mask = torch.zeros_like(self._route_success)
        self._route_speed_range = torch.tensor(commands.waypoint_speed, device=self.device).repeat(self.num_envs, 1)
        self._forward_intent = torch.zeros_like(self._route_success)
        self._intent_entry_error = torch.zeros_like(self._route_success)
        self._command_rng = torch.Generator(device=self.device).manual_seed((cfg.seed or 0) + 17)
        vertices, faces = tire_segment_geometry()
        triangles = torch.as_tensor(vertices[faces], dtype=torch.float32, device=self.device)
        normals = torch.linalg.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        normals = normals / normals.norm(dim=1, keepdim=True)
        planes = torch.cat((normals, (normals * triangles[:, 0]).sum(1, keepdim=True)), dim=1)
        self._tire_upper_planes = planes[normals[:, 2] > 1e-6]
        self._tire_lower_planes = planes[normals[:, 2] < -1e-6]
        self._tire_side_planes = planes[normals[:, 2].abs() <= 1e-6]
        self._route_geometry = {}
        for name, terrain in cfg.terrain.terrain_generator.sub_terrains.items():
            if name != "parkour_flat":
                self._route_half_width[self._terrain_type_masks[name]] = (
                    terrain.route_width / 2 - settings.corridor_margin_m)
            if hasattr(terrain, "velocity_range"):
                self._route_speed_range[self._terrain_type_masks[name]] = torch.tensor(
                    terrain.velocity_range, device=self.device)
            if name == "robocon_gap_combo":
                self._route_geometry[name] = [gap_combo_layout(i / (settings.num_rows - 1), terrain)
                                              for i in range(settings.num_rows)]
            elif name in ("robocon_stepping_stones", "robocon_tires"):
                layout = stepping_stones_layout if name == "robocon_stepping_stones" else tires_layout
                self._route_geometry[name] = [layout(i / (settings.num_rows - 1), terrain)
                                              for i in range(settings.num_rows)]
            elif name in ("robocon_wall", "robocon_bridge"):
                length = terrain.wall_thickness if name == "robocon_wall" else terrain.bridge_length
                _, start, end, _, cy = _route(terrain, length)
                widths = ([terrain.route_width] * settings.num_rows if name == "robocon_wall"
                          else terrain.bridge_widths)
                self._route_geometry[name] = torch.tensor(
                    [[start, end, cy - width / 2, cy + width / 2] for width in widths], device=self.device)

    def _setup_rewards(self):
        super()._setup_rewards()
        names = self._env_terrain_names[:, -1]
        self._gap_combo_mask = torch.as_tensor(names == "robocon_gap_combo", device=self.device)
        self._wall_mask = torch.as_tensor(names == "robocon_wall", device=self.device)
        self._bridge_mask = torch.as_tensor(names == "robocon_bridge", device=self.device)
        self._stepping_stones_mask = torch.as_tensor(names == "robocon_stepping_stones", device=self.device)
        self._tires_mask = torch.as_tensor(names == "robocon_tires", device=self.device)
        self._gap_terrain_mask |= self._gap_combo_mask
        self._discrete_route_mask = self._stepping_stones_mask | self._tires_mask

    def _set_route_geometry(self, env_ids):
        """Place the selected row's obstacle bounds in world XY coordinates."""
        settings = self.cfg.terrain_settings
        size = torch.tensor(self.cfg.terrain.terrain_generator.size, device=self.device)
        offset = self._terrain.env_origins[:, :2] - size / 2
        for name, geometry in self._route_geometry.items():
            ids = env_ids[self._terrain_type_masks[name][env_ids]]
            if not len(ids):
                continue
            levels = self._terrain.terrain_levels[ids]
            shift = offset[ids][:, [0, 0, 1, 1]]
            terrain = self.cfg.terrain.terrain_generator.sub_terrains[name]
            if name == "robocon_gap_combo":
                platforms = torch.tensor([[g["platform_a_bounds"], g["platform_b_bounds"]]
                                          for g in geometry], device=self.device)
                self._gap_platforms[ids] = platforms[levels] + shift[:, None]
                stairs = torch.as_tensor([g["stairs_x_edges"].tolist() for g in geometry], device=self.device)
                self._gap_stair_edges[ids] = stairs[levels] + offset[ids, 0:1]
                ramp = torch.tensor([g["ramp_bounds"] for g in geometry], device=self.device)
                self._gap_ramp[ids] = ramp[levels] + shift
                self._obstacle_height[ids] = terrain.platform_height
            elif name in ("robocon_stepping_stones", "robocon_tires"):
                bounds_key = "obstacle_bounds" if name == "robocon_stepping_stones" else "bounds"
                bounds = torch.as_tensor([g[bounds_key].tolist() for g in geometry], device=self.device)
                self._obstacle_bounds[ids] = bounds[levels] + shift
                heights = torch.tensor([g["height"] for g in geometry], device=self.device)
                self._obstacle_height[ids] = heights[levels]
                if name == "robocon_stepping_stones":
                    stones = torch.as_tensor([g["stone_bounds"].tolist() for g in geometry], device=self.device)
                    platforms = torch.as_tensor([g["platform_bounds"].tolist() for g in geometry], device=self.device)
                    self._stone_bounds[ids] = stones[levels] + shift[:, None]
                    self._stone_platforms[ids] = platforms[levels] + shift[:, None]
                else:
                    centers = torch.as_tensor([g["centers"].tolist() for g in geometry], device=self.device)
                    self._tire_centers[ids] = centers[levels] + offset[ids, None]
                    self._tire_radii[ids] = torch.tensor(
                        [geometry[0]["inner_radius"], geometry[0]["outer_radius"]], device=self.device)
            else:
                self._obstacle_bounds[ids] = geometry[levels] + shift
                if name == "robocon_bridge":
                    self._obstacle_height[ids] = terrain.bridge_height
                    self._route_half_width[ids] = (geometry[levels, 3] - geometry[levels, 2]) / 2 + 0.10
                else:
                    heights = torch.tensor(terrain.wall_heights, device=self.device)
                    self._obstacle_height[ids] = heights[levels]

        new_routes = env_ids[(self._gap_combo_mask | self._wall_mask | self._bridge_mask
                             | self._stepping_stones_mask | self._tires_mask)[env_ids]]
        self._route_reversed[new_routes] = torch.rand(len(new_routes), device=self.device) < 0.5
        reversed_ids = new_routes[self._route_reversed[new_routes]]
        self._env_goals[reversed_ids] = self._env_goals[reversed_ids].flip(1)
        gap_ids = env_ids[self._gap_combo_mask[env_ids]]
        # A new stage gets its own gap warmup; shared reward/CTS schedules keep
        # the original global counter for compatibility with historical runs.
        stage_step = max(int(self.common_step_counter) - getattr(self, "stage_start_step", 0), 0)
        iteration = stage_step // self.cfg.rewards.curriculum_steps_per_iteration
        full_probability = (settings.gap_full_route_probability_after_warmup
                            if iteration >= settings.gap_full_route_start_iteration
                            else settings.gap_full_route_probability)
        self._gap_full_route[gap_ids] = (True if self.cfg.is_play_env else
                                        torch.rand(len(gap_ids), device=self.device) < full_probability)
        single_ids = gap_ids[~self._gap_full_route[gap_ids]]
        # A single crossing starts on a real platform; intermediate goals never stop motion.
        ends = self._env_goals[single_ids, 3:5].clone()
        fraction = torch.linspace(0, 1, self._env_goals.shape[1], device=self.device)
        self._env_goals[single_ids] = ends[:, :1] + fraction[None, :, None] * (ends[:, 1:2] - ends[:, :1])

    def _route_distance_and_progress(self):
        """Distance to the route and arc-length progress work in either direction."""
        start, delta = self._env_goals[:, :-1, :2], self._env_goals[:, 1:, :2] - self._env_goals[:, :-1, :2]
        length = torch.linalg.vector_norm(delta, dim=-1)
        relative = self._robot.data.root_pos_w[:, None, :2] - start
        fraction = (relative * delta).sum(-1) / length.square().clamp_min(1e-8)
        closest = start + fraction.clamp(0, 1)[..., None] * delta
        distance = torch.linalg.vector_norm(self._robot.data.root_pos_w[:, None, :2] - closest, dim=-1)
        segment = distance.argmin(dim=1, keepdim=True)
        progress = length.cumsum(1) - length + fraction.clamp(0, 1) * length
        return distance.gather(1, segment)[:, 0], progress.gather(1, segment)[:, 0]

    @staticmethod
    def _inside_bounds(xy, bounds):
        return ((xy[..., 0] >= bounds[..., 0]) & (xy[..., 0] <= bounds[..., 1])
                & (xy[..., 1] >= bounds[..., 2]) & (xy[..., 1] <= bounds[..., 3]))

    def _gap_surface_height(self, xy, *, bridge_gap=False):
        """Analytic top surface shared by contact rules and the height reference."""
        a, b = self._gap_platforms[:, 0, None], self._gap_platforms[:, 1, None]
        ramp = self._gap_ramp[:, None]
        edges = self._gap_stair_edges[:, None]
        height = self._obstacle_height[:, None]
        on_platform = self._inside_bounds(xy, a) | self._inside_bounds(xy, b)
        on_stairs = ((xy[..., 0] >= edges[..., 0]) & (xy[..., 0] < edges[..., 2])
                     & (xy[..., 1] >= a[..., 2]) & (xy[..., 1] <= a[..., 3]))
        step = (xy[..., 0] >= edges[..., 1]).float() + 1
        surface = torch.where(on_stairs, step * height / 3, 0.0)
        surface = torch.where(on_platform, height, surface)
        ramp_height = height * (ramp[..., 3] - xy[..., 1]) / (ramp[..., 3] - ramp[..., 2]).clamp_min(1e-6)
        surface = torch.where(self._inside_bounds(xy, ramp), ramp_height, surface)
        if bridge_gap:
            in_gap = ((xy[..., 0] > a[..., 1]) & (xy[..., 0] < b[..., 0])
                      & (xy[..., 1] >= a[..., 2]) & (xy[..., 1] <= a[..., 3]))
            surface = torch.where(in_gap, height, surface)
        return surface

    def _update_support_surface(self):
        ground = self._robot.data.root_pos_w[:, 2] - base_height(
            self._robot.data.root_pos_w, self._height_scanner_small.data.ray_hits_w,
            self.cfg.rewards.base_height_target)
        xy = self._robot.data.root_pos_w[:, None, :2]
        ground = torch.where(self._gap_combo_mask, self._gap_surface_height(xy, bridge_gap=True)[:, 0], ground)
        bridge_top = torch.where(self._inside_bounds(xy[:, 0], self._obstacle_bounds), self._obstacle_height, 0.0)
        ground = torch.where(self._bridge_mask, bridge_top, ground)
        # Stones use the raised support plane, while tire holes retain their floor.
        ground = torch.where(self._stepping_stones_mask, bridge_top, ground)
        tire_ids = self._tires_mask.nonzero().flatten()
        if len(tire_ids):
            ground[tire_ids] = self._tire_support_height(tire_ids)
        self._support_surface_z = torch.where(self._wall_mask, 0.0, ground)
        wall = self._obstacle_bounds
        self._wall_climb_mask = (self._wall_mask & (xy[:, 0, 0] >= wall[:, 0] - 0.65)
                                 & (xy[:, 0, 0] <= wall[:, 1] + 0.65))

    def _tire_support_height(self, ids):
        """Vertical ray against the same convex segment used in both simulators."""
        xy = self._robot.data.root_pos_w[ids, None, :2] - self._tire_centers[ids]
        angle = (torch.atan2(xy[..., 1], xy[..., 0]) / (2 * torch.pi / 64)).round() * (2 * torch.pi / 64)
        c, sn = angle.cos(), angle.sin()
        local = torch.stack((c * xy[..., 0] + sn * xy[..., 1],
                             -sn * xy[..., 0] + c * xy[..., 1]), dim=-1)
        def height_bounds(planes):
            return ((planes[:, 3] - (local[..., None, :] * planes[:, :2]).sum(-1))
                    / planes[:, 2])
        upper = height_bounds(self._tire_upper_planes).amin(-1)
        lower = height_bounds(self._tire_lower_planes).amax(-1)
        sides = self._tire_side_planes
        inside = ((local[..., None, :] * sides[:, :2]).sum(-1) <= sides[:, 3] + 1e-6).all(-1)
        hit = inside & (upper >= lower - 1e-6) & (upper >= 0) & (lower <= 1)
        top = torch.where(hit, upper.clamp(0, 1), 0.0).amax(1)
        return top * self._obstacle_height[ids]

    def _foot_soles(self):
        """Use the lowest of the URDF's three foot spheres, not the foot-link origin."""
        position = self._robot.data.body_pos_w[:, self._feet_ids_bd]
        quaternion = self._robot.data.body_quat_w[:, self._feet_ids_bd]
        offsets = torch.tensor([[-0.023246685, 0, -0.014424206],
                                [-0.033767179, 0, -0.005580182],
                                [-0.015098850, 0, 0.002241587]], device=self.device)
        radii = torch.tensor([0.0195, 0.0195, 0.01425], device=self.device)
        centers = position[:, :, None] + math_utils.quat_apply(
            quaternion[:, :, None].expand(-1, -1, 3, -1).reshape(-1, 4),
            offsets[None, None].expand(self.num_envs, 4, -1, -1).reshape(-1, 3)).reshape(self.num_envs, 4, 3, 3)
        bottom = centers[..., 2] - radii
        lowest = bottom.argmin(dim=2)
        sole = centers.gather(2, lowest[..., None, None].expand(-1, -1, 1, 3))[:, :, 0]
        return sole[..., :2], bottom.gather(2, lowest[..., None])[..., 0]

    def _update_obstacle_contacts(self):
        xy, sole_z = self._foot_soles()
        forces = self._contact_sensor.data.net_forces_w[:, self._feet_ids_cs]
        force_norm = torch.linalg.vector_norm(forces, dim=-1)
        contact = force_norm > self.cfg.rewards.gait_contact_on_force_n
        # A side impact is not a foot supporting weight on the lower ground.
        on_ground = (forces[..., 2] > self.cfg.rewards.gait_contact_on_force_n) & (sole_z < 0.025)
        a, b = self._gap_platforms[:, 0, None], self._gap_platforms[:, 1, None]
        edges, ramp = self._gap_stair_edges[:, None], self._gap_ramp[:, None]
        surface = self._gap_surface_height(xy)
        supported = contact & (forces[..., 2] > 5.0) & ((sole_z - surface).abs() < 0.025)
        horizontal = ((xy[..., 0] >= edges[..., 0]) & (xy[..., 0] <= b[..., 1]) & (xy[..., 1] <= a[..., 3]))
        ramp_section = (xy[..., 1] > ramp[..., 2]) & (xy[..., 1] < ramp[..., 3])
        illegal_gap = on_ground & (horizontal | ramp_section) & ~(supported & (surface > 0))
        illegal_gap = illegal_gap.sum(1) >= 2
        beyond_gap = torch.where(self._route_reversed[:, None], xy[..., 0] < a[..., 1] - 0.02,
                                 xy[..., 0] > b[..., 0] + 0.02).all(1)
        far_platform = torch.where(self._route_reversed[:, None, None], a, b)
        landed = (supported & self._inside_bounds(xy, far_platform)).sum(1) >= 2
        self._gap_crossed |= self._gap_combo_mask & beyond_gap & landed
        for step in range(3):
            if step < 2:
                on_step = ((xy[..., 0] >= edges[..., step]) & (xy[..., 0] < edges[..., step + 1])
                           & (xy[..., 1] >= a[..., 2]) & (xy[..., 1] <= a[..., 3]))
            else:
                on_step = self._inside_bounds(xy, a)
            self._gap_step_contacts[:, step] |= self._gap_combo_mask & (supported & on_step).any(1)

        bounds = self._obstacle_bounds[:, None]
        between_ends = (xy[..., 0] > bounds[..., 0]) & (xy[..., 0] < bounds[..., 1])
        ground_contact = on_ground & between_ends
        self._stone_touched_ground |= self._stepping_stones_mask & ground_contact.any(1)
        ground_feet = ground_contact.sum(1)
        illegal_bridge = ground_feet >= 2
        on_bridge = (contact & self._inside_bounds(xy, bounds)
                     & ((sole_z - self._obstacle_height[:, None]).abs() < 0.025))
        self._bridge_entered |= self._bridge_mask & on_bridge.any(1)
        beyond = torch.where(self._route_reversed[:, None], xy[..., 0] < bounds[..., 0] - 0.02,
                             xy[..., 0] > bounds[..., 1] + 0.02).all(1)
        self._bridge_crossed |= self._bridge_mask & beyond & self._bridge_entered
        self._wall_crossed |= self._wall_mask & beyond
        self._update_discrete_contacts(xy, sole_z, forces, contact, beyond)
        new_ground_contact = (ground_contact & ~self._stone_ground_contacts).any(1)
        self._stone_single_ground_contact = self._stepping_stones_mask & (ground_feet == 1) & new_ground_contact
        # Keep a contact latched down to the existing off-force threshold.
        self._stone_ground_contacts = ((self._stone_ground_contacts | ground_contact)
                                       & (forces[..., 2] > self.cfg.rewards.gait_contact_off_force_n)
                                       & (sole_z < 0.025) & between_ends)
        stones_failed = (ground_feet >= 2) & self._stepping_stones_mask
        outside_tires = ((xy[..., 1] < bounds[..., 2]) | (xy[..., 1] > bounds[..., 3]))
        tires_failed = ((on_ground & between_ends & outside_tires).sum(1) >= 2) & self._tires_mask
        # Lower ground at the legal entry/exit is excluded by the obstacle bounds.
        return ((illegal_gap & self._gap_combo_mask) | (illegal_bridge & self._bridge_mask)
                | stones_failed | tires_failed)

    def _update_discrete_contacts(self, xy, sole_z, forces, contact, beyond):
        """Count each stone once; ground inside tire holes remains legal."""
        on_stone = self._inside_bounds(xy[:, :, None], self._stone_bounds[:, None])
        top_contact = (contact & (forces[..., 2] > self.cfg.rewards.gait_contact_on_force_n)
                       & ((sole_z - self._obstacle_height[:, None]).abs() < 0.025))
        touched = (on_stone & top_contact[:, :, None]).any(dim=1) & self._stepping_stones_mask[:, None]
        self._new_stone_contacts = (touched & ~self._stone_contacts).sum(dim=1).float()
        self._stone_contacts |= touched
        start_platform = torch.where(self._route_reversed[:, None, None],
                                     self._stone_platforms[:, 1:2], self._stone_platforms[:, 0:1])
        stone_entry = (self._inside_bounds(xy, start_platform) & top_contact).any(dim=1)
        exit_platform = torch.where(self._route_reversed[:, None, None],
                                    self._stone_platforms[:, 0:1], self._stone_platforms[:, 1:2])
        self._stone_exit_contact |= (self._stepping_stones_mask
                                     & (self._inside_bounds(xy, exit_platform) & top_contact).any(dim=1))
        tire_entry = (self._inside_bounds(xy, self._obstacle_bounds[:, None]) & contact).any(dim=1)
        self._discrete_entered |= ((stone_entry & self._stepping_stones_mask) | (tire_entry & self._tires_mask))
        self._discrete_at_exit = self._discrete_route_mask & self._discrete_entered & beyond
        self._discrete_crossed |= self._discrete_at_exit

    def _get_rewards(self):
        tracker = getattr(self, "_foot_timing_rewards", None)
        if tracker is not None:
            self._gait_reward_rates = tracker.update(
                contact_forces_w=self._contact_sensor.data.net_forces_w[:, self._feet_ids_cs, :],
                feet_pos_w=self._robot.data.body_pos_w[:, self._feet_ids_bd, :],
                projected_gravity_b=self._robot.data.projected_gravity_b,
                command_xy=self._cmd_lin_vel,
                velocity_xy=self._robot.data.root_com_lin_vel_b[:, :2],
                flat_mask=self._flat_terrain_mask,
                gap_mask=self._gap_terrain_mask,
                failed=self._reset_buf.bool(),
                dt=self.step_dt,
                cfg=self.cfg.rewards,
            )
        self._stone_ground_events += self._stone_single_ground_contact.long()
        rates = compute_reward_rates(self)
        total = torch.zeros(self.num_envs, device=self.device)
        for name, rate in rates.items():
            value = rate * self._reward_weights[name] * self.step_dt
            total += value
            self._episode_sums[name] += value
        return total

    def _update_reward_weights(self):
        iteration = int(self.common_step_counter) // self.cfg.rewards.curriculum_steps_per_iteration
        self._reward_weights = reward_weights(self.cfg.rewards, iteration)
        # The shared Go2 constructor initializes only its original reward keys.
        sums = getattr(self, "_episode_sums", None)
        if sums is not None:
            for name in self._reward_weights:
                if name not in sums:
                    sums[name] = torch.zeros(self.num_envs, device=self.device)

    def _setup_scene(self):
        super()._setup_scene()
        maximum = self.cfg.terrain.max_init_terrain_level
        play_level = self.cfg.terrain_settings.play_level
        if self.cfg.is_play_env and play_level is not None:
            levels = torch.full_like(self._terrain.terrain_levels, play_level)
        elif maximum:
            levels = torch.randint(0, maximum + 1, (self.num_envs,), device=self.device)
        else:
            return
        if self.cfg.terrain_mode == "flat":
            levels.zero_()
        self._terrain.terrain_levels[:] = levels
        self._terrain.env_origins[:] = self._terrain.terrain_origins[levels, self._env_terrain_cols]
        if self.cfg.is_play_env:
            self._ui_terrain_levels = levels.clone()

    def _reset_speed(self, masks=None):
        if masks is None:
            masks = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        masks = masks.reshape(-1)
        count = int(masks.sum())
        if not count:
            return
        cfg = self.cfg.commands
        ranges = self._route_speed_range[masks]
        self._cmd_speed[masks, 0] = (ranges[:, 0] + torch.rand(count, device=self.device) *
                                    (ranges[:, 1] - ranges[:, 0])) * (
            torch.rand(count, device=self.device) < cfg.waypoint_moving_probability)
        direct = masks & self._direct_command_terrain_mask
        n_direct = int(direct.sum())
        self._cmd_in_place_rotation[masks] = False
        self._cmd_in_place_ang_vel[masks] = 0.0
        iteration = int(self.common_step_counter) // self.cfg.rewards.curriculum_steps_per_iteration
        rotation_probability = cfg.in_place_probability if iteration >= cfg.in_place_start_iteration else 0.0
        if n_direct:
            # Retain the original normal-command distribution, then override
            # mutually exclusive standing, low-speed and rotation categories.
            low = torch.tensor([cfg.lin_vel_x[0], cfg.lin_vel_y[0], cfg.ang_vel_z[0]], device=self.device)
            high = torch.tensor([cfg.lin_vel_x[1], cfg.lin_vel_y[1], cfg.ang_vel_z[1]], device=self.device)
            sampled = math_utils.sample_uniform(low, high, (n_direct, 3), self.device)
            if cfg.randomize_linear_sign:
                signs = torch.where(torch.rand(n_direct, 2, device=self.device) < 0.5, -1.0, 1.0)
                sampled[:, :2] *= signs
            sampled *= (torch.rand(n_direct, 3, device=self.device) < self._cmd_not_zero_out_prob).float()

            category = torch.rand(n_direct, device=self.device)
            standing_start = rotation_probability
            low_speed_start = standing_start + cfg.stand_probability
            normal_start = low_speed_start + cfg.low_speed_probability
            rotating = category < rotation_probability
            standing = (category >= standing_start) & (category < low_speed_start)
            low_speed = (category >= low_speed_start) & (category < normal_start)
            sampled[standing] = 0.0

            n_low_speed = int(low_speed.sum())
            if n_low_speed:
                speed = math_utils.sample_uniform(*cfg.low_speed_range, n_low_speed, self.device)
                angle_range = (-torch.pi, torch.pi) if cfg.randomize_linear_sign else (0.0, 0.5 * torch.pi)
                angle = math_utils.sample_uniform(*angle_range, n_low_speed, self.device)
                sampled[low_speed, :2] = speed[:, None] * torch.stack((angle.cos(), angle.sin()), dim=-1)
                sampled[low_speed, 2] = 0.0

            n_rotating = int(rotating.sum())
            if n_rotating:
                sampled[rotating, :2] = 0.0
                sampled[rotating, 2] = math_utils.sample_uniform(*cfg.in_place_ang_vel_z, n_rotating, self.device)
            self._cmd_in_place_rotation[direct] = rotating
            self._cmd_in_place_ang_vel[direct] = torch.where(rotating, sampled[:, 2], 0.0)
            self._cmd_lin_vel[direct] = sampled[:, :2]
            self._cmd_ang_vel[direct, 0] = sampled[:, 2]
            self._commands_xy_accumulation[direct] += self._cmd_lin_vel[direct]
        self._cmd_resample_intervals[masks] = math_utils.sample_uniform(
            *self.cfg.cmd_resample_interval, (count, 1), self.device)
        self._cmd_resample_accums[masks] = 0.0
        self._cmd_heading_offset[masks] = 0.0

    def _reset_obstacle_commands(self, env_ids):
        """Mix body-forward intent with waypoint practice; only the spawn pose is perturbed."""
        cfg = self.cfg.commands
        self._forward_intent[env_ids] = False
        self._intent_entry_error[env_ids] = False
        self._cmd_heading_offset[env_ids] = 0.0
        ids = env_ids[self._discrete_route_mask[env_ids]]
        if not len(ids):
            return
        self._cmd_lin_vel[ids] = 0.0
        self._cmd_ang_vel[ids] = 0.0
        self._cmd_resample_intervals[ids] = self.cfg.cmd_resample_interval[0]
        row = self._terrain.terrain_levels[ids].clamp(max=4)
        counts = self._intent_clean_counts[ids, row]
        quality = self._intent_clean_outcomes[ids, row].float().mean(1)
        settings = self.cfg.terrain_settings
        ready = (counts >= settings.stone_clean_window) & (quality >= settings.stone_clean_unlock_rate)
        weak = (counts >= settings.stone_clean_window) & (quality < settings.stone_clean_relapse_rate)
        stage = self._intent_entry_stage[ids, row]
        # Each terrain row has its own W window; other rows cannot block entry practice.
        stage = torch.where(ready, 1, torch.where(weak | (counts < settings.stone_clean_window), 0, stage))
        self._intent_entry_stage[ids, row] = stage
        draw = torch.rand((len(ids), 3), device=self.device, generator=self._command_rng)
        forward_probability = cfg.intent_aligned_probability + cfg.intent_entry_probability
        forward = draw[:, 0] < forward_probability
        entry_error = forward & (draw[:, 0] >= cfg.intent_aligned_probability)
        yaw_limit = torch.tensor(cfg.intent_entry_yaw_deg, device=self.device)[stage] * torch.pi / 180
        yaw = (2 * draw[:, 1] - 1) * yaw_limit * entry_error
        lateral = (2 * draw[:, 2] - 1) * cfg.intent_entry_lateral_m * entry_error
        if self.cfg.is_play_env:
            forward[:] = cfg.play_control == "body_forward"
            yaw[:] = (cfg.play_entry_yaw_deg or 0.0) * torch.pi / 180
            lateral[:] = cfg.play_entry_offset_m or 0.0
            entry_error[:] = (cfg.play_entry_yaw_deg or 0.0) != 0 or (cfg.play_entry_offset_m or 0.0) != 0
        self._forward_intent[ids] = forward
        self._intent_entry_error[ids] = entry_error
        tangent = self._env_goals[ids, -1, :2] - self._env_goals[ids, 0, :2]
        tangent = tangent / tangent.norm(dim=1, keepdim=True)
        normal = torch.stack((-tangent[:, 1], tangent[:, 0]), dim=1)
        pose = self._robot.data.root_state_w[ids, :7].clone()
        pose[:, :2] += normal * lateral[:, None]
        route_yaw = torch.atan2(tangent[:, 1], tangent[:, 0]) + yaw
        pose[:, 3:7] = math_utils.quat_from_euler_xyz(torch.zeros_like(route_yaw), torch.zeros_like(route_yaw), route_yaw)
        self._robot.write_root_pose_to_sim(pose, env_ids=ids)

    def _pre_physics_step(self, actions: torch.Tensor):
        self._previous_previous_actions.copy_(self._previous_actions)
        self._previous_actions.copy_(self._actions)
        self._actions = actions.clone()

        previous_linear_command = self._cmd_lin_vel.clone()
        previous_angular_command = self._cmd_ang_vel.clone()
        # reset commands
        self._cmd_resample_accums += self.step_dt
        self._reset_speed(self._cmd_resample_accums >= self._cmd_resample_intervals)
        if self.cfg.is_play_env and torch.any(self._ui_in_place_rotation):
            self._cmd_in_place_rotation[self._ui_in_place_rotation] = True
            self._cmd_in_place_ang_vel[self._ui_in_place_rotation] = self._ui_in_place_ang_vel[
                self._ui_in_place_rotation
            ]

        update_direct_command_max_distance(
            self._max_move_distance,
            self._robot.data.root_pos_w[:, :2],
            self._terrain.env_origins[:, :2],
            self._direct_command_terrain_mask,
        )

        # -- update goals if current goal reached --
        dist_to_goals = torch.norm(self._cmd_goal_w[:, :2] - self._robot.data.root_pos_w[:, :2], dim=1)
        goal_reached = (dist_to_goals < self.cfg.terrain_settings.goal_tolerance_m) & self._waypoint_command_terrain_mask
        gap_full = self._gap_combo_mask & self._gap_full_route
        # Turn on the far platform only after the rear feet have crossed as well.
        crossing_target = gap_full & (self._env_next_goals_idx == 4)
        crossing_target |= (self._gap_combo_mask & ~self._gap_full_route
                            & (self._env_next_goals_idx == self._env_goals.shape[1] - 1))
        goal_reached &= ~crossing_target | self._gap_crossed
        for step in range(3):
            index = torch.where(self._route_reversed, 6 - step, 1 + step)
            on_step_target = gap_full & (self._env_next_goals_idx == index)
            goal_reached &= ~on_step_target | self._gap_step_contacts[:, step]
        self._env_next_goals_idx[goal_reached] += 1
        clipped_next_goals_idx = self._env_next_goals_idx.clip(min=0, max=self._terrain_goals.shape[2] - 1)
        self._cmd_goal_w[goal_reached] = self._env_goals[torch.arange(self.num_envs), clipped_next_goals_idx, :][
            goal_reached
        ]

        # compute goal in body frame
        self._cmd_goal_b = math_utils.quat_apply_inverse(
            math_utils.yaw_quat(self._robot.data.root_quat_w), self._cmd_goal_w - self._robot.data.root_pos_w
        )
        goal_dir = self._cmd_goal_b[:, :2] / (torch.norm(self._cmd_goal_b[:, :2], dim=1, keepdim=True) + 1e-6)

        # Route terrains move toward the next point and turn to face it.
        goal_angle_b = torch.atan2(goal_dir[:, 1], goal_dir[:, 0])  # angle to goal in body frame
        desired_yaw_error = math_utils.wrap_to_pi(goal_angle_b + self._cmd_heading_offset)
        desired_yaw_rate = desired_yaw_error.clip(min=-self.cfg.commands.goal_yaw_rate_limit, max=self.cfg.commands.goal_yaw_rate_limit)

        self._cmd_lin_vel[self._waypoint_command_terrain_mask, :] = (
            goal_dir[self._waypoint_command_terrain_mask] * self._cmd_speed[self._waypoint_command_terrain_mask]
        )
        # Slow the approach to a platform turn while preserving forward crossing motion.
        turning = self._gap_combo_mask & (desired_yaw_error.abs() > 0.6)
        self._cmd_lin_vel[turning] *= 0.4
        self._cmd_ang_vel[self._waypoint_command_terrain_mask, 0] = desired_yaw_rate[
            self._waypoint_command_terrain_mask
        ]

        route_finished = self._env_next_goals_idx >= self._env_goals.shape[1]
        stopped_at_goal = route_finished & self._waypoint_command_terrain_mask & ~self._forward_intent
        self._cmd_lin_vel[stopped_at_goal, :] = 0.0
        self._cmd_ang_vel[stopped_at_goal, :] = 0.0

        # W means forward intent. The policy, not the route controller, makes corrections.
        self._cmd_lin_vel[self._forward_intent, 0] = self._cmd_speed[self._forward_intent, 0]
        self._cmd_lin_vel[self._forward_intent, 1] = 0.0
        self._cmd_ang_vel[self._forward_intent] = 0.0

        self._cmd_lin_vel[self._cmd_in_place_rotation, :] = 0.0
        self._cmd_ang_vel[self._cmd_in_place_rotation, 0] = self._cmd_in_place_ang_vel[self._cmd_in_place_rotation]

        ids = self._discrete_route_mask
        cfg = self.cfg.commands
        linear_delta = (self._cmd_lin_vel - previous_linear_command).clamp(
            -cfg.linear_command_acceleration * self.step_dt, cfg.linear_command_acceleration * self.step_dt)
        angular_delta = (self._cmd_ang_vel - previous_angular_command).clamp(
            -cfg.angular_command_acceleration * self.step_dt, cfg.angular_command_acceleration * self.step_dt)
        self._cmd_lin_vel[ids] = (previous_linear_command + linear_delta)[ids]
        self._cmd_ang_vel[ids] = (previous_angular_command + angular_delta)[ids]

        self._update_debug_draw()

        if self.cfg.is_play_env:
            self._update_tracking_camera()

    def _apply_action(self):
        limiter = self._joint_target_limiter
        # Keep policy actions unchanged for history and action-rate rewards.
        desired = (self._actions * self._joint_action_scale
                   + self._robot.data.default_joint_pos + self._motor_zero_offset)
        if limiter is None:
            # Legacy playback keeps its original absolute target clipping.
            target = desired.clamp(*self.cfg.action_target_clip)
        else:
            # Called each physics step, including all four substeps of a policy action.
            target = limiter.apply(desired)
        self._robot.set_joint_position_target(target)

    def _update_terrain_curriculum(self, env_ids):
        """Count real challenges, promote after 4/5, and reserve L5 for L4 success."""
        settings = self.cfg.terrain_settings
        levels = self._terrain.terrain_levels
        valid = self._waypoint_command_terrain_mask[env_ids] & (
            self._route_success[env_ids] | self.reset_terminated[env_ids]
            | (self._route_has_moved[env_ids] & self.reset_time_outs[env_ids]))
        clean = self._route_success & (~self._stepping_stones_mask | ~self._stone_touched_ground)
        self._stone_l4_success[env_ids] = (
            (levels[env_ids] == 4) & clean[env_ids] & self._forward_intent[env_ids]
            & ~self._stone_review_episode[env_ids])
        stone_ids = env_ids[valid & self._stepping_stones_mask[env_ids]]
        # Only real W attempts determine entry difficulty and obstacle promotion.
        intent_ids = env_ids[valid & self._discrete_route_mask[env_ids]
                             & self._forward_intent[env_ids] & (levels[env_ids] < 5)]
        row = levels[intent_ids]
        index = self._intent_clean_counts[intent_ids, row] % settings.stone_clean_window
        self._intent_clean_outcomes[intent_ids, row, index] = clean[intent_ids]
        self._intent_clean_counts[intent_ids, row] += 1

        # A platform-to-platform drill does not count as a full combination pass.
        single = self._gap_combo_mask[env_ids] & ~self._gap_full_route[env_ids]
        all_ids = env_ids[valid & ~single]
        # Review rows are physical practice only; frontier promotion uses its own attempts.
        ids = all_ids[~self._stone_review_episode[all_ids]
                      & (~self._discrete_route_mask[all_ids] | self._forward_intent[all_ids])]
        success = self._route_success[ids]
        logs = {}
        single_ids = env_ids[valid & single]
        if len(single_ids):
            logs["Terrain/robocon_gap_combo/single_success_rate"] = self._route_success[single_ids].float().mean()
        for name, mask in self._terrain_type_masks.items():
            selected = mask[ids]
            if selected.any():
                logs[f"Terrain/{name}/success_rate"] = success[selected].float().mean()
                logs[f"Terrain/{name}/clean_success_rate"] = clean[ids[selected]].float().mean()
            if name in ("robocon_stepping_stones", "robocon_tires"):
                # Include review and waypoint episodes in logs, but not W promotion windows.
                for label, group in (("W", self._forward_intent[all_ids]),
                                     ("waypoint", ~self._forward_intent[all_ids]),
                                     ("entry_error", self._forward_intent[all_ids] & self._intent_entry_error[all_ids]),
                                     ("aligned", self._forward_intent[all_ids] & ~self._intent_entry_error[all_ids])):
                    chosen = all_ids[mask[all_ids] & group]
                    if len(chosen):
                        prefix = f"Terrain/{name}/{label}"
                        logs[f"{prefix}/samples"] = torch.tensor(float(len(chosen)), device=self.device)
                        logs[f"{prefix}/success_rate"] = self._route_success[chosen].float().mean()
                        logs[f"{prefix}/clean_success_rate"] = clean[chosen].float().mean()
        if len(stone_ids):
            logs["Terrain/robocon_stepping_stones/covered_stones"] = self._stone_contacts[stone_ids].sum(1).float().mean()
            for label, review in (("review", True), ("frontier", False)):
                group = stone_ids[self._stone_review_episode[stone_ids] == review]
                if len(group):
                    prefix = f"Terrain/robocon_stepping_stones/{label}"
                    logs[f"{prefix}/samples"] = torch.tensor(float(len(group)), device=self.device)
                    logs[f"{prefix}/success_rate"] = self._route_success[group].float().mean()
            student_mask = getattr(self, "_cts_student_mask", torch.zeros_like(self._stepping_stones_mask))
            for role, role_mask in (("teacher", ~student_mask), ("student", student_mask)):
                selected_ids = stone_ids[role_mask[stone_ids]]
                if not len(selected_ids):
                    continue
                prefix = f"Terrain/robocon_stepping_stones/{role}"
                logs[f"{prefix}/actual_level"] = levels[selected_ids].float().mean()
                logs[f"{prefix}/frontier_level"] = self._stone_frontier_levels[selected_ids].float().mean()
                logs[f"{prefix}/review_fraction"] = self._stone_review_episode[selected_ids].float().mean()
                logs[f"{prefix}/single_ground_events"] = self._stone_ground_events[selected_ids].float().mean()
                logs[f"{prefix}/entry_stage"] = self._intent_entry_stage[selected_ids, levels[selected_ids].clamp(max=4)].float().mean()
                for level in range(5):
                    group = selected_ids[levels[selected_ids] == level]
                    if len(group):
                        group_clean = self._route_success[group] & ~self._stone_touched_ground[group]
                        logs[f"{prefix}/L{level}/samples"] = torch.tensor(float(len(group)), device=self.device)
                        logs[f"{prefix}/L{level}/success_rate"] = self._route_success[group].float().mean()
                        logs[f"{prefix}/L{level}/zero_ground_success_rate"] = group_clean.float().mean()
                        straight = group[self._forward_intent[group]]
                        if len(straight):
                            logs[f"{prefix}/L{level}/W_samples"] = torch.tensor(float(len(straight)), device=self.device)
                            logs[f"{prefix}/L{level}/W_zero_ground_success_rate"] = (
                                self._route_success[straight] & ~self._stone_touched_ground[straight]).float().mean()

        # L5 is a brief challenge; every L5 episode returns to L4.
        advanced = ids[levels[ids] == 5]
        normal = ids[levels[ids] < 5]
        l4 = normal[levels[normal] == 4]
        self._l4_outcomes[l4, self._l4_count[l4] % settings.advanced_unlock_window] = clean[l4]
        self._l4_count[l4] += 1
        self._level_attempts[normal] += 1
        self._level_successes[normal] += clean[normal].long()
        evaluate = normal[self._level_attempts[normal] >= settings.promotion_window]
        rate = self._level_successes[evaluate].float() / self._level_attempts[evaluate]
        promote = (rate >= settings.promotion_success_rate) & (levels[evaluate] < 4)
        demote = rate <= settings.demotion_success_rate
        levels[evaluate] = (levels[evaluate] + promote.long() - demote.long()).clamp(min=0)
        self._level_attempts[evaluate] = 0
        self._level_successes[evaluate] = 0

        ready = ((self._l4_count[l4] >= settings.advanced_unlock_window)
                 & (self._l4_outcomes[l4].float().mean(dim=1) >= settings.advanced_unlock_success_rate)
                 & (levels[l4] == 4) & clean[l4])
        attempt_l5 = (ready & ~self._stepping_stones_mask[l4]
                      & (torch.rand(len(l4), device=self.device) < settings.advanced_probability))
        levels[l4[attempt_l5]] = 5
        levels[advanced] = 4
        stone_frontier_ids = ids[self._stepping_stones_mask[ids]]
        self._stone_frontier_levels[stone_frontier_ids] = levels[stone_frontier_ids].clamp(max=4)
        frontier = torch.where(self._stepping_stones_mask, self._stone_frontier_levels, levels)
        below_l4 = env_ids[frontier[env_ids] < 4]
        self._l4_count[below_l4] = 0
        self._l4_outcomes[below_l4] = False
        levels[self._direct_command_terrain_mask] = 0
        return logs

    def _reset_idx(self, env_ids):
        if env_ids is None:
            env_ids = self._robot._ALL_INDICES
        logs = {}
        if not self._first_reset and not self.cfg.is_play_env:
            logs = self._update_terrain_curriculum(env_ids)
        if self.cfg.is_play_env:
            self._terrain.terrain_levels[env_ids] = self._ui_terrain_levels[env_ids]
            self._terrain.terrain_levels[self._direct_command_terrain_mask] = 0
            self._stone_review_episode[env_ids] = False
        else:
            self._choose_stone_training_levels(env_ids)
        levels = self._terrain.terrain_levels[env_ids]
        cols = self._env_terrain_cols[env_ids]
        self._terrain.env_origins[env_ids] = self._terrain.terrain_origins[levels, cols]
        self._env_goals[env_ids] = self._terrain_goals[levels, cols]
        self._set_route_geometry(env_ids)
        # Level selection is complete; skip the shared one-pass curriculum.
        self._first_reset = True
        super()._reset_idx(env_ids)
        route_ids = env_ids[self._waypoint_command_terrain_mask[env_ids]]
        direction = self._env_goals[route_ids, 1, :2] - self._env_goals[route_ids, 0, :2]
        yaw = torch.atan2(direction[:, 1], direction[:, 0])
        pose = self._robot.data.root_state_w[route_ids, :7].clone()
        pose[:, 3:7] = math_utils.quat_from_euler_xyz(torch.zeros_like(yaw), torch.zeros_like(yaw), yaw)
        self._robot.write_root_pose_to_sim(pose, env_ids=route_ids)
        self.extras["log"].update(logs)
        self._route_success[env_ids] = False
        self._route_has_moved[env_ids] = False
        self._route_finish_time[env_ids] = 0.0
        self._route_fall_time[env_ids] = 0.0
        self._route_stall_time[env_ids] = 0.0
        self._route_progress[env_ids] = 0.0
        self._gap_crossed[env_ids] = False
        self._wall_crossed[env_ids] = False
        self._bridge_entered[env_ids] = False
        self._bridge_crossed[env_ids] = False
        self._gap_step_contacts[env_ids] = False
        self._stone_contacts[env_ids] = False
        self._stone_exit_contact[env_ids] = False
        self._new_stone_contacts[env_ids] = 0.0
        self._stone_single_ground_contact[env_ids] = False
        self._stone_ground_events[env_ids] = 0
        self._stone_l4_success[env_ids] = False
        self._stone_touched_ground[env_ids] = False
        self._stone_ground_contacts[env_ids] = False
        self._discrete_entered[env_ids] = False
        self._discrete_crossed[env_ids] = False
        self._discrete_at_exit[env_ids] = False
        self._reset_obstacle_commands(env_ids)
        self._update_support_surface()
        limiter = getattr(self, "_joint_target_limiter", None)
        if limiter is not None:
            limiter.reset(self._robot.data.joint_pos, env_ids)
        tracker = getattr(self, "_foot_timing_rewards", None)
        if tracker is not None:
            tracker.reset(env_ids)
            for values in self._gait_reward_rates.values():
                values[env_ids] = 0.0

    def get_curriculum_state(self):
        state = super().get_curriculum_state()
        state["rcdog_terrain_curriculum"] = {
            name: getattr(self, name).detach().cpu()
            for name in ("_level_attempts", "_level_successes", "_l4_count", "_l4_outcomes",
                         "_stone_frontier_levels", "_intent_clean_counts", "_intent_clean_outcomes",
                         "_intent_entry_stage")
        }
        state["rcdog_terrain_revision"] = self.cfg.terrain_settings.curriculum_revision
        state["obstacle_command_rng"] = self._command_rng.get_state()
        return state

    def load_curriculum_state(self, state):
        if state.get("rcdog_terrain_revision") != self.cfg.terrain_settings.curriculum_revision:
            # Preserve optimizer time; changed curricula start with fresh independent windows.
            state = {"common_step_counter": state["common_step_counter"],
                     "terrain_levels": torch.zeros_like(self._terrain.terrain_levels)}
            for name in ("_level_attempts", "_level_successes", "_l4_count", "_l4_outcomes",
                         "_stone_frontier_levels", "_intent_clean_counts", "_intent_clean_outcomes",
                         "_intent_entry_stage"):
                getattr(self, name).zero_()
        # Restore frontier and mastery BEFORE the shared load resets and samples new episodes.
        for name, value in state.get("rcdog_terrain_curriculum", {}).items():
            target = getattr(self, name)
            if target.shape == value.shape:
                target.copy_(value.to(self.device))
        if "obstacle_command_rng" in state:
            self._command_rng.set_state(state["obstacle_command_rng"].cpu())
        self._stone_l4_success.zero_()
        super().load_curriculum_state(state)

    def _choose_stone_training_levels(self, env_ids):
        ids = env_ids[self._stepping_stones_mask[env_ids]]
        settings = self.cfg.terrain_settings
        # The permanent frontier never becomes a review row or an optional L5 challenge.
        frontier = self._stone_frontier_levels[ids]
        draw = torch.rand((len(ids), 3), device=self.device, generator=self._command_rng)
        review = (frontier > 0) & (draw[:, 0] < settings.stone_review_probability)
        max_review = (frontier - 1).clamp(min=0, max=2)
        review_level = (draw[:, 1] * (max_review + 1)).long()
        advanced = ((frontier == 4) & ~review & self._stone_l4_success[ids]
                    & (self._l4_count[ids] >= settings.advanced_unlock_window)
                    & (self._l4_outcomes[ids].float().mean(1) >= settings.advanced_unlock_success_rate)
                    & (self._intent_entry_stage[ids, 4] >= 1)
                    & (draw[:, 2] < settings.advanced_probability))
        self._terrain.terrain_levels[ids] = torch.where(review, review_level, frontier + advanced.long())
        self._stone_review_episode[ids] = review

    def _get_observations(self, pure: bool = False) -> dict:
        cfg = self.cfg.observations
        # feet contact indicators
        feet_contact = torch.norm(self._contact_sensor.data.net_forces_w[:, self._feet_ids_cs, :], dim=-1) > 0.1
        feet_contact = feet_contact.float()

        # body contact forces
        contact_forces = torch.norm(self._contact_sensor.data.net_forces_w[:, :, :], dim=-1)  # (num_envs, 19)

        scan_hits_w = self._height_scanner.data.ray_hits_w
        height_data = scan_hits_w[:, :, 2] - self._robot.data.root_pos_w[:, 2:3]
        height_data = height_data.nan_to_num_(nan=2.0, posinf=2.0, neginf=-2.0)
        height_data = height_data.clip(min=cfg.height_clip[0], max=cfg.height_clip[1]) * cfg.height_scale

        # -- compute per-foot clearance above terrain --
        foot_pos_w = self._robot.data.body_pos_w[:, self._feet_ids_bd, :]  # (num_envs, 4, 3)
        xy_dist = torch.norm(
            foot_pos_w[:, :, None, :2] - scan_hits_w[:, None, :, :2], dim=-1
        )  # (num_envs, 4, num_rays)
        nearest_idx = xy_dist.argmin(dim=-1)  # (num_envs, 4)
        terrain_z = torch.gather(scan_hits_w[:, :, 2].nan_to_num(nan=-100.0), dim=1, index=nearest_idx)  # (num_envs, 4)
        if not pure:
            self._foot_clearance = (foot_pos_w[:, :, 2] - terrain_z).clamp(min=0.0)  # (num_envs, 4)

        # Terminal-observation reads must not consume a depth frame, modify
        # history, or resample sensor noise/occlusion for the regular read.
        if not pure:
            self._update_depth_observations()

        if (
            not pure
            and self.cfg.is_play_env
            and self._window is not None
            and hasattr(self._window, "update_sensor_images")
        ):
            self._window.update_sensor_images(height_data)

        # build proprioception buffer
        flat_terrain = self._flat_terrain_mask.to(device=self.device)
        terrain_flat_one_hot = torch.stack([flat_terrain, ~flat_terrain], dim=-1).float()
        proprio_buf = torch.cat(
            [
                # proprioception
                self._robot.data.root_com_ang_vel_b * cfg.angular_velocity_scale,  # 3
                self._robot.data.projected_gravity_b * cfg.gravity_scale,  # 3
                self._cmd_lin_vel * cfg.linear_command_scale,  # 2
                self._cmd_ang_vel * cfg.angular_command_scale,  # 1
                (self._robot.data.joint_pos - self._robot.data.default_joint_pos) * cfg.joint_position_scale,  # 12
                self._robot.data.joint_vel * cfg.joint_velocity_scale,  # 12
                self._actions * cfg.previous_action_scale,  # 12
            ],
            dim=-1,
        )
        noise_buf = torch.cat(
            [
                torch.ones(3) * cfg.angular_velocity_noise,  # angular velocity
                torch.ones(3) * cfg.gravity_noise,  # projected gravity
                torch.zeros(3),  # commands
                torch.ones(12) * cfg.joint_position_noise,  # joint positions
                torch.ones(12) * cfg.joint_velocity_noise,  # joint velocities
                torch.zeros(self._num_actions),  # actions
            ],
            dim=0,
        )
        noisy_prorpio_buf = proprio_buf
        if not pure and cfg.enable_noise:
            noisy_prorpio_buf = proprio_buf + (torch.rand_like(proprio_buf) * 2.0 - 1.0) * noise_buf.to(self.device)

        obs_buffer = torch.cat([noisy_prorpio_buf[:, None, :], self._obs_buffer[:, :-1, :]], dim=1)
        if not pure:
            # update observation history buffer before constructing final obs buffer
            self._obs_buffer = torch.cat([noisy_prorpio_buf[:, None, :], self._obs_buffer[:, :-1, :]], dim=1)

        obs_buf = torch.cat(
            [
                # proprioception history
                obs_buffer.reshape(self.num_envs, -1),
                # height scan
                height_data,
                # privileged information
                self._robot.data.root_com_lin_vel_b,  # 3
                self._foot_clearance,  # 4
                feet_contact,  # 4
                terrain_flat_one_hot,  # 2
                contact_forces * cfg.contact_force_scale,  # 19
                self._robot.data.applied_torque * cfg.joint_torque_scale,  # 12
                self._robot.actuators[self.cfg.privileged_actuator_name].stiffness[:, 0:1] * cfg.stiffness_scale,  # 1
                self._robot.actuators[self.cfg.privileged_actuator_name].damping[:, 0:1] * cfg.damping_scale,  # 1
                self._physics_parameters,  # 3
                self._delta_masses * cfg.mass_delta_scale,  # 1
                # noise-free current proprioception used by the policy and critic
                proprio_buf,  # 45
            ],
            dim=-1,
        )

        # Depth images returned separately to avoid bloating the PPO observation buffer
        depth_buf = self._depth_buffer[:, : self.cfg.num_depth_stack, :, :]

        if obs_buf.shape[1] != self.cfg.observation_space:
            raise RuntimeError(f"Expected obs: {self.cfg.observation_space}, got {obs_buf.shape[1]}")

        return {"policy": obs_buf, "depth": depth_buf}

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        roll, pitch, _ = math_utils.euler_xyz_from_quat(self._robot.data.root_quat_w)
        roll, pitch = math_utils.wrap_to_pi(roll).abs(), math_utils.wrap_to_pi(pitch).abs()
        died = ((roll > self.cfg.terminations.max_roll_rad)
                | (pitch > self.cfg.terminations.max_pitch_rad)
                | (self._robot.data.root_pos_w[:, 2] < self.cfg.terminations.minimum_world_height_m))
        forces = self._contact_sensor.data.net_forces_w_history[:, :, self._base_id_cs]
        body_contact = torch.linalg.vector_norm(forces, dim=-1).amax(dim=(1, 2))
        if self.cfg.terminations.base_contact_force_n is not None:
            died |= body_contact > self.cfg.terminations.base_contact_force_n

        settings = self.cfg.terrain_settings
        route = self._waypoint_command_terrain_mask
        position = self._robot.data.root_pos_w
        self._update_support_surface()
        base_height = position[:, 2] - self._support_surface_z
        tilt_limit = settings.fall_tilt_deg * torch.pi / 180
        # A wall climb may pitch up and touch the wall without becoming a fall.
        pitch_limit = torch.where(self._wall_climb_mask, 1.48, tilt_limit)
        minimum_height = torch.where(self._wall_climb_mask, 0.12, settings.min_base_height_m)
        fallen = ((roll > tilt_limit) | (pitch > pitch_limit)
                  | (base_height < minimum_height)
                  | ((body_contact > settings.body_contact_force_n) & ~self._wall_climb_mask)) & route
        self._route_fall_time = torch.where(fallen, self._route_fall_time + self.step_dt, 0.0)
        distance, progress = self._route_distance_and_progress()
        outside = (distance > self._route_half_width) & route
        obstacle_failed = self._update_obstacle_contacts()
        last = self._env_goals[:, -1]

        moving = (self._cmd_speed[:, 0] > 0) & route
        self._route_has_moved |= moving
        progressed = progress >= self._route_progress + settings.stall_progress_m
        self._route_progress = torch.where(progressed, progress, self._route_progress)
        self._route_stall_time = torch.where(
            moving & ~progressed, self._route_stall_time + self.step_dt, 0.0)
        failed = outside | obstacle_failed | (self._route_fall_time >= settings.fall_hold_s)
        failed |= (self._route_stall_time >= settings.stall_timeout_s) & route
        died |= failed

        waypoint_exit = ((self._env_next_goals_idx >= self._env_goals.shape[1])
                         & (torch.linalg.vector_norm(position[:, :2] - last[:, :2], dim=1)
                            < settings.goal_tolerance_m))
        # W continues moving: finish at the physical exit, then hold upright for 0.5 s.
        # The current four-foot crossing must persist; a past crossing alone is insufficient.
        at_exit = route & torch.where(self._forward_intent, self._discrete_at_exit, waypoint_exit)
        gap_complete = self._gap_crossed & (~self._gap_full_route | self._gap_step_contacts.all(dim=1))
        at_exit &= ~self._gap_combo_mask | gap_complete
        at_exit &= ~self._wall_mask | self._wall_crossed
        at_exit &= ~self._bridge_mask | (self._bridge_entered & self._bridge_crossed)
        at_exit &= ~self._stepping_stones_mask | (self._stone_contacts.all(dim=1)
                                                  & self._stone_exit_contact & self._discrete_crossed)
        at_exit &= ~self._tires_mask | self._discrete_crossed
        upright_limit = settings.finish_max_tilt_deg * torch.pi / 180
        stable = (at_exit & (roll < upright_limit) & (pitch < upright_limit)
                  & ~fallen & ~died)
        self._route_finish_time = torch.where(stable, self._route_finish_time + self.step_dt, 0.0)
        self._route_success = (self._route_finish_time >= settings.finish_hold_s) & ~died
        time_out |= self._route_success
        self._reset_buf[:] = died
        self._terminal_obs[:] = self._get_observations(pure=True)["policy"]
        return died, time_out
