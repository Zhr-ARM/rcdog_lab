"""CDUT 四足越障环境。每个策略动作保持四个物理步，逐步检查落脚。"""

import torch
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.sensors import ContactSensor, RayCaster
from isaacsim.core.simulation_manager import SimulationManager

from .. import mdp
from ..assets import ACTION_SCALE_BY_JOINT, BASE_LINK, FOOT_LINK_NAMES, POLICY_JOINT_NAMES
from ..mdp.rewards import FlatFeet
from ..mdp.terminations import MAX_FOOT_CONTACTS
from ..terrains import make_terrain_cfg
from .env_cfg import CdutDogEnvCfg
from .observations import HEIGHT_SIZE, Observations

# 接触力按名称排序，保持 19 个刚体的特权观测顺序不随导入器变化。
BODY_NAMES = (BASE_LINK, *POLICY_JOINT_NAMES, "mid360_head_struct", "lidar_link", *FOOT_LINK_NAMES)
LIDAR_IDS = slice(BODY_NAMES.index("mid360_head_struct"), BODY_NAMES.index("lidar_link") + 1)


class CdutDogEnv(DirectRLEnv):
    cfg: CdutDogEnvCfg

    def __init__(self, cfg, render_mode=None, **kwargs):
        if cfg.flat_only:
            # 地面摩擦为 0.5，按平均混合估算，纯平地可覆盖约 0.5～1.1 的静摩擦。
            cfg.events.material.params.update(
                static_friction_range=(0.5, 1.7), dynamic_friction_range=(0.4, 1.6), num_buckets=128
            )
        super().__init__(cfg, render_mode, **kwargs)
        self.joints, _ = self.robot.find_joints(list(POLICY_JOINT_NAMES), preserve_order=True)
        self.feet, _ = self.robot.find_bodies(list(FOOT_LINK_NAMES), preserve_order=True)
        self.lidar.setup_front_legs(self.robot)
        self.body_ids, _ = self.contact.find_bodies(list(BODY_NAMES), preserve_order=True)
        self.leg_body_ids, _ = self.contact.find_bodies(".*_(thigh|calf)_joint")
        self.foot_views = [self._foot_view(name) for name in FOOT_LINK_NAMES]
        self.forces = self.actions.new_zeros((self.num_envs, len(BODY_NAMES)))
        self.last_actions = torch.zeros_like(self.actions)
        self.prev_prev_actions = torch.zeros_like(self.actions)
        self.reward_weights = cfg.rewards.to_dict()
        self.episode_return = self.actions.new_zeros(self.num_envs)
        self.recent_returns = self.actions.new_empty(0)
        self.scale = self.actions.new_tensor([ACTION_SCALE_BY_JOINT[name] for name in POLICY_JOINT_NAMES])

        self.curriculum = mdp.Curriculum(
            self.num_envs,
            self.device,
            flat_only=cfg.flat_only,
            student_ratio=cfg.student_env_ratio,
            command_stages=cfg.command_stages,
        )
        self.commands = mdp.Commands(self.tracker, flat_only=cfg.flat_only)
        self.manual_command = torch.zeros_like(self.commands.value) if cfg.manual_control else None
        self.observations = Observations(self)
        self.flat_feet = FlatFeet(self)
        self._terminal_obs = self.actions.new_zeros((self.num_envs, cfg.observation_space))
        self._cached = self._result = None

    # CTS 在推理模式下采样，手动重置也要用同一模式才能安全清空雷达和接触缓存。
    @torch.inference_mode()
    def reset(self, *, seed=None, options=None):
        return super().reset(seed=seed, options=options)

    @torch.inference_mode()
    def step(self, action):
        return super().step(action)

    def _setup_scene(self):
        self.robot = self.scene.articulations["robot"] = Articulation(self.cfg.robot)
        terrain = self.cfg.terrain
        terrain.num_envs = self.num_envs
        terrain.env_spacing = self.cfg.scene.env_spacing
        terrain.terrain_generator, grid = make_terrain_cfg(seed=self.cfg.seed, flat_only=self.cfg.flat_only)
        self.terrain = terrain.class_type(terrain)
        table = mdp.TerrainTable(grid, self.terrain.terrain_origins, self.device)
        self.tracker = mdp.CourseTracker(
            table, self.num_envs, self.step_dt, self.cfg.decimation,
            training=not self.cfg.is_play_env and not self.cfg.manual_control,
        )

        self.contact = self.scene.sensors["contact"] = ContactSensor(self.cfg.contact_sensor)
        self.height_scanner_small = self.scene.sensors["height_scanner_small"] = RayCaster(
            self.cfg.height_scanner_small
        )
        lidar = self.cfg.mid360
        self.lidar = self.scene.sensors["mid360"] = lidar.class_type(lidar)
        self.scene.clone_environments(copy_from_source=False)
        self.scene.filter_collisions(global_prim_paths=[terrain.prim_path])

    def _foot_view(self, name):
        """每只脚单独过滤地形，保留每个触点，避免均值掩盖踩出桥面的情况。"""
        pattern = self.cfg.robot.prim_path.replace(".*", "*") + "/" + name
        view = SimulationManager.get_physics_sim_view().create_rigid_contact_view(
            pattern,
            filter_patterns=[self.cfg.terrain.prim_path + "/terrain/mesh"],
            # 整池用满视为可能截断。多留一格，单环境恰好 16 点时仍能正常判定。
            max_contact_data_count=MAX_FOOT_CONTACTS * self.num_envs + 1,
        )
        expected = [pattern.replace("*", str(i)) for i in range(self.num_envs)]
        if view.filter_count != 1 or list(view.sensor_paths) != expected:
            raise RuntimeError(
                f"{name} 地形过滤器或环境顺序错误：{view.filter_paths}, {view.sensor_paths[:3]}"
            )
        return view

    def _pre_physics_step(self, actions):
        # 平滑度奖励需要当前和前两步的原始动作。
        self.prev_prev_actions.copy_(self.last_actions)
        self.last_actions.copy_(self.actions)
        self.actions.copy_(actions)
        data = self.robot.data
        target = data.default_joint_pos[:, self.joints] + self.actions * self.scale
        low, high = data.joint_pos_limits[:, self.joints].unbind(-1)
        self.target = target.clamp(low, high)
        self._substep = 0
        self._cached = None

    def _apply_action(self):
        # Isaac Lab 先调用本函数再推进物理。第 2–4 次调用时读取上一步的接触。
        if self._substep:
            self._read_contacts()
        self.robot.set_joint_position_target(self.target, joint_ids=self.joints)
        self._substep += 1

    def _read_contacts(self):
        data = self.robot.data
        force = self.contact.data.net_forces_w[:, self.body_ids]
        self.forces = force.norm(dim=-1)
        contacts = mdp.read_contacts(self.foot_views, self.physics_dt)
        self.tracker.observe(
            data.root_pos_w,
            data.body_link_pos_w[:, self.feet],
            contacts,
            data.projected_gravity_b,
            force[:, 0, 2] > 5.0,
            self.forces[:, LIDAR_IDS].amax(dim=1),  # 包括正面和侧面撞击
        )

    def _get_dones(self):
        self._read_contacts()  # 最后一个物理步也必须检查
        timeout = self.episode_length_buf >= self.max_episode_length
        self._result = self.tracker.finish(timeout, self.commands.value, self.robot.data.root_ang_vel_b)
        # 必须在重置和采样下一条指令之前，配对本步的实际速度与下发指令。
        if self.cfg.flat_only and not self.cfg.is_play_env:
            self.curriculum.record_speed(
                self.commands.value, self.commands.age, self.robot.data.root_com_lin_vel_b, self._result
            )
        return self._result.terminated, self._result.truncated

    def _get_rewards(self):
        reward = mdp.compute_rewards(self)
        self.episode_return += reward
        return reward

    def mean_reward(self):
        """师生合并，按最近 100 个完整回合取平均，训练初期按实际数量计算。"""
        if self.recent_returns.numel():
            return self.recent_returns.mean().item()
        return None

    def _reset_idx(self, env_ids):
        mdp.update_reward_weights(self)
        if self._result is not None:
            self._terminal_obs[env_ids] = self.observations.policy(self, env_ids, advance=False)
            if not self.cfg.is_play_env:
                self.curriculum.record(env_ids, self._result)
                ended = self.episode_return[env_ids]
                # 同一步大批回合结束时均匀取样，避免只保留编号靠后的环境。
                if len(ended) > 100:
                    ids = torch.linspace(0, len(ended) - 1, 100, device=self.device, dtype=torch.long)
                    ended = ended[ids]
                self.recent_returns = torch.cat((self.recent_returns, ended))[-100:]
        self.episode_return[env_ids] = 0

        # 先清除对应行的传感器和电机历史，再选择新地块。
        super()._reset_idx(env_ids)
        rows, cols, source = self.curriculum.sample(env_ids)
        spawn = self.tracker.reset(env_ids, rows, cols, drill=self.cfg.drill)
        self.terrain.terrain_levels[env_ids] = rows
        self.terrain.terrain_types[env_ids] = cols
        self.terrain.env_origins[env_ids] = self.tracker.tile.origin[env_ids]
        if self.manual_command is not None:
            source.fill_(mdp.DIRECT)
        self.commands.reset(env_ids, source)
        self.flat_feet.reset(env_ids)

        data = self.robot.data
        root = data.default_root_state[env_ids].clone()
        root[:, :3] += spawn  # 默认站姿已含 0.37 m 机身高度
        q = data.default_joint_pos[env_ids]
        self.robot.write_root_state_to_sim(root, env_ids=env_ids)
        self.robot.write_joint_state_to_sim(q, data.default_joint_vel[env_ids], env_ids=env_ids)
        self.robot.set_joint_position_target(q, env_ids=env_ids)
        data.applied_torque[env_ids] = 0
        self.actions[env_ids] = self.last_actions[env_ids] = self.prev_prev_actions[env_ids] = 0
        self.forces[env_ids] = self.observations.history[env_ids] = 0
        self._cached = None

    def _get_observations(self):
        # 包装器可能重复读同一拍。只在结算和重置结束后生成一次下一拍指令与观测。
        if self._cached is None:
            data = self.robot.data
            self.commands.step(
                data.root_pos_w, data.heading_w, self.manual_command, speed_level=self.curriculum.speed_level
            )
            self.lidar.mask_front_legs(data)
            depth = self.lidar.depth.update(self.common_step_counter)
            self._cached = {"policy": self.observations.policy(self), "depth": depth}
            self._result = None
        return self._cached

    def get_sensor_size(self):
        pattern = self.cfg.mid360.pattern_cfg
        return pattern.vertical_num_rays, pattern.horizontal_num_rays, self.cfg.num_depth_stack

    def get_height_map_size(self):
        return HEIGHT_SIZE

    def get_terminal_observations(self):
        return self._terminal_obs

    def get_curriculum_state(self):
        return {"common_step_counter": self.common_step_counter, "curriculum": self.curriculum.state_dict()}

    def load_curriculum_state(self, state):
        self.common_step_counter = int(state["common_step_counter"])
        self._sim_step_counter = self.common_step_counter * self.cfg.decimation
        if "curriculum" in state:
            self.curriculum.load_state_dict(state["curriculum"])
        self.reset()  # 用恢复后的项目和等级重建出生点、指令和观测
