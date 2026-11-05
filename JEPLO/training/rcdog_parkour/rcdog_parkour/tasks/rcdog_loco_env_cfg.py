# This file is part of JEPLO: Joint-Embedding Predictive Learning for LiDAR-Based Legged Locomotion
#
# Copyright (c) 2026 Qihao Yuan
#
# Developer: Qihao Yuan <qihao.yuan@rug.nl>
#
# For commercial use, please contact me at <qihao.yuan@rug.nl> or Kailai Li at <kailai.li@liu.se>.
#
# This file is subject to the terms and conditions outlined in the 'LICENSE' file,
# which is included as part of this source code package.

# Copyright (c) 2022-2024, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import isaaclab.sim as sim_utils
import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.sim import PhysxCfg, SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass

from rcdog_parkour.assets.rcdog import RCDOG_CFG
from rcdog_parkour.sensor.odin1_raycaster import Odin1DepthGenerator, Odin1RayCasterCfg
from rcdog_parkour.sensor.sim2real import configure_sensor_variant
from .rcdog_rewards_cfg import RCDogRewardCfg
from .rcdog_terrain_cfg import RCDogTerrainCfg, apply_terrain_mode
from go2_parkour.tasks.go2_loco_events import (
    randomize_motor_zero_offset as randomize_motor_zero_offset_event,
    reset_root_state_uniform as reset_root_state_uniform_event,
)
from go2_parkour.terrain.parkour_terrain_importer import ParkourTerrainImporter



@configclass
class RCDogEventCfg:
    """Configuration for events."""
    # 机身载荷随机化：base_link 质量叠加 [-2, +5] kg，非对称区间，覆盖加装/拆除载荷。
    randomize_rigid_body_mass_base = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "mass_distribution_params": (-2.0, 5.0),
            "operation": "add",
            "recompute_inertia": True,
        },
    )
    # 腿部质量随机化：正则排除名字含 base 的刚体，其余按 [0.9, 1.1] 缩放。
    randomize_rigid_body_mass_others = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="^(?!.*base).*"),
            "mass_distribution_params": (0.9, 1.1),
            "operation": "scale",
            "recompute_inertia": True,
        },
    )
    # 质心随机化：base_link 三轴各 ±3 cm，直接影响重力矩臂。
    randomize_com_positions = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "com_range": {"x": (-0.03, 0.03), "y": (-0.03, 0.03), "z": (-0.03, 0.03)},
        },
    )
    # 关节角随机化：默认站姿乘以 [0.5, 1.5]，初始角速度置零。
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "position_range": (0.5, 1.5),
            "velocity_range": (0.0, 0.0),
        },
    )
    # 电机零位偏置：每个 episode 重采样 ±0.035 rad，模拟编码器零位标定误差。
    randomize_motor_zero_offset = EventTerm(
        func=randomize_motor_zero_offset_event,
        mode="reset",
        params={"offset_range": (-0.035, 0.035)},
    )
    # RCDog PD 每回合独立采样：标称 Kp=30、Kd=1，各 ±10%；不用 Go2 增益课程。
    randomize_pd_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "stiffness_distribution_params": (27.0, 33.0),
            "damping_distribution_params": (0.9, 1.1),
            "operation": "abs",
            "distribution": "uniform",
        },
    )
    # 在根节点上注入速度扰动，训练抗扰能力和恢复能力。
    randomize_push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(4.0, 4.0),
        params={
            "velocity_range": {
                "x": (-0.4, 0.4),
                "y": (-0.4, 0.4),
                "roll": (-0.6, 0.6),
                "pitch": (-0.6, 0.6),
                "yaw": (-0.6, 0.6),
            }
        },
    )
    # 接触材质随机化：摩擦 [0, 2]、恢复 [0, 0.5]，模拟地面材质差异与足端磨损；
    # num_buckets 预生成材质桶，使 replicate_physics 下各环境仍能独立采样。
    randomize_rigid_body_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.0, 2.0),
            "dynamic_friction_range": (0.0, 2.0),
            "restitution_range": (0.0, 0.5),
            "num_buckets": 64,
            "make_consistent": True,
        },
    )
    # 出生点重置：waypoint 地形固定站在第一个航点并朝向它，位置/朝向扰动只对
    # direct 地形生效（z 恒为 0，高度由锚点地面 + 默认站高决定）；初速度扰动模拟
    # 部署时的残余速度，对所有地形生效。
    reset_base = EventTerm(
        func=reset_root_state_uniform_event,
        mode="reset",
        params={
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (0.0, 0.0), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "z": (-0.5, 0.5),
                "roll": (-0.5, 0.5),
                "pitch": (-0.5, 0.5),
                "yaw": (-0.5, 0.5),
            },
        },
    )


@configclass
class RCDogCommandsCfg:
    """Stage-one flat-ground command ranges, explicitly editable.

    X/Y ranges are magnitudes when randomize_linear_sign=True. Set their lower
    bounds to zero for a gentler startup; changing them is no longer a code edit.
    """
    lin_vel_x: tuple[float, float] = (0.4, 1.0)
    lin_vel_y: tuple[float, float] = (0.0, 0.6)
    ang_vel_z: tuple[float, float] = (-1.0, 1.0)
    randomize_linear_sign: bool = True #给x/y各自随机+-号
    nonzero_probability: tuple[float, float, float] = (0.9, 0.75, 0.5)
    # Mutually exclusive direct-command categories; the remainder keeps the
    # original component-wise sampling. Waypoint terrains are not overridden.
    stand_probability: float = 0.20
    low_speed_probability: float = 0.15
    low_speed_range: tuple[float, float] = (0.1, 0.15)  # XY magnitude, not per axis
    waypoint_speed: tuple[float, float] = (0.4, 0.8) #沿路径前进的速度大小
    waypoint_moving_probability: float = 0.95
    in_place_start_iteration: int = 1000 #前1000个iteration不采样原地旋转
    in_place_probability: float = 0.15 # 之后15%的direct环境拿到原地转的指令
    in_place_ang_vel_z: tuple[float, float] = (-0.5, 0.5) # 原地转的角速度范围
    goal_yaw_rate_limit: float = 1.0

    # 梅花桩/轮胎阵：对正直行、带入场误差的直行，以及原航点回合。
    intent_aligned_probability: float = 0.5
    intent_entry_probability: float = 0.3
    intent_entry_yaw_deg: tuple = (5.0, 10.0)
    intent_entry_lateral_m: float = 0.03
    play_control: str = "body_forward"
    # 与 MuJoCo 键盘一致：最终合成命令再统一限变化率。
    linear_command_acceleration: float = 1.5
    angular_command_acceleration: float = 3.0
    # play 可固定入场条件；None 为原来的对正路线测试。
    play_entry_yaw_deg: float | None = None
    play_entry_offset_m: float | None = None


@configclass
class RCDogObservationsCfg:
    """Scaling and noise after scaling, without changing the 845/3000 layout."""
    # 本体感知缩放（45 维 = 角速度 3 + 投影重力 3 + 线指令 2 + 角指令 1 +
    # 关节角相对默认站姿 12 + 关节速度 12 + 上一动作 12）。缩放后约等于 1.0 的量：
    # 角速度 4 rad/s、线指令 0.5 m/s、角指令 4 rad/s、关节速度 20 rad/s。
    angular_velocity_scale: float = 0.25
    gravity_scale: float = 1.0  # 投影重力本身已归一化
    linear_command_scale: float = 2.0
    angular_command_scale: float = 0.25
    joint_position_scale: float = 1.0  # 输入是 joint_pos - default_joint_pos
    joint_velocity_scale: float = 0.05
    previous_action_scale: float = 0.1

    # 观测噪声：[−1, 1] 均匀分布 × 幅值，在缩放之后叠加；只作用于 policy 观测，
    # 指令和上一动作不加噪。历史 10 帧带噪，末尾另有 45 维当前无噪本体感知。
    enable_noise: bool = True
    angular_velocity_noise: float = 0.05
    gravity_noise: float = 0.05
    joint_position_noise: float = 0.01
    joint_velocity_noise: float = 0.01

    # 高度扫描（300 维）：相对机身高度的地形高度，NaN 记为 2 m，钳到 ±2 m 后乘 0.5。
    height_clip: tuple[float, float] = (-2.0, 2.0)
    height_scale: float = 0.5

    # 特权信息缩放（50 维，只给 critic）：接触力模长、关节输出力矩、
    # 执行器刚度/阻尼（仅 hip_thigh 一组）、base 质量增量（kg，相对默认质量）。
    contact_force_scale: float = 0.01
    joint_torque_scale: float = 0.01
    stiffness_scale: float = 0.01
    damping_scale: float = 0.25
    mass_delta_scale: float = 0.2


@configclass
class RCDogTerminationsCfg:
    """Existing cutoffs; optional flat-specific checks are disabled by default."""
    max_roll_rad: float = 1.5
    max_pitch_rad: float = 1.5
    minimum_world_height_m: float = -5.0
    base_contact_force_n: float | None = None


@configclass
class RCDogLocoEnvCfg(DirectRLEnvCfg):
    ui_window_class_type: type | None = None
    stage_id: str = ""
    stage_name: str = ""
    stage_reference: str = ""
    # RCDog owns its configuration; the shared Go2 class is execution machinery.
    terrain_mode: str = "rough"
    terrain_settings: RCDogTerrainCfg = RCDogTerrainCfg()
    commands: RCDogCommandsCfg = RCDogCommandsCfg()
    observations: RCDogObservationsCfg = RCDogObservationsCfg()
    terminations: RCDogTerminationsCfg = RCDogTerminationsCfg()
    base_body_name: str = "base_link"
    feet_body_names: str | list[str] = ["fl_foot_link", "fr_foot_link", "rl_foot_link", "rr_foot_link"]
    undesired_contact_body_names: list[str] = [".*_thigh_joint", ".*_calf_joint"]
    policy_joint_names: list[str] | None = [
        "fl_hip_joint", "fr_hip_joint", "rl_hip_joint", "rr_hip_joint",
        "fl_thigh_joint", "fr_thigh_joint", "rl_thigh_joint", "rr_thigh_joint",
        "fl_calf_joint", "fr_calf_joint", "rl_calf_joint", "rr_calf_joint",
    ]
    privileged_actuator_name: str = "hip_thigh"
    # 关闭共享 Go2 的增益课程；RCDog 使用 events.randomize_pd_gains。
    randomize_actuator_gains: bool = False
    episode_length_s = 25.0
    decimation = 4

    sim: SimulationCfg = SimulationCfg(
        dt=1 / 200,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="average",
            restitution_combine_mode="average",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        physx=PhysxCfg(gpu_max_rigid_patch_count=10 * 2**18),
    )

    state_space = 0

    action_space = 12
    action_scale = 0.25
    # Only hip targets use the override; None preserves a saved global scale.
    hip_action_scale: float | None = 0.125
    action_target_clip = (-100.0, 100.0)
    # Target protection in physical radians. The order follows actor joints:
    # four hips, four thighs, four calves. This is not a measured cable envelope.
    joint_target_limit_factor: float | None = 0.9
    joint_target_velocity_limits: tuple[float, ...] | None = (
        12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0,
        6.0, 6.0, 6.0, 6.0,
    )
    is_play_env = False

    cmd_resample_interval = (4.0, 4.0)

    scene = InteractiveSceneCfg(num_envs=4096, env_spacing=10, replicate_physics=True)
    events: RCDogEventCfg = RCDogEventCfg()
    rewards: RCDogRewardCfg = RCDogRewardCfg()

    # ground terrain
    terrain = TerrainImporterCfg(
        class_type=ParkourTerrainImporter,
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=RCDogTerrainCfg().flat,
        max_init_terrain_level=0,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="average",
            restitution_combine_mode="average",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        visual_material=None,
        debug_vis=False,
    )

    # robots
    robot: ArticulationCfg = RCDOG_CFG.replace(prim_path="/World/envs/env_.*/Robot")

    # height map raycaster
    height_scanner = RayCasterCfg(
        prim_path="/World/envs/env_.*/Robot/base_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.4, 0.0, 10.0)),
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=(2.0 - 2e-9, 1.5 - 2e-9)),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
        ray_alignment="yaw",
    )

    # Reward-only local ground-height scanner used by the RobotLab reward definitions.
    height_scanner_small = RayCasterCfg(
        prim_path="/World/envs/env_.*/Robot/base_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=(0.4, 0.3)),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
        ray_alignment="yaw",
    )

    # ODIN stays enabled on flat and rough terrain. The legacy field name is
    # retained because JEPLO's shared scene API calls this sensor "mid360".
    sensor_variant: str = "spatial"
    sensor_profile_path: str | None = None
    mid360 = Odin1RayCasterCfg(
        prim_path="/World/envs/env_.*/Robot/base_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.1993, 0.0055, 0.1135), rot=(1.0, 0.0, 0.0, 0.0)),
        drift_range=(0.0, 0.0),
        ray_alignment="base",
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
        max_distance=6.0,
        observation_max_distance=2.0,
    )
    lidar_depth_generator_class: type = Odin1DepthGenerator
    lidar_num_stacked: int = 1
    lidar_noise_std: float = 0.005
    lidar_bottom_dropout_fraction: float = 0.0

    num_obs_hist = 10
    num_depth_stack = 2
    depth_delay = 1
    depth_update_freq = 5
    obs_proprio_dim = 45
    obs_proprio_hist_dim = obs_proprio_dim * num_obs_hist
    obs_height_scan_dim = 300
    obs_priv_dim = 50
    obs_critic_proprio_dim = obs_proprio_dim

    obs_proprio_hist_range = (0, obs_proprio_hist_dim)
    obs_height_scan_range = (obs_proprio_hist_range[1], obs_proprio_hist_range[1] + obs_height_scan_dim)
    obs_priv_range = (obs_height_scan_range[1], obs_height_scan_range[1] + obs_priv_dim)
    obs_critic_proprio_range = (obs_priv_range[1], obs_priv_range[1] + obs_critic_proprio_dim)
    observation_space = obs_critic_proprio_range[1]

    obs_curr_proprio_range = (obs_proprio_hist_range[0], obs_proprio_hist_range[0] + obs_proprio_dim)
    obs_curr_proprio_actions_range = (obs_curr_proprio_range[0] + 33, obs_curr_proprio_range[0] + 45)
    # Legacy metadata names: these fields live in privileged data, not the 45-D proprio vector.
    obs_curr_proprio_feet_contact_range = (obs_priv_range[0] + 7, obs_priv_range[0] + 11)
    obs_curr_proprio_terrain_flat_one_hot_range = (obs_priv_range[0] + 11, obs_priv_range[0] + 13)
    obs_curr_proprio_cmd_range = (obs_curr_proprio_range[0] + 6, obs_curr_proprio_range[0] + 9)
    obs_base_lin_vel_dim = 3
    obs_base_lin_vel_range = (obs_priv_range[0], obs_priv_range[0] + obs_base_lin_vel_dim)
    obs_foot_clearance_dim = 4
    obs_foot_clearance_range = (obs_base_lin_vel_range[1], obs_base_lin_vel_range[1] + obs_foot_clearance_dim)

    # sensors
    contact_sensor = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot/.*",
        history_length=3,
        track_air_time=True,
        track_pose=True,
    )

    def __post_init__(self):
        self.sim.render_interval = self.decimation
        self.sim.physx.enable_external_forces_every_iteration = True
        # self.sim.physx.gpu_max_rigid_patch_count = int(1 * 1024 * 1024)  # 1 million
        self.sim.physx.gpu_collision_stack_size = int(512 * 1024 * 1024)  # 128 MB

        self.contact_sensor.update_period = self.sim.dt
        self.height_scanner.update_period = self.sim.dt * self.decimation
        self.height_scanner_small.update_period = self.sim.dt * self.decimation
        self.mid360.update_period = 1.0 / self.mid360.nominal_frame_rate_hz
        apply_terrain_mode(self)
        configure_sensor_variant(self, self.sensor_variant, self.sensor_profile_path)
        self.validate_interfaces()

    def validate_interfaces(self):
        # Actor/critic and JEPA checkpoints use this fixed observation layout.
        if (self.num_obs_hist, self.obs_proprio_dim, self.obs_height_scan_dim,
                self.obs_priv_dim, self.num_depth_stack, self.action_space) != (10, 45, 300, 50, 2, 12):
            raise ValueError("RCDog CTS currently requires 10x45 proprio, 300 heights, 50 privileged, 2 depth frames and 12 actions")
        for bounds in (self.commands.lin_vel_x, self.commands.lin_vel_y, self.commands.ang_vel_z):
            if len(bounds) != 2 or bounds[0] > bounds[1]:
                raise ValueError("Command ranges must be ordered pairs")
        if (len(self.commands.nonzero_probability) != 3
                or not all(0.0 <= p <= 1.0 for p in self.commands.nonzero_probability)):
            raise ValueError("Command probabilities must contain three values in [0,1]")
        category_probabilities = (
            self.commands.stand_probability,
            self.commands.low_speed_probability,
            self.commands.in_place_probability,
        )
        if (not all(0.0 <= p <= 1.0 for p in category_probabilities)
                or sum(category_probabilities) > 1.0 + 1.0e-9):
            raise ValueError("Direct command category probabilities must be in [0,1] and sum to at most 1")
        low_speed_range = self.commands.low_speed_range
        if (len(low_speed_range) != 2
                or not 0.0 < low_speed_range[0] <= low_speed_range[1]):
            raise ValueError("Low-speed magnitude range must be a positive ordered pair")
        if self.rewards.curriculum_steps_per_iteration < 1:
            raise ValueError("Reward curriculum_steps_per_iteration must be positive")
        from .mdp.rewards import validate_gait_reward_config
        validate_gait_reward_config(self.rewards)
        # A pair of None values is reserved for legacy checkpoint playback.
        import math
        target_factor = getattr(self, "joint_target_limit_factor", None)
        target_rates = getattr(self, "joint_target_velocity_limits", None)
        if (target_factor is None) != (target_rates is None):
            raise ValueError("Joint target factor and velocity limits must both be configured or disabled")
        if target_factor is not None:
            if not math.isfinite(float(target_factor)) or not 0.0 < target_factor <= 1.0:
                raise ValueError("Joint target limit factor must be finite and in (0,1]")
            if (len(target_rates) != self.action_space
                    or not all(math.isfinite(float(x)) and x > 0.0 for x in target_rates)):
                raise ValueError("Joint target velocity limits must contain 12 finite positive values")
