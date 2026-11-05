"""阶段 1：平地移动。

历史依据：logs/rsl_rl/rcdog_loco/v0.1.1/params/{env,agent}.yaml。
选择 v0.1.1（Git e946604），它才是 v0.2 续训所用 model_3000.pt 的实际平地来源。
保持髋关节动作缩放 0.125、偏离默认髋角惩罚 -0.10；训练预算 6000 次更新。
历史运行名只记录参数出处，运行不依赖其目录；公开版默认接续上一阶段的新运行。
修改本阶段的地形、命令、奖励和训练预算就在此文件；机器人与观测/网络接口共用基础配置。
"""

from isaaclab.utils import configclass

from .rcdog_loco_env_cfg import RCDogCommandsCfg, RCDogLocoEnvCfg
from .rcdog_loco_ppo_cfg import RCDogCTSAlgorithmCfg, RCDogLocoPPOCfg
from .rcdog_rewards_cfg import RCDogRewardCfg
from .rcdog_terrain_cfg import (
    RCDogTerrainCfg,
    _generator,
    RCDogFlatTerrainCfg,
)


@configclass
class RCDogStage1FlatEnvCfg(RCDogLocoEnvCfg):
    """阶段 1 环境；不继承其他阶段，避免参数相互影响。"""

    stage_id: str = "stage1_flat"
    stage_name: str = "平地移动"
    stage_reference: str = "v0.1.1/params/env.yaml + v0.1.1/params/agent.yaml"
    terrain_mode: str = "flat"
    action_scale = 0.25
    hip_action_scale: float | None = 0.125

    # 速度区间与采样方式按历史快照；XY 在采样后独立随机正负号。
    commands: RCDogCommandsCfg = RCDogCommandsCfg(
        lin_vel_x=(0.4, 1.0),
        lin_vel_y=(0.0, 0.6),
        ang_vel_z=(-1.0, 1.0),
        randomize_linear_sign=True,
        nonzero_probability=(0.9, 0.75, 0.5),
        stand_probability=0.2,
        low_speed_probability=0.15,
        low_speed_range=(0.1, 0.15),
        waypoint_speed=(0.5, 1.2),
        waypoint_moving_probability=0.95,
        in_place_start_iteration=1000,
        in_place_probability=0.15,
        in_place_ang_vel_z=(-0.5, 0.5),
        goal_yaw_rate_limit=1.0,
        intent_aligned_probability=0.0,
        intent_entry_probability=0.0,
        intent_entry_yaw_deg=(0.0, 0.0),
        intent_entry_lateral_m=0.0,
        play_control='waypoint',
    )

    # 各阶段独立持有奖励权重；底层公式和接触修复继续共用。
    rewards: RCDogRewardCfg = RCDogRewardCfg(
        track_lin_vel_xy_exp=2.0,
        track_lin_vel_xy_std=0.5,
        track_ang_vel_z_exp=1.0,
        track_ang_vel_z_std=0.5,
        lin_vel_z_l2_initial=-3.0,
        lin_vel_z_l2_final=0.0,
        lin_vel_z_l2_start_iteration=0,
        lin_vel_z_l2_end_iteration=4000,
        ang_vel_xy_l2=-0.05,
        base_height_target=0.33,
        base_height_l2_initial=-1.0,
        base_height_l2_final=-10.0,
        base_height_l2_start_iteration=0,
        base_height_l2_end_iteration=5000,
        base_height_penalty_on_gaps=False,
        joint_acc_l2=-1e-07,
        joint_power=-2e-05,
        joint_torques_l2=-0.0001,
        action_rate_l2=-0.015,
        action_smoothness_l2=-0.015,
        undesired_contacts=-1.0,
        undesired_contact_threshold=5.0,
        joint_pos_limits=-2.0,
        feet_regulation=-0.05,
        feet_regulation_height_ratio=0.025,
        hip_pos_penalty_l1=-0.1,
        hip_stand_still_scale=1.0,
        hip_command_threshold=0.1,
        joint_pos_penalty_l1=-0.01,
        joint_stand_still_scale=1.0,
        joint_velocity_threshold=0.1,
        joint_command_threshold=0.1,
        feet_air_time=0.15,
        gait_frequency=0.2,
        gait_frequency_hz=2.5,
        gait_events_per_cycle=2,
        gait_duty_factor=0.6,
        gait_period_std_s=0.16,
        feet_air_time_std_s=0.1,
        feet_air_time_min_s=0.06,
        feet_air_time_max_s=0.5,
        gap_air_time_min_s=0.08,
        gap_air_time_max_s=0.6,
        gait_frequency_flat_only=True,
        gait_moving_threshold=0.2,
        gait_min_forward_speed=0.1,
        gait_min_upright_cos=0.7,
        gait_landing_height_tolerance_m=0.08,
        gait_max_period_s=2.0,
        gait_contact_on_force_n=5.0,
        gait_contact_off_force_n=1.0,
        gait_contact_debounce_steps=2,
        gait_reward_warmup_iterations=1000,
        stand_still_pose_l2=-0.5,
        stand_still_lin_command_threshold=0.05,
        stand_still_yaw_command_threshold=0.05,
        stand_still_flat_only=True,
        curriculum_steps_per_iteration=24,
        obstacle_forward_progress=0.0,
        obstacle_forward_speed_exp=0.0,
        obstacle_cross_track_l2=0.0,
        obstacle_heading_error_l2=0.0,
        obstacle_forward_tracking_scale=1.0,
        stone_first_contact=0.0,
        stone_single_ground_contact=0.0,
        stone_foot_placement_l2=0.0,
    )

    # L0～L5 课程参数和地形尺寸；阶段切换与地形升级相互独立。
    terrain_settings: RCDogTerrainCfg = RCDogTerrainCfg(
        num_rows=5,
        num_cols=3,
        max_init_terrain_level=0,
        curriculum_revision='stage1_flat_v1',
        stone_review_probability=0.0,
        gap_full_route_probability=0.0,
        gap_full_route_probability_after_warmup=0.0,
        gap_full_route_start_iteration=0,
        flat=_generator(
            curriculum=False,
            sub_terrains={"parkour_flat": RCDogFlatTerrainCfg(proportion=1.0)},
        ),
        rough=_generator(
            curriculum=False,
            sub_terrains={
                "parkour_flat": RCDogFlatTerrainCfg(
                    proportion=1.0,
                    platform_height=0.0,
                ),
            },
        ),
    )


@configclass
class RCDogStage1FlatPPOCfg(RCDogLocoPPOCfg):
    """本阶段更新预算；来源可在启动时用 --load_run / --checkpoint 覆盖。"""

    run_name = "stage1_flat"
    # 本阶段总更新预算：切换任务时从 0 计数，同一次运行断点恢复时继续累计。
    stage_iterations: int | None = 6000
    # 历史全局目标作为来源记录；阶段任务启动时由 stage_iterations 计算实际终点。
    max_iterations = 6000
    resume = False
    load_run = '.*'
    load_checkpoint = 'model_.*.pt'
    stone_eval_interval: int = 0

    # CTS 四阶段历史均相同：学生占 25%，编码器学习率 2e-4、损失系数 1。
    algorithm = RCDogCTSAlgorithmCfg(
        num_learning_epochs=10,
        num_mini_batches=4,
        learning_rate=0.001,
        schedule='adaptive',
        gamma=0.99,
        lam=0.95,
        entropy_coef=0.01,
        desired_kl=0.01,
        max_grad_norm=1.0,
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        normalize_advantage_per_mini_batch=False,
        rnd_cfg=None,
        symmetry_cfg=None,
        student_env_ratio=0.25,
        warmup_iters=(0, 0),
        student_encoder_learning_rate=0.0002,
        student_encoder_loss_coef=1.0,
    )
