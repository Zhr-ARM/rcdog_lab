"""RCDog reward weights, formula parameters, and training curricula.

The values are owned by RCDog and do not change the Go2 task. Every reward is
a rate: the environment multiplies its weighted value by ``step_dt`` once.
Touchdown bonuses are converted to rates before this common integration.
"""

from isaaclab.utils import configclass


@configclass
class RCDogRewardCfg:
    """Robot reward terms, formula parameters and training curricula."""

    # 速度跟踪：exp(-squared_error / std**2)。线速度采用机身 COM 速度。
    track_lin_vel_xy_exp: float = 2.0
    track_lin_vel_xy_std: float = 0.5
    track_ang_vel_z_exp: float = 1.0
    track_ang_vel_z_std: float = 0.5

    # 桩/轮胎前进：近零 vy/wz 表示允许自主回正；所有前进回合语义一致。
    # 路线只用于奖励，不生成控制命令，也不加入学生观测。
    obstacle_forward_progress: float = 0.75  # signed clip(v_along / v_command, -1, 1)
    obstacle_forward_speed_exp: float = 0.75  # exp(-speed_error**2/std**2) * positive progress
    obstacle_cross_track_l2: float = -0.25  # (route lateral error / scale)**2
    obstacle_heading_error_l2: float = -0.10  # (wrapped yaw error / std)**2, clipped at 3 std
    obstacle_heading_std_deg: float = 10.0  # 5 deg: -0.025/s; 10 deg: -0.10/s
    obstacle_forward_command_threshold: float = 0.05  # m/s，松键后无新增前进奖励
    obstacle_forward_speed_std: float = 0.20  # m/s
    obstacle_cross_track_scale_m: float = 0.20
    obstacle_forward_tracking_scale: float = 0.25  # 直行时旧 XY/yaw tracking 的局部比例
    # 达到这些显式横移/转向命令时，旧 tracking 恢复全强，路线奖励退至零。
    obstacle_explicit_lateral_command: float = 0.15  # m/s
    obstacle_explicit_yaw_command: float = 0.50  # rad/s

    # 机身运动：两项权重按 PPO iteration 线性变化，其他项保持常数。
    lin_vel_z_l2_initial: float = -3.0
    lin_vel_z_l2_final: float = 0.0
    lin_vel_z_l2_start_iteration: int = 0
    lin_vel_z_l2_end_iteration: int = 4000
    ang_vel_xy_l2: float = -0.05

    # 目标离地高度：按 RCDog 默认静态站姿设为 0.33 m。
    base_height_target: float = 0.33
    base_height_l2_initial: float = -1.0
    base_height_l2_final: float = -10.0
    base_height_l2_start_iteration: int = 0
    base_height_l2_end_iteration: int = 5000
    base_height_penalty_on_gaps: bool = False

    # 每个 episode 首次足底触及一个梅花桩顶面时奖励一次。
    stone_first_contact: float = 1.0
    # 梅花桩障碍区每次新发生单脚触地时扣一次，持续接触不重复扣分。
    stone_single_ground_contact: float = -1.0
    # 连续落脚引导：最近桩/平台安全矩形的距离与顶面以下高度；不固定脚序。
    stone_foot_placement_l2: float = -0.50
    stone_foot_placement_margin_m: float = 0.015
    stone_foot_placement_scale_m: float = 0.10
    stone_foot_placement_swing_free_m: float = 0.04
    stone_foot_placement_swing_fade_m: float = 0.08

    # 执行器输出和动作平滑。
    joint_acc_l2: float = -1.0e-7
    joint_power: float = -2.0e-5
    joint_torques_l2: float = -1.0e-4
    action_rate_l2: float = -0.015
    action_smoothness_l2: float = -0.015

    # 碰撞和关节限制。碰撞统计接触历史内超过阈值的非足部数量。
    undesired_contacts: float = -1.0
    undesired_contact_threshold: float = 5.0  # N
    joint_pos_limits: float = -2.0

    # 近地足端水平运动：sum(v_xy**2 * exp(-height / (ratio * target))).
    feet_regulation: float = -0.05
    feet_regulation_height_ratio: float = 0.025

    # 外展关节 / 大腿与小腿关节相对默认站姿的 L1 偏差。
    # 两项仅用于非站立命令；纯站立统一使用下面的默认角度 L2 惩罚。
    hip_pos_penalty_l1: float = -0.10
    hip_stand_still_scale: float = 1.0
    hip_command_threshold: float = 0.1
    joint_pos_penalty_l1: float = -0.01
    joint_stand_still_scale: float = 1.0
    joint_velocity_threshold: float = 0.1
    joint_command_threshold: float = 0.1

    # 保留单腿 T=2/2.5=0.8 s、60% 支撑占空比及 0.32 s 腾空目标。
    # 不约束腿间相位，也不保证观测到对角腿交替落地。
    feet_air_time: float = 0.15
    gait_frequency: float = 0.20
    gait_frequency_hz: float = 2.5
    gait_events_per_cycle: int = 2
    gait_duty_factor: float = 0.60
    gait_period_std_s: float = 0.16
    feet_air_time_std_s: float = 0.10
    feet_air_time_min_s: float = 0.06
    feet_air_time_max_s: float = 0.50
    # 沟槽不锁定步频或 0.32 s 腾空目标，只在有效落地时结算窗口内的腾空。
    gap_air_time_min_s: float = 0.08
    gap_air_time_max_s: float = 0.60
    gait_frequency_flat_only: bool = True
    gait_moving_threshold: float = 0.20  # m/s，低速/静止不强迫踩步
    gait_min_forward_speed: float = 0.10  # 沿平移指令方向的实际速度，m/s
    gait_min_upright_cos: float = 0.70
    gait_landing_height_tolerance_m: float = 0.08
    gait_max_period_s: float = 2.0
    # 独立支撑接触状态：垂直力滞回与去抖；计时与事件使用同一状态。
    gait_contact_on_force_n: float = 5.0
    gait_contact_off_force_n: float = 1.0
    gait_contact_debounce_steps: int = 2
    gait_reward_warmup_iterations: int = 1000

    # 纯静止：同时检查XY与yaw命令，原地转向/慢走不算站立。
    stand_still_pose_l2: float = -0.50
    stand_still_lin_command_threshold: float = 0.05
    stand_still_yaw_command_threshold: float = 0.05
    stand_still_flat_only: bool = True

    # 与 PPO rollout 长度同步；默认 24 控制步 = 1 PPO iteration。
    curriculum_steps_per_iteration: int = 24
