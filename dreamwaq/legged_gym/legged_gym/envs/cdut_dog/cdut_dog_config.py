from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO


class CdutDogCfg(LeggedRobotCfg):
    """DreamWaQ configuration for CDUT Dog (rcdog_lab URDF).
    Inherits directly from LeggedRobotCfg; DreamWaQ/terrain/reward/DR params
    reference A1RoughWaqCfg, while standing pose and joint PD reference rcdog_lab.
    """

    class terrain(LeggedRobotCfg.terrain):
        measure_heights = True
        # terrain types: [smooth slope, rough slope, stairs up, stairs down, discrete]
        terrain_proportions = [0.1, 0.1, 0.35, 0.25, 0.2]

    class env(LeggedRobotCfg.env):
        num_envs = 4096
        num_observations = 45  # o(45)
        len_obs_history = 5  # o_H
        num_context = 16  # z
        num_estvel = 3  # v
        num_privileged_obs = 190  # d(3) + h(187)
        num_actions = 12
        env_spacing = 3.0  # not used with heightfields/trimeshes
        send_timeouts = True
        episode_length_s = 20

    class init_state(LeggedRobotCfg.init_state):
        # Standing height & default joint angles from Zhr-ARM/rcdog_lab (rcdog.py)
        pos = [0.0, 0.0, 0.37]  # x,y,z [m]
        default_joint_angles = {  # = target angles [rad] when action = 0.0
            "fl_hip_joint": 0.0,
            "fr_hip_joint": 0.0,
            "rl_hip_joint": 0.0,
            "rr_hip_joint": 0.0,
            "fl_thigh_joint": -2.11744715,
            "fr_thigh_joint": -2.11744715,
            "rl_thigh_joint": -2.11744715,
            "rr_thigh_joint": -2.11744715,
            "fl_calf_joint": 1.45661824,
            "fr_calf_joint": 1.45661824,
            "rl_calf_joint": 1.45661824,
            "rr_calf_joint": 1.45661824,
        }

    class control(LeggedRobotCfg.control):
        # PD Drive parameters from Zhr-ARM/rcdog_lab (rcdog.py)
        control_type = "P"
        # Exact J60 hardware quantization ticks (motor side: hip/thigh 35/1.2, calf 12.0/0.40)
        stiffness = {
            "hip_joint": 35.0,
            "thigh_joint": 35.0,
            "calf_joint": 48.0,
        }  # [N*m/rad]
        damping = {
            "hip_joint": 1.2,
            "thigh_joint": 1.2,
            "calf_joint": 1.6,
        }  # [N*m*s/rad]
        # action scale: target angle = actionScale * action + defaultAngle
        action_scale = {
            "hip_joint": 0.125,
            "thigh_joint": 0.25,
            "calf_joint": 0.25,
        }
        # decimation: Number of control action updates @ sim DT per policy DT
        decimation = 4  # 50Hz @ 200Hz sim

    class sim(LeggedRobotCfg.sim):
        dt = 0.005  # 200Hz
        substeps = 1
        gravity = [0.0, 0.0, -9.81]  # [m/s^2]
        up_axis = 1  # 0 is y, 1 is z

    class asset(LeggedRobotCfg.asset):
        file = "{LEGGED_GYM_ROOT_DIR}/resources/robots/cdut_dog/urdf/cdut_dog.urdf"
        name = "cdut_dog"
        foot_name = "foot"
        penalize_contacts_on = ["thigh", "calf"]
        terminate_after_contacts_on = ["base"]
        self_collisions = 1  # 1 to disable, 0 to enable
        flip_visual_attachments = False  # STL meshes
        armature = {
            "hip_joint": 0.0015,
            "thigh_joint": 0.0015,
            "calf_joint": 0.016,
        }

    class commands(LeggedRobotCfg.commands):
        inference_policy = False
        inference_command = "x"  # "y", "mix"
        curriculum = True
        max_curriculum = 1.0
        num_commands = 4  # lin_vel_x, lin_vel_y, ang_vel_yaw, heading
        resampling_time = 10.0  # [s]
        heading_command = True
        lin_vel_deadzone = 0.1  # [m/s] deadzone for command zeroing & stand_still
        ang_vel_deadzone = 0.1  # [rad/s] deadzone for stand_still yaw check
        zero_cmd_prob = 0.05  # 5% probability of true stationary [0, 0, 0] command

        class ranges(LeggedRobotCfg.commands.ranges):
            lin_vel_x = [-1.0, 1.0]  # [m/s]
            lin_vel_y = [-1.0, 1.0]  # [m/s]
            ang_vel_yaw = [-1, 1]  # [rad/s]
            heading = [-3.14, 3.14]

    class domain_rand(LeggedRobotCfg.domain_rand):
        system_delay = True
        obs_delay_range = [0.25, 0.75]  # fallback ratio if obs_delay_range_ms is None
        obs_delay_range_ms = [5, 15]  # [ms] discrete ZOH sensor delay (1~3 x 5ms steps, no LPF interpolation)
        action_delay_range_ms = [5, 25]  # [ms] substep action delay (1~5 x 5ms steps)
        push_robots = True
        push_interval_s = 3.5  # 对照试验: 从 1.0s 降低推搡频率至 3.5s
        max_push_vel_xy = 1.0
        randomize_friction = True
        friction_range = [0.2, 1.25]
        randomize_base_mass = True
        added_mass_range = [-1.0, 3.0]  # base URDF=14.0 kg -> total 13.0~17.0 kg
        randomize_p_gains = True
        p_gains_range = [0.80, 1.15]
        randomize_d_gains = True
        d_gains_range = [0.75, 1.25]
        randomize_motor_strength = True
        motor_strength_range = [0.80, 1.10]
        randomize_com = True
        com_base_only = True
        com_range = [-0.06, 0.06]  # base_link CoM ±6cm (~±2.3cm whole-body CoM)
        randomize_motor_zero_offset = True
        motor_zero_offset_range = [-0.05, 0.05]  # [rad] (~±2.86 deg) encoder zeroing offset per episode

    class rewards(LeggedRobotCfg.rewards):
        """DreamWaQ paper reward weights (referencing A1RoughWaqCfg),
        with base_height_target matched to rcdog_lab standing height (0.33 m).
        """

        only_positive_rewards = False
        soft_dof_pos_limit = 0.92
        base_height_target = 0.33
        desired_foot_height = 0.09
        feet_air_time_target = 0.16  # 0.16s threshold -> clean 0.20~0.30s trot swings
        foot_height_offset = 0.045  # *_foot_link origin to foot sphere bottom (~0.0452m)
        foot_clearance_one_sided = True
        stand_still_max_grav_xy = None  # disabled: prevents intentional >8.6 deg pitch-bow reward hacking
        stand_still_flat_span_m = 0.03  # [m] full pose penalty when 4-foot terrain height span <= 3cm
        stand_still_stair_span_m = 0.10  # [m] smooth ramp to min_pose_weight on >=10cm stairs
        stand_still_stair_weight = 0.15  # residual pose regularization on steep stairs
        stand_still_vel_weight = 0.05  # penalize joint velocity |dq| while standing on all terrains
        stand_still_unloaded_foot_weight = 1.0  # penalize any lifted/unloaded foot (<5N) on ALL terrains
        stand_still_min_foot_force_n = 5.0  # [N] (~0.5kg) minimum vertical load per foot when standing

        class scales(LeggedRobotCfg.rewards.scales):
            tracking_lin_vel = 1.0
            tracking_ang_vel = 0.5
            lin_vel_z = -2.0
            ang_vel_xy = -0.05
            orientation = -0.2
            dof_acc = -2.5e-7
            joint_power = -2.0e-5
            base_height = -3.0
            action_rate = -0.01
            smoothness = -0.01
            power_distribution = -5.0e-7
            foot_clearance = -0.5
            hip_pos = -0.5
            termination = -0.0
            torques = -0.0
            dof_vel = -0.0
            feet_air_time = 1.0
            feet_slip = -0.20
            collision = -0.1
            feet_stumble = -0.0
            stand_still = -0.4
            dof_pos_limits = -1.0

    class normalization(LeggedRobotCfg.normalization):
        fixed_norm = True  # HIMLoco-aligned fixed physical scales (ang_vel=0.25, dof_vel=0.05, lin_vel=2.0)

    class noise(LeggedRobotCfg.noise):
        add_noise = True
        noise_level = 1.0

        class noise_scales(LeggedRobotCfg.noise.noise_scales):
            gravity = 0.05
            dof_vel = 1.0    # physical rad/s; multiplied by obs_scales.dof_vel=0.05 -> ±0.05 scaled


class CdutDogCfgPPO(LeggedRobotCfgPPO):
    """DreamWaQ PPO + CENet configuration for CDUT Dog.
    Inherits directly from LeggedRobotCfgPPO; parameters reference A1RoughCfgWaqPPO.
    """

    seed = 1

    class algorithm(LeggedRobotCfgPPO.algorithm):
        entropy_coef = 0.01

    class vae:
        l2_norm_context = True       # HIMLoco-style unit hypersphere context z = F.normalize(mu, dim=-1)
        clean_body_recon = True      # Reconstruct noise-free 30-dim body state (exclude commands & actions)
        output_dim = 30              # [base_ang_vel(3), projected_gravity(3), dof_pos(12), dof_vel(12)]
        recon_coef = 20.0            # Scale compensation under fixed_norm=True so recon_loss matches vel_loss
        est_vel_clip = 5.0           # ±2.5 m/s physical clamp (* 2.0 lin_vel scale = ±5.0)
        logit_norm_reg = 1.0e-4      # Keeps pre-norm context logits well-conditioned near unit norm
        beta = 0.0
        beta_limit = 0.08
        beta_warmup_iters = 3000
        free_bits = 0.05
        max_grad_norm = 1.0
        learning_rate = 0.01
        min_lr = 0.0015
        patience = 100
        factor = 0.8

    class runner(LeggedRobotCfgPPO.runner):
        obs_rms = False
        privileged_obs_rms = True
        true_vel_rms = False
        ada_boot = True
        boot_anneal_start = 2000
        boot_anneal_end = 6000
        rms_freeze_iter = 6000
        vae_class_name = "CENet"
        run_name = ""
        experiment_name = "cdut_dog"
        max_iterations = 10000
        save_interval = 200
