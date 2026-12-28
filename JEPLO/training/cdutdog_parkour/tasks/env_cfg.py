"""CDUT 四足越障任务。物理步长 5 ms，策略每 20 ms 输出一次动作。"""

from go2_parkour.tasks.go2_loco_env_cfg import RewardCfg
from go2_parkour.terrain.parkour_terrain_importer import ParkourTerrainImporter
from isaaclab import sim
import isaaclab.sim as sim_utils
from isaaclab.envs import DirectRLEnvCfg, mdp
from isaaclab.managers import EventTermCfg, SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass

from ..assets import BASE_LINK, CDUT_DOG_CFG
from ..sensor import Mid360Cfg
from ..terrains import COURSES


@configclass
class EventCfg:
    """每个环境启动时只采样一次。电机延迟、雷达偏移由各自模块在回合重置时处理。"""

    mass = EventTermCfg(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=BASE_LINK),
            "mass_distribution_params": (0.9, 1.1),
            "operation": "scale",
            "recompute_inertia": True,
        },
    )
    # 仅移动机身的局部质心。启动时相对 CAD 值偏移一次，回合重置时不再累加。
    com = EventTermCfg(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=BASE_LINK),
            "com_range": {axis: (-0.02, 0.02) for axis in "xyz"},
        },
    )
    material = EventTermCfg(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "static_friction_range": (0.5, 1.2),
            "dynamic_friction_range": (0.4, 1.1),
            "restitution_range": (0.0, 0.1),
            "make_consistent": True,
            "num_buckets": 64,
        },
    )


@configclass
class CdutDogEnvCfg(DirectRLEnvCfg):
    # 训练模式只改这里。True 纯平地练步态，False 六种障碍混合训练并固定保留 20% 平地。
    flat_only: bool = True
    student_env_ratio: float = 0.25  # 训练入口会同步 CTS 实际设置，用于分配师生各自的地形配额
    episode_length_s = 25.0
    is_finite_horizon = False  # 成功和超时均向 PPO 传递截断标记，用于价值引导。
    decimation = 4
    sim = sim.SimulationCfg(
        dt=0.005,
        render_interval=decimation,
        physx=sim.PhysxCfg(
            enable_external_forces_every_iteration=True,
            gpu_max_rigid_patch_count=10 * 2**18,
            gpu_collision_stack_size=512 * 1024**2,
        ),
    )
    scene = InteractiveSceneCfg(num_envs=4096, env_spacing=10, replicate_physics=True)
    events = EventCfg()
    robot = CDUT_DOG_CFG.replace(prim_path="/World/envs/env_.*/Robot")
    # 默认站姿落地自然机身高度约 0.347 m，平地与障碍统一对齐 0.34 m，避免在障碍上强行拔高。
    flat_base_height_target: float = 0.34
    rewards = RewardCfg(
        base_height_target=flat_base_height_target,
        base_height_l2_initial=-1.0,
        base_height_l2_final=-2.5,
        base_height_l2_end_iteration=1500,
    )
    contact_sensor = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot/.*", update_period=sim.dt, history_length=3
    )
    # 官方的小范围地面扫描只用于奖励，不改变师生观测。
    height_scanner_small = RayCasterCfg(
        prim_path=f"/World/envs/env_.*/Robot/{BASE_LINK}",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=(0.4, 0.3)),
        mesh_prim_paths=["/World/ground"],
        ray_alignment="yaw",
        update_period=sim.dt * decimation,
        debug_vis=False,
    )
    mid360 = Mid360Cfg()
    # 在建场景时配对生成地形网格与判定表，确保二者共用同一批随机尺寸。
    terrain = TerrainImporterCfg(
        class_type=ParkourTerrainImporter,
        prim_path="/World/ground",
        terrain_type="generator",
        max_init_terrain_level=0,
        visual_material=None,
        # 显式使用 1.0 + multiply，避免沿用默认 0.5 + average 把有效摩擦上限腰斩到 0.85 而漏训高抓地地面。
        physics_material=sim_utils.RigidBodyMaterialCfg(
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
            friction_combine_mode="multiply",
            restitution_combine_mode="average",
        ),
    )

    is_play_env = False
    manual_control = False  # 开启后，外部向 env.manual_command 写入 [vx, vy, wz]
    command_stages = dict.fromkeys(COURSES, 0)  # 各项目起始阶段 0/1/2，训练中按本项目学生成绩独立升降
    drill = False  # 单独练停走时开启，不参与地形升降

    # 保持官方 CTS 接口。深度图独立返回，不拼入 845 维向量。
    action_space = 12
    state_space = 0
    observation_space = 845
    num_obs_hist = 10
    num_depth_stack = mid360.num_depth_stack
    obs_proprio_dim = 45
    obs_proprio_hist_dim = 450
    obs_height_scan_dim = 300
    obs_priv_dim = 50
    obs_critic_proprio_dim = 45
    obs_proprio_hist_range = (0, 450)
    obs_height_scan_range = (450, 750)
    obs_priv_range = (750, 800)
    obs_critic_proprio_range = (800, 845)

    obs_curr_proprio_range = (0, 45)
    obs_curr_proprio_cmd_range = (6, 9)
    obs_curr_proprio_actions_range = (33, 45)
    obs_base_lin_vel_dim = 3
    obs_base_lin_vel_range = (750, 753)
    obs_foot_clearance_dim = 4
    obs_foot_clearance_range = (753, 757)
    # 足端接触、地形标记属于特权信息，不能指向第二帧本体历史。
    obs_curr_proprio_feet_contact_range = (757, 761)
    obs_curr_proprio_terrain_flat_one_hot_range = (761, 763)
