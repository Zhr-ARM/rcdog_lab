"""带 MID-360 的 CDUT 四足机器人。这里配置站姿、电机和 URDF 导入参数。"""

import isaaclab.sim as sim_utils
from isaaclab.assets.articulation import ArticulationCfg

from . import BASE_LINK, CDUT_DOG_URDF, POLICY_JOINT_NAMES
from .cdut_actuator import CdutActuatorCfg

# 四条腿共用同一组默认角度（rad），对应策略动作全为零时的站姿。
_STAND = ArticulationCfg.InitialStateCfg(
    pos=(0.0, 0.0, 0.37),  # 初始机身高度（m）
    joint_pos={
        ".*_hip_joint": 0.0,
        ".*_thigh_joint": -2.11744715,
        ".*_calf_joint": 1.45661824,
    },
    joint_vel={".*": 0.0},
)

# 全部采用关节端参数。小腿的 2∶1 减速已计入，无需再次换算。
_HIP_THIGH = ".*_(hip|thigh)_joint"
_CALF = ".*_calf_joint"
_MAX_TORQUE = {_HIP_THIGH: 19.94, _CALF: 61.0}  # N·m

_J60 = CdutActuatorCfg(
    joint_names_expr=list(POLICY_JOINT_NAMES),
    stiffness=30.0,  # Kp
    damping=1.0,  # Kd
    armature={_HIP_THIGH: 0.0015, _CALF: 0.016},  # 等效转动惯量（kg·m²）
    friction=0.0,
    effort_limit=_MAX_TORQUE.copy(),
    effort_limit_sim=_MAX_TORQUE.copy(),
    # 小腿空载转速为 7.745 rad/s，PhysX 限速取 7.4 rad/s，留出余量。
    velocity_limit={_HIP_THIGH: 24.18, _CALF: 7.745},
    velocity_limit_sim={_HIP_THIGH: 24.18, _CALF: 7.4},
)

# 保留独立足端，方便分别读取四只脚的接触力。
_URDF = sim_utils.UrdfFileCfg(
    asset_path=str(CDUT_DOG_URDF),
    root_link_name=BASE_LINK,
    fix_base=False,
    merge_fixed_joints=False,
    activate_contact_sensors=True,
    replace_cylinders_with_capsules=True,
    self_collision=False,
    rigid_props=sim_utils.RigidBodyPropertiesCfg(
        disable_gravity=False,
        retain_accelerations=False,
        linear_damping=0.0,
        angular_damping=0.0,
        max_linear_velocity=1000.0,
        max_angular_velocity=1000.0,
        max_depenetration_velocity=1.0,
    ),
    articulation_props=sim_utils.ArticulationRootPropertiesCfg(
        enabled_self_collisions=False,
        solver_position_iteration_count=8,
        solver_velocity_iteration_count=4,
    ),
    # 力矩由 J60 模型计算，关闭导入器自带的 PD，避免重复施力。
    joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
        gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0)
    ),
)

CDUT_DOG_CFG = ArticulationCfg(
    spawn=_URDF,
    init_state=_STAND,
    actuators={"J60": _J60},
    soft_joint_pos_limit_factor=0.9,
)
