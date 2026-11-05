import isaaclab.sim as sim_utils
from isaaclab.actuators import IdealPDActuatorCfg
from isaaclab.assets import ArticulationCfg
from . import RCDOG_USD_PATH


RCDOG_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(RCDOG_USD_PATH),
        activate_contact_sensors=True,
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=4,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.37),
        joint_pos={
            ".*_hip_joint": 0.0,
            ".*_thigh_joint": -2.11744715,
            ".*_calf_joint": 1.45661824,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "hip_thigh": IdealPDActuatorCfg(
            joint_names_expr=[
                ".*_hip_joint",
                ".*_thigh_joint",
            ],
            stiffness=30.0,
            damping=1.0,
            effort_limit=19.94,
            effort_limit_sim=19.94,
            velocity_limit_sim=24.18,
            armature=0.0015,
        ),
        "calf": IdealPDActuatorCfg(
            joint_names_expr=[".*_calf_joint"],
            stiffness=30.0,
            damping=1.0,
            effort_limit=61.0,
            effort_limit_sim=61.0,
            velocity_limit_sim=7.745,
            armature=0.016,
        ),
    },
)
