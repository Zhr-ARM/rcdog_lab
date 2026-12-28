"""机器人资源路径、关节顺序和动作缩放。"""

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .cdut_dog import CDUT_DOG_CFG as CDUT_DOG_CFG

CDUT_DOG_URDF = Path(__file__).resolve().parents[2] / "resources/cdut_dog/urdf/cdut_dog_mid360.urdf"
BASE_LINK = "base_link"
LEG_NAMES = ("fl", "fr", "rl", "rr")  # 左前、右前、左后、右后
FOOT_LINK_NAMES = tuple(f"{leg}_foot_link" for leg in LEG_NAMES)

# JEPLO 按关节类型排列，每组内按左前、右前、左后、右后排列。URDF 则按腿排列。
POLICY_JOINT_NAMES = tuple(
    f"{leg}_{joint}_joint" for joint in ("hip", "thigh", "calf") for leg in LEG_NAMES
)
# 目标角度 = 默认角度 + 策略动作 × 缩放系数（rad）
ACTION_SCALE_BY_JOINT = {
    name: 0.125 if name.endswith("_hip_joint") else 0.25 for name in POLICY_JOINT_NAMES
}

# 速度和对应的噪声使用相同的缩放系数。
ANG_VEL_SCALE = 0.25
JOINT_VEL_SCALE = 0.05


def _proprio_noise(ang_vel, gravity, joint_pos, joint_vel):
    """按 45 维观测顺序生成噪声上限，指令和上一次动作不加噪声。"""
    return (
        (ang_vel * ANG_VEL_SCALE,) * 3
        + (gravity,) * 3
        + (0.0,) * 3
        + (joint_pos,) * 12
        + (joint_vel * JOINT_VEL_SCALE,) * 12
        + (0.0,) * 12
    )


# 以下均为缩放前的幅度。角速度和关节速度用 rad/s，关节位置用 rad。
TRAIN_PROPRIO_NOISE = _proprio_noise(ang_vel=0.3, gravity=0.08, joint_pos=0.05, joint_vel=1.5)
TEST_PROPRIO_NOISE = _proprio_noise(ang_vel=0.2, gravity=0.05, joint_pos=0.01, joint_vel=0.5)


def __getattr__(name: str):
    """延迟导入机器人配置，便于在 AppLauncher 启动前读取关节信息。"""
    if name != "CDUT_DOG_CFG":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from .cdut_dog import CDUT_DOG_CFG

    return CDUT_DOG_CFG
