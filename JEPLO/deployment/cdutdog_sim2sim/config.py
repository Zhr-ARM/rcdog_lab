"""只读训练与预置模型目录。加载模型时按 env.yaml 自动适配倒装 14° 与原装正装 30° 支架及视场。"""

import sys
from pathlib import Path

JEPLO = Path(__file__).resolve().parents[2]
TRAIN = JEPLO / "training"
sys.path[:0] = [str(TRAIN), str(TRAIN / "go2_parkour")]
XML = TRAIN / "resources/cdut_dog/cdut_dog_mid360.xml"
MODELS = JEPLO / "models"
LOGS = TRAIN / "logs/rsl_rl/cdutdog_parkour"
DEFAULT_MODELS = MODELS if MODELS.is_dir() else LOGS
PORT = 18088
APPROACH = 2.0  # 障碍测试时机身起点到入口线的距离（m）

DT = 0.005
SUBSTEPS = 4
PERIOD = DT * SUBSTEPS
DEPTH_INTERVAL = 5  # 每 5 个控制步同步更新深度图和 GRU（10 Hz）
STAND = (0.0, -2.11744715, 1.45661824)
TERRAINS = {
    "平地": "flat",
    "ROBOCON 障碍赛全场": "robocon",
    "梅花桩": "stones",
    "沟壑组合": "gap",
    "独木桥": "bridge",
    "高墙": "wall",
    "轮胎阵": "tires",
    "砖木坑": "pit",
}
# 默认雷达外参及视场（倒装 14° 主力版）；运行中由 Policy 从所选模型的 env.yaml 动态覆盖。
LIDAR_POS = (0.275, 0.0, 0.055)
LIDAR_QUAT = (0.0, 0.99254615164, 0.0, -0.12186934340)
AZIMUTH = (-60.0, 60.0)
ELEVATION = (-7.0, 52.0)
HEIGHT, WIDTH = 25, 60
MAX_RANGE = 2.0
