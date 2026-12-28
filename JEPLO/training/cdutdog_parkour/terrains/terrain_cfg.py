"""ROBOCON 2027 V2.0。长度用米，坡角用度。"""

import math

import numpy as np

SIZE = 9.0
FLAT_SIZE = 24.0  # 纯平地训练时从中心出发，满速直行 8 秒仍留有余量
LEVELS = 10
# 混合训练的固定配额，与地形网格的列数无关。
WEIGHTS = {
    "stones": 0.30,
    "gap": 0.15,
    "bridge": 0.10,
    "wall": 0.05,
    "tires": 0.15,
    "pit": 0.05,
    "flat": 0.20,
}
COURSES = tuple(name for name in WEIGHTS if name != "flat")
# 每列的（反向、左右镜像、起点到入口的距离）。第 5 列使用另一组随机种子。
VARIANTS = (
    (False, False, 1.1),
    (False, True, 0.8),
    (True, False, 1.1),
    (True, True, 1.4),
    (False, False, 1.4),
)


def dimensions(name: str, level: int, rng: np.random.Generator) -> dict:
    """L0–L7 逐步加难，L8 标称，L9 按 ±5% 采样。关联尺寸共用比例。"""
    if not isinstance(level, (int, np.integer)) or not 0 <= level < LEVELS:
        raise ValueError("level 应为 0 到 9 的整数")
    i = min(level, 8)
    t = i / 8

    def scale():
        return rng.uniform(0.95, 1.05) if level == 9 else 1.0

    def ramp(easy, standard):
        """从 L0 入门尺寸线性增加到 L8 比赛尺寸，L9 再随机缩放。"""
        return ((1 - t) * easy + t * standard) * scale()

    if name == "stones":
        # 桩和平台始终高 10 cm。先分左右，再开同侧前后缝，最后与两端平台分离。
        k = scale()  # L9 只随机缩放水平尺寸
        return {
            "height": 0.10,
            "platform": 0.80 * k,
            "length": 3.50 * k,
            "side": (40, 36, 36, 34, 32, 30, 26, 23, 20)[i] / 100 * k,
            "gap": (0, 0, 4, 10, 16, 22, 28, 34, 40)[i] / 100 * k,
            "end_fraction": max(i - 3, 0) / 5,  # L4–L8 逐步打开首尾净距
        }
    if name == "gap":
        # 先连通平台练上下台阶和转弯，再开沟。L2 起坡长与比赛相同。
        rise = (2, 3, 4, 6, 8, 10, 12, 12, 12)[i] / 100
        # 太缓时坡脚法线与水平地面难区分。L9 仍按原顺序独立采样尺寸。
        angle = max(6.0, math.degrees(math.atan(rise / 0.12 * math.tan(math.radians(20)))))
        return {
            "rise": rise * scale(),
            "gap": (0, 0, 4, 8, 12, 16, 20, 28, 36)[i] / 100 * scale(),
            "angle": angle * scale(),
            "width": 0.80 * scale(),
            "tread": 0.32 * scale(),
        }
    if name == "bridge":
        # 先在宽桥上练上下桥，再逐级收窄。表中宽度和高度为厘米。
        return {
            "length": 3.00 * scale(),
            "width": (65, 65, 60, 55, 55, 50, 50, 45, 40)[i] / 100 * scale(),
            "height": (1, 2.5, 4, 5.5, 7, 7, 10, 10, 10)[i] / 100 * scale(),
        }
    if name == "wall":
        return {"thickness": 0.08 * scale(), "width": 0.80 * scale(), "height": ramp(0.02, 0.30)}
    if name == "tires":
        return {
            "outer": 0.55 * scale(),
            "inner": (0.17 + 0.16 * t) * scale(),
            "height": ramp(0.02, 0.165),
        }
    if name == "pit":
        # 低围栏配合较小的填料起伏，保证填料顶面比围栏低 5 mm 以上。
        return {"width": 1.00 * scale(), "rail": ramp(0.02, 0.15), "roughness": 0.002 + 0.038 * t}
    if name == "flat":
        return {}
    raise ValueError(f"未知地形 {name}，可选 {tuple(WEIGHTS)}")
