"""静态判定区域。实际触地和重置由任务环境处理。"""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class TerrainInfo:
    """坐标相对地块中心，X 朝前、Y 朝左。加上 terrain_origins 即世界坐标。"""

    name: str
    level: int
    params: dict
    # 路线由入口、可选的直角拐点、出口组成。边界沿行进方向的法线展开。
    route: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))
    width: float = 0
    section: str = "full"
    # 矩形 [xmin, ymin, xmax, ymax]。L 形使用两个矩形的并集，保留内凹禁区。
    valid_regions: dict = field(default_factory=dict)
    # 标记真实顶面高度。判定踩中还需检查接触法线和足底接触点。
    top_z: dict = field(default_factory=dict)
    required_steps: tuple = ()
    goals: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    reverse: bool = False
    mirror: bool = False

    @property
    def spawn(self):
        return self.goals[0]

    def _gate(self, center, direction):
        normal = np.array([-direction[1], direction[0]]) / np.linalg.norm(direction)
        return center + np.array([[-0.5], [0.5]]) * self.width * normal

    @property
    def entrance(self):
        return self._gate(self.route[0], self.route[1] - self.route[0])

    @property
    def exit(self):
        return self._gate(self.route[-1], self.route[-1] - self.route[-2])

    def contains(self, xy, region=None):
        """查询平面范围，支持 (..., 2) 批量输入。障碍外地面在进出时仍需逐足判断。"""
        boxes = self.valid_regions
        rects = np.array([boxes[region]] if region else list(boxes.values()))
        points = np.asarray(xy)[..., None, :]
        inside = (points >= rects[:, :2] - 1e-7) & (points <= rects[:, 2:] + 1e-7)
        return inside.all(axis=-1).any(axis=-1)

    def forbidden_ground(self, xy):
        """只对越障中的地面接触点调用。上桥前、下桥后的正常支撑由任务放行。"""
        if self.name in ("flat", "wall"):
            return np.zeros(np.shape(xy)[:-1], dtype=bool)
        if self.name in ("stones", "bridge", "gap"):
            # 桩、桥、台阶和坡道的顶面是高于地面的支撑面。
            return np.ones(np.shape(xy)[:-1], dtype=bool)
        # 轮胎孔内、胎间地面合法。砖木坑须保留 L 形。
        return ~self.contains(xy)

    def edge_mask(self, scale, size):
        """JEPLO 辅助边缘栅格。实际碰撞和落脚边界始终使用精确几何。"""
        axis = np.arange(int(size / scale) + 1) * scale - size / 2
        x, y = axis[:, None], axis[None, :]
        mask = np.zeros((len(axis), len(axis)), dtype=bool)
        if self.name == "flat":
            return mask
        if self.name == "tires":
            d = self.params["outer"]
            for cx in (-1.5 * d, -0.5 * d, 0.5 * d, 1.5 * d):
                r = np.hypot(x - cx, np.abs(y) - d / 2)
                mask |= (abs(r - d / 2) <= scale / 2) | (abs(r - self.params["inner"] / 2) <= scale / 2)
            return mask
        for x0, y0, x1, y1 in self.valid_regions.values():
            dx, dy = np.maximum(x0 - x, x - x1), np.maximum(y0 - y, y - y1)
            mask |= abs(np.maximum(dx, dy)) <= scale / 2
        return mask
