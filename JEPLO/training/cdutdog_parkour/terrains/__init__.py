"""CDUT Dog 六项比赛地形，单块预览只依赖 NumPy、SciPy、trimesh 和 rtree。"""

from .terrain_cfg import COURSES, LEVELS, SIZE, VARIANTS, WEIGHTS
from .terrain_info import TerrainInfo
from .terrains import make_terrain, make_terrain_cfg

__all__ = [
    "COURSES",
    "LEVELS",
    "SIZE",
    "VARIANTS",
    "WEIGHTS",
    "TerrainInfo",
    "make_terrain",
    "make_terrain_cfg",
]
