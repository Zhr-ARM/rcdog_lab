"""MID-360 的安装、扫描和深度图参数。长度单位为米，角度单位为度。

提供两套已验证构型：
- Mid360Cfg（默认主力）：额鼻斜肩倒装 14°（optb_v4），匹配 cdut_dog_mid360_inverted14.urdf；
- Mid360Upright30Cfg（原装支架方案 A）：原装额头正装 30°，匹配 cdut_dog_mid360_upright30.urdf。
"""

from isaaclab.sensors import RayCasterCfg
from isaaclab.utils import configclass

from go2_parkour.sensor.lidar_pattern import RaySphericalSlicePatternCfg

from ..assets import BASE_LINK
from .mid360_raycaster import Mid360RayCaster


@configclass
class Mid360Cfg(RayCasterCfg):
    """默认主力构型：额鼻斜肩倒装 14°（optb_v4），每秒采集 50 次点云，输出 10 张深度图。"""

    class_type: type = Mid360RayCaster
    prim_path: str = f"/World/envs/env_.*/Robot/{BASE_LINK}"
    mesh_prim_paths: list[str] = ["/World/ground"]
    ray_alignment: str = "base"
    update_period: float = 0.02
    max_distance: float = 2.0

    # 与 cdut_dog_mid360_inverted14.urdf 的 lidar_joint 一致：额鼻斜肩位，光心在机身中线，倒装后仰 14°。
    # 从雷达系转到机身系：Ry(+14°) @ Rx(180°)，四元数顺序为 wxyz。
    offset = RayCasterCfg.OffsetCfg(
        pos=(0.275, 0.0, 0.055),
        rot=(0.0, 0.99254615164, 0.0, -0.12186934340),
    )
    # 刚性支架装配与标定误差收紧至 ±8 mm，避免淹没独木桥/梅花桩厘米级落脚精度。
    mount_range: tuple[float, float] = (-0.008, 0.008)
    drift_range: tuple[float, float] = (0.0, 0.0)  # 关闭 Isaac Lab 的世界坐标漂移

    # 倒装后天然左右对称，原生行=由远到近(-7°→+52°)、列=左右(-60°→+60°)，视窗内 0 前腿自遮挡。
    pattern_cfg = RaySphericalSlicePatternCfg(
        horizontal_fov_deg=(-60.0, 60.0), horizontal_num_rays=60,
        vertical_fov_deg=(-7.0, 52.0), vertical_num_rays=25,
    )
    noise_std: float = 0.005
    bottom_dropout_fraction: float = 0.0  # mid360.npy 已含真实近地稀疏分布，关闭原公式对最底行的强制抹黑
    occlusion_range: tuple[float, float] = (0.0, 0.20)  # 适度 Perlin 丢点（覆盖黑色轮胎弱反光）

    num_stacked: int = 7  # 每张图汇总最近 7 次扫描（140 ms，保持高填充率且显著降低运动拖影）
    update_freq: int = 5  # 每 5 个控制步生成一张图（10 Hz）
    num_depth_stack: int = 2  # 策略使用的历史图像数
    depth_delay: int = 0  # 不叠加整帧 100 ms 延迟，改由步级延迟队列精确模拟真机耗时
    delay_steps_range: tuple[int, int] = (1, 3)  # 每回合随机采样 1–3 个控制步（20–60 ms）流水线延迟


@configclass
class Mid360Upright30Cfg(Mid360Cfg):
    """原装额头支架方案 A：正装前倾下俯 30°（orig30），匹配 cdut_dog_mid360_upright30.urdf。"""

    max_distance: float = 2.5

    # 从雷达系转到机身系：Ry(+30°)，四元数顺序为 wxyz。
    offset = RayCasterCfg.OffsetCfg(
        pos=(0.22504, 0.0, 0.11098),
        rot=(0.9659258262890683, 0.0, 0.25881904510252074, 0.0),
    )

    # 去天空裁剪 (-7°~+32°)，地面近端盲区约 0.82 m，搭配 2.5 m 量程获得 1.67 m 地面纵深与 1.56°/行垂直分辨率。
    pattern_cfg = RaySphericalSlicePatternCfg(
        horizontal_fov_deg=(-60.0, 60.0), horizontal_num_rays=60,
        vertical_fov_deg=(-7.0, 32.0), vertical_num_rays=25,
    )
