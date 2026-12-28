"""复用训练地形。原始三角网格给显示和雷达，物理引擎需要单独处理非凸部分。"""

from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from cdutdog_parkour.terrains import COURSES, VARIANTS, make_terrain
from cdutdog_parkour.terrains.terrain_cfg import FLAT_SIZE
from config import DT, XML


def generate(name, level, variant, seed):
    if name == "flat":
        return make_terrain("flat", 0, size=FLAT_SIZE)
    if name == "robocon":
        from robocon import generate_arena

        return generate_arena(seed)
    reverse, mirror, distance = VARIANTS[variant]
    column = COURSES.index(name) * len(VARIANTS) + variant
    # 一整块平地贯穿障碍前后。保留原航点和入口距离，只扩大物理、雷达和显示共用的地面。
    return make_terrain(
        name, level, seed=[seed, level, column], reverse=reverse, mirror=mirror, distance=distance, size=FLAT_SIZE
    )


def numbers(values):
    return " ".join(map(str, np.ravel(values)))


def add_tire(asset, body, tire):
    # MuJoCo 会把整只轮胎的网格取凸包。将相邻两个截面拼成一瓣，再绕轴复制。
    center = tire.bounds.mean(0)
    if asset.find("mesh[@name='wedge']") is None:
        points = tire.vertices - center
        angle = np.arctan2(points[:, 1], points[:, 0])
        wedge = points[(angle >= -1e-7) & (angle <= np.pi / 20 + 1e-7)]
        if len(wedge) != 16:
            raise ValueError("轮胎截面已变化，请检查分瓣")
        # 两瓣交界处重叠约 0.01 mm，避免浮点舍入造成的射线裂缝。
        side = np.where(wedge[:, 1] < 1e-7, -1, 1)
        wedge[:, :2] += side[:, None] * 2e-5 * np.c_[-wedge[:, 1], wedge[:, 0]]
        ET.SubElement(asset, "mesh", name="wedge", vertex=numbers(wedge))
    for i in range(40):
        ET.SubElement(
            body, "geom", type="mesh", mesh="wedge", pos=numbers(center), euler=f"0 0 {i * np.pi / 20}"
        )


def add_fill(asset, body, mesh):
    # L 形填料由三个方块组成，镜像后按顶点实际坐标识别空出的象限。
    lo, hi = mesh.bounds
    z = mesh.vertices[:, 2]
    ix, iy = np.rint((mesh.vertices[:, :2] - lo[:2]) / mesh.extents[:2] * 40).astype(int).T
    surface = np.full((41, 41), np.nan)
    surface[iy, ix] = z
    half = mesh.extents[0] / 4
    fields = {}
    for i in (0, 20):
        for j in (0, 20):
            tile = surface[j : j + 21, i : i + 21]
            if np.isnan(tile).any():
                continue
            name = f"fill_{i}_{j}"
            pos = [lo[0] + (1 + i / 10) * half, lo[1] + (1 + j / 10) * half, 0]
            ET.SubElement(
                asset, "hfield", name=name, nrow="21", ncol="21", size=numbers([half, half, hi[2], 0.01])
            )
            ET.SubElement(body, "geom", type="hfield", hfield=name, pos=numbers(pos))
            fields[name] = tile / hi[2]
    if len(fields) != 3:
        raise ValueError("砖木坑高度场不完整")
    return fields



def is_inverted_mount(sensor_cfg) -> bool:
    """根据 env.yaml 中雷达外参四元数判断是否为倒装 14° 支架（雷达局部 +Z 轴朝下）。"""
    if not sensor_cfg:
        return False
    w, x, y, z = sensor_cfg["rot"]
    return (1.0 - 2.0 * (x * x + y * y)) < 0.0


_INVERTED14_BODIES_XML = """<root>
  <body name="mid360_head_struct">
    <inertial pos="0.24 0 0.096" quat="1 0 0 0" mass="0.095" diaginertia="0.00010 0.00028 0.00026"/>
    <geom name="mid360_head_struct_pad_visual" pos="0.146 0 0.085" quat="1 0 0 0" type="box" size="0.028 0.036 0.003" contype="0" conaffinity="0" group="1" rgba="0.18 0.23 0.30 1" density="0"/>
    <geom name="mid360_head_struct_neck_visual" pos="0.200 0 0.097" quat="0.993956 0 -0.109778 0" type="box" size="0.046 0.034 0.003" contype="0" conaffinity="0" group="1" rgba="0.18 0.23 0.30 1" density="0"/>
    <geom name="mid360_head_struct_plate_visual" pos="0.2911 0 0.1030" quat="0.992546 0 0.121869 0" type="box" size="0.042 0.0355 0.003" contype="0" conaffinity="0" group="1" rgba="0.18 0.23 0.30 1" density="0"/>
    <geom name="mid360_head_struct_eyebrow_visual" pos="0.3299 0 0.0892" quat="0.992546 0 0.121869 0" type="box" size="0.0035 0.036 0.006" contype="0" conaffinity="0" group="1" rgba="0.10 0.72 0.92 1" density="0"/>
    <geom name="mid360_head_struct_pad_collision" pos="0.146 0 0.085" quat="1 0 0 0" type="box" size="0.028 0.036 0.003" rgba="0.18 0.23 0.30 1"/>
    <geom name="mid360_head_struct_neck_collision" pos="0.200 0 0.097" quat="0.993956 0 -0.109778 0" type="box" size="0.046 0.034 0.003" rgba="0.18 0.23 0.30 1"/>
    <geom name="mid360_head_struct_plate_collision" pos="0.2911 0 0.1030" quat="0.992546 0 0.121869 0" type="box" size="0.042 0.0355 0.003" rgba="0.18 0.23 0.30 1"/>
    <geom name="mid360_head_struct_eyebrow_collision" pos="0.3299 0 0.0892" quat="0.992546 0 0.121869 0" type="box" size="0.0035 0.036 0.006" rgba="0.10 0.72 0.92 1"/>
  </body>
  <body name="lidar_link" pos="0.275 0 0.055" quat="0.0 0.99254615 0.0 -0.12186934">
    <inertial pos="-0.000225184 2.01767e-06 -0.0249714" quat="0.497073 0.503372 0.503125 0.496387" mass="0.27" diaginertia="0.000135959 0.00013485 0.00012583"/>
    <geom name="mid360_sensor_visual" pos="-0.00509183 0 -0.0267692" quat="0.965926 0 -0.258819 0" type="mesh" contype="0" conaffinity="0" group="1" rgba="0.73 0.76 0.79 1" density="0" mesh="mid360_sensor"/>
    <geom name="mid360_sensor_collision" size="0.0364 0.03245 0.0301" pos="-0.00393 0 -0.01695" type="box" rgba="0.73 0.76 0.79 1"/>
  </body>
</root>"""


def load_robot_xml(sensor_cfg=None):
    """读取基础 XML；若模型为倒装 14° 版本，则在内存中精确切换为对应的头部支架与雷达碰撞体。"""
    root = ET.parse(XML).getroot()
    if is_inverted_mount(sensor_cfg):
        base = root.find("worldbody/body[@name='base_link']")
        for old_name in ("mid360_head_struct", "lidar_link"):
            elem = base.find(f"body[@name='{old_name}']")
            if elem is not None:
                base.remove(elem)
        for new_body in ET.fromstring(_INVERTED14_BODIES_XML):
            base.append(new_body)
    return root


def build_model(parts, sensor_cfg=None):
    root = load_robot_xml(sensor_cfg)
    root.find("compiler").set("meshdir", str(XML.parent / "meshes/visual"))
    asset = root.find("asset")
    world = root.find("worldbody")
    # 视觉模型仅在 Viser 启动时加载一次。雷达支架的网格同时用于碰撞，必须保留。
    for mesh in list(asset):
        if mesh.get("name") != "mid360_head_struct":
            asset.remove(mesh)
    for link in world.iter("body"):
        front = link.get("name").startswith(("fl_", "fr_"))
        for geom in list(link.findall("geom")):
            if geom.get("group") == "1":
                link.remove(geom)
            else:
                geom.set("group", "0" if front else "1")
                geom.set("conaffinity", "2")  # 只与地形碰撞，关闭自碰撞
                geom.set("friction", "0.90 0.005 0.0001")

    ground = ET.SubElement(world, "body", name="terrain")
    fields = {}
    for name, mesh in parts.items():
        if name.startswith("tire_"):
            add_tire(asset, ground, mesh)
        elif name in ("fill", "pit_fill"):
            fields.update(add_fill(asset, ground, mesh))
        elif name in ("ramp", "divider", "gap_ramp", "pit_divider"):
            ET.SubElement(asset, "mesh", name=name, vertex=numbers(mesh.vertices))
            ET.SubElement(ground, "geom", type="mesh", mesh=name, name=name)
        elif name.startswith("slalom_post_"):
            ext = mesh.extents
            ET.SubElement(
                ground,
                "geom",
                type="cylinder",
                name=name,
                pos=numbers(mesh.bounds.mean(0)),
                size=f"{ext[0] / 2} {ext[2] / 2}",
            )
        else:
            ET.SubElement(
                ground,
                "geom",
                type="box",
                name=name,
                pos=numbers(mesh.bounds.mean(0)),
                size=numbers(mesh.extents / 2),
            )
    for geom in ground:
        geom.attrib.update(group="2", contype="2", conaffinity="1", friction="0.95 0.005 0.0001")

    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    for name, values in fields.items():
        model.hfield(name).data[:] = values
    model.opt.timestep = DT
    model.opt.iterations = 18
    model.dof_armature[6:] = np.tile([0.0015, 0.0015, 0.016], 4)
    return model
