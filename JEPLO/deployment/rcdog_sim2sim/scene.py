"""Build an RCDog MJCF with the Robocon map or generated terrain lanes.

Robot kinematics, inertial tensors, collision primitives and visual meshes come
from the same URDF as Isaac training. Robocon uses the bundled field XML;
the other terrains are generated independently from the training ranges.

Geometry groups are a public contract with the ray scanner: terrain is group 0,
robot visuals are group 3, and robot collision primitives are group 4.  Robot
self collision is disabled through complementary contact masks, not by hiding
geometry from the scanner.
"""
from __future__ import annotations

import math
from pathlib import Path
import random
from typing import Any, Mapping, Sequence
import xml.etree.ElementTree as ET


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
URDF_PATH = REPOSITORY_ROOT / "training/resources/rcdog/rcdog_isaac.urdf"
ROBOCON_PATH = Path(__file__).resolve().parent / "assets/robocon2027.xml"
JOINT_NAMES = tuple(f"{leg}_{part}_joint" for part in ("hip", "thigh", "calf") for leg in ("fl", "fr", "rl", "rr"))
TERRAIN_NAMES = ("flat", "boxes", "obstacles", "grid", "stairs", "inverted_stairs", "slope", "inverted_slope", "wave", "gap")
TERRAIN_CHOICES = ("robocon", "course") + TERRAIN_NAMES
_ALIASES = {
    "box": "boxes", "rough": "grid", "mixed": "course",
    "discrete_obstacles": "obstacles", "discrete_grid": "grid",
    "pyramid_stairs": "stairs", "inverted_pyramid_stairs": "inverted_stairs",
    "pyramid_slope": "slope", "inverted_pyramid_slope": "inverted_slope",
}


def _numbers(value: str | None, default: Sequence[float]) -> list[float]:
    return [float(x) for x in value.split()] if value is not None else list(default)


def _text(values: Sequence[float]) -> str:
    return " ".join(format(0.0 if abs(float(x)) < 1e-14 else float(x), ".14g") for x in values)


def _quaternion(rpy: Sequence[float]) -> tuple[float, float, float, float]:
    """URDF fixed-axis roll/pitch/yaw to MuJoCo wxyz quaternion."""
    r, p, y = (angle / 2 for angle in rpy)
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return (cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy)


def _origin(element: ET.Element | None) -> dict[str, str]:
    if element is None:
        return {"pos": "0 0 0", "quat": "1 0 0 0"}
    return {"pos": element.get("xyz", "0 0 0"), "quat": _text(_quaternion(_numbers(element.get("rpy"), (0, 0, 0))))}


def _full_inertia(inertial: ET.Element) -> list[float]:
    """Express the URDF COM tensor in link axes, including inertial RPY."""
    source = inertial.find("inertia")
    if source is None:
        raise ValueError("URDF inertial element has no tensor")
    a = {key: float(source.attrib[key]) for key in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")}
    tensor = [[a["ixx"], a["ixy"], a["ixz"]], [a["ixy"], a["iyy"], a["iyz"]], [a["ixz"], a["iyz"], a["izz"]]]
    origin = inertial.find("origin")
    w, x, y, z = _quaternion(_numbers(origin.get("rpy") if origin is not None else None, (0, 0, 0)))
    rotation = [[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]
    rotated = [[sum(rotation[i][k] * tensor[k][l] * rotation[j][l] for k in range(3) for l in range(3)) for j in range(3)] for i in range(3)]
    return [rotated[0][0], rotated[1][1], rotated[2][2], rotated[0][1], rotated[0][2], rotated[1][2]]


def _joint_values(robot: Mapping[str, Any], key: str, default: Mapping[str, float]) -> dict[str, float]:
    names = list(robot.get("joint_names", JOINT_NAMES))
    if len(names) != 12 or set(names) != set(JOINT_NAMES):
        raise ValueError("robot.joint_names must contain each of the twelve RCDog joints exactly once")
    value = robot.get(key)
    if value is None:
        return dict(default)
    if isinstance(value, Mapping):
        return {name: float(value.get(name, default[name])) for name in JOINT_NAMES}
    if len(value) != len(names):
        raise ValueError(f"robot.{key} must have twelve entries in robot.joint_names order")
    return {name: float(item) for name, item in zip(names, value)}


class _TerrainBuilder:
    def __init__(self, world: ET.Element, asset: ET.Element, difficulty: float, seed: int, friction: float = 0.8):
        self.world, self.asset = world, asset
        self.difficulty, self.rng, self.index = difficulty, random.Random(seed), 0
        self.friction = f"{float(friction)} 0.005 0.0001"

    def _name(self, prefix: str) -> str:
        self.index += 1
        return f"terrain_{prefix}_{self.index}"

    def box(self, x0: float, x1: float, y0: float, y1: float, top: float = 0.0, bottom: float = -2.0,
            color: str = "0.48 0.52 0.53 1", yaw: float = 0.0) -> None:
        if x1 <= x0 or y1 <= y0 or top <= bottom:
            raise ValueError("Invalid terrain box bounds")
        ET.SubElement(self.world, "geom", name=self._name("box"), type="box",
                      pos=_text(((x0+x1)/2, (y0+y1)/2, (top+bottom)/2)),
                      size=_text(((x1-x0)/2, (y1-y0)/2, (top-bottom)/2)),
                      quat=_text(_quaternion((0, 0, yaw))), group="0", contype="1", conaffinity="2",
                      friction=self.friction, rgba=color)

    def strip(self, x0: float, x1: float, y0: float, y1: float, z0: float, z1: float,
              color: str = "0.45 0.58 0.52 1") -> None:
        """A closed convex wedge: unlike a single wave mesh, valleys stay open."""
        if abs(z0-z1) < 1e-10:
            self.box(x0, x1, y0, y1, z0, color=color)
            return
        bottom = -2.0
        vertices = [(x0,y0,bottom), (x1,y0,bottom), (x1,y1,bottom), (x0,y1,bottom),
                    (x0,y0,z0), (x1,y0,z1), (x1,y1,z1), (x0,y1,z0)]
        faces = [(0,2,1), (0,3,2), (4,5,6), (4,6,7), (0,1,5), (0,5,4),
                 (1,2,6), (1,6,5), (2,3,7), (2,7,6), (3,0,4), (3,4,7)]
        name = self._name("wedge")
        ET.SubElement(self.asset, "mesh", name=name, vertex=_text([v for vertex in vertices for v in vertex]),
                      face=" ".join(str(v) for face in faces for v in face))
        ET.SubElement(self.world, "geom", name=name, type="mesh", mesh=name, group="0", contype="1", conaffinity="2",
                      friction=self.friction, rgba=color)

    def lane(self, terrain: str, center_y: float, width: float = 4.0) -> dict[str, Any]:
        """Each lane has a level launch apron, a 12 m feature, and a finish apron."""
        y0, y1 = center_y-width/2, center_y+width/2
        x0, x1 = 1.5, 13.5
        d = self.difficulty
        self.box(-4, x0, y0, y1, color="0.32 0.37 0.40 1")
        self.box(x1, 17, y0, y1, color="0.32 0.37 0.40 1")
        if terrain == "flat":
            self.box(x0, x1, y0, y1)
        elif terrain == "gap":
            # There is no global ground plane beneath these gaps.  A deep floor
            # catches falls and is visible to the ray scanner at its real depth.
            gap_width = 0.1 + 0.54*d
            cursor = x0
            for center in (3.1, 5.1, 7.1, 9.1, 11.1):
                gap_start = center-gap_width/2
                self.box(cursor, gap_start, y0, y1)
                self.box(gap_start, center+gap_width/2, y0, y1, -1.0-d, bottom=-2.3,
                         color="0.18 0.22 0.25 1")
                cursor = center+gap_width/2
            self.box(cursor, x1, y0, y1)
        elif terrain in ("stairs", "inverted_stairs"):
            sign = 1 if terrain == "stairs" else -1
            height = 0.04+0.16*d
            step_width = self.rng.uniform(0.25, 0.35)
            count = 7
            ascent_start = 3.0
            descent_start = 9.0
            cuts = sorted({x0, x1, ascent_start, descent_start,
                           *(ascent_start+step_width*i for i in range(1, count+1)),
                           *(descent_start+step_width*i for i in range(1, count+1))})
            for a, b in zip(cuts[:-1], cuts[1:]):
                mid = (a+b)/2
                if mid < ascent_start:
                    level = 0
                elif mid < ascent_start+count*step_width:
                    level = min(count, 1+int((mid-ascent_start)/step_width))
                elif mid < descent_start:
                    level = count
                else:
                    level = max(0, count-1-int((mid-descent_start)/step_width))
                self.box(a, b, y0, y1, sign*level*height, color="0.60 0.53 0.43 1")
        elif terrain in ("slope", "inverted_slope"):
            # Match training rise/run range (0..0.12), with a flat crown.
            sign = 1 if terrain == "slope" else -1
            rise = sign * 0.12*d*4.0
            self.box(x0, 2.5, y0, y1)
            self.strip(2.5, 6.5, y0, y1, 0, rise)
            self.box(6.5, 8.0, y0, y1, rise)
            self.strip(8.0, 12.0, y0, y1, rise, 0)
            self.box(12.0, x1, y0, y1)
        elif terrain == "wave":
            amplitude = 0.02+0.06*d
            waves = 2.0+2.0*d
            count = 96
            def surface(x: float) -> float:
                t = (x-x0)/(x1-x0)
                # Taper endpoints to avoid artificial steps at the aprons.
                return amplitude*math.sin(2*math.pi*waves*t)*math.sin(math.pi*t)**2
            for i in range(count):
                a, b = x0+(x1-x0)*i/count, x0+(x1-x0)*(i+1)/count
                self.strip(a, b, y0, y1, surface(a), surface(b))
        elif terrain == "grid":
            cell = 0.5
            for ix in range(24):
                for iy in range(8):
                    top = self.rng.uniform(0.0, 0.2*d)
                    self.box(x0+ix*cell, x0+(ix+1)*cell, y0+iy*cell, y0+(iy+1)*cell, top,
                             color="0.43 0.52 0.59 1")
        elif terrain in ("boxes", "obstacles"):
            self.box(x0, x1, y0, y1)
            if terrain == "boxes":
                for center in (3.2, 5.9, 8.6, 11.3):
                    length = self.rng.uniform(0.8, 1.5)
                    height = 0.1+0.4*d
                    self.box(center-length/2, center+length/2, y0, y1, height, bottom=0,
                             color="0.63 0.48 0.34 1")
            else:
                for row, center in enumerate((3.5, 6.8, 10.2)):
                    # A staggered route can be driven around or climbed over.
                    for side in (-1, 1):
                        length = self.rng.uniform(0.8, 1.25)
                        cy = center_y + side*(0.9 if row != 1 else 1.15)
                        height = self.rng.uniform(0.1, 0.4)*d
                        self.box(center-length/2, center+length/2, cy-0.5, cy+0.5,
                                 max(0.005, height), bottom=0, yaw=self.rng.uniform(-math.pi/4, math.pi/4),
                                 color="0.68 0.44 0.33 1")
        else:
            raise ValueError(f"Unknown terrain {terrain!r}")
        return {"name": terrain, "terrain": terrain, "start": [0.0, center_y, 0.0],
                "finish": [15.0, center_y, 0.0], "bounds": [-4.0, 17.0, y0, y1]}


def _add_robot(world: ET.Element, asset: ET.Element, config: Mapping[str, Any], spawn: Sequence[float]) -> tuple[list[str], dict[str, float], float]:
    urdf = ET.parse(URDF_PATH).getroot()
    robot = config.get("robot", {})
    default = {name: 0.0 if "_hip_" in name else -2.11744715 if "_thigh_" in name else 1.45661824 for name in JOINT_NAMES}
    defaults = _joint_values(robot, "default_joint_positions", default)
    armature = _joint_values(robot, "armature", {name: 0.016 if "_calf_" in name else 0.0015 for name in JOINT_NAMES})
    links = {link.attrib["name"]: link for link in urdf.findall("link")}
    children: dict[str, list[ET.Element]] = {}
    for joint in urdf.findall("joint"):
        children.setdefault(joint.find("parent").attrib["link"], []).append(joint)
    materials = {material.attrib["name"]: material.find("color").attrib["rgba"] for material in urdf.findall("material") if material.find("color") is not None}
    mesh_names: dict[tuple[str, str], str] = {}
    joint_order: list[str] = []
    total_mass = 0.0

    def add_link(parent: ET.Element, name: str, joint: ET.Element | None = None) -> ET.Element:
        nonlocal total_mass
        body = ET.SubElement(parent, "body", name=name,
                             **({"pos": _text(spawn)} if joint is None else _origin(joint.find("origin"))))
        if joint is None:
            ET.SubElement(body, "freejoint", name="root")
        elif joint.get("type") != "fixed":
            if joint.get("type") not in ("revolute", "continuous"):
                raise ValueError(f"Unsupported URDF joint type: {joint.get('type')}")
            joint_name = joint.attrib["name"]
            joint_order.append(joint_name)
            limits = joint.find("limit")
            attributes = {"name": joint_name, "type": "hinge", "axis": joint.find("axis").attrib["xyz"],
                          "damping": "0", "frictionloss": "0", "armature": str(armature[joint_name])}
            if joint.get("type") == "revolute":
                attributes.update(limited="true", range=f"{limits.attrib['lower']} {limits.attrib['upper']}")
            ET.SubElement(body, "joint", **attributes)
        link = links[name]
        inertia = link.find("inertial")
        if inertia is not None:
            mass = float(inertia.find("mass").attrib["value"])
            total_mass += mass
            origin = inertia.find("origin")
            ET.SubElement(body, "inertial", mass=str(mass), pos=origin.get("xyz", "0 0 0") if origin is not None else "0 0 0",
                          fullinertia=_text(_full_inertia(inertia)))
        for kind, group in (("visual", "3"), ("collision", "4")):
            for index, item in enumerate(link.findall(kind)):
                attributes = {"name": item.get("name", f"{name}_{kind}_{index}"), "group": group, **_origin(item.find("origin"))}
                if kind == "visual":
                    attributes.update(contype="0", conaffinity="0", density="0")
                    material = item.find("material")
                    if material is not None:
                        color = material.find("color")
                        attributes["rgba"] = color.attrib["rgba"] if color is not None else materials.get(material.get("name", ""), "0.8 0.8 0.8 1")
                else:
                    attributes.update(contype="2", conaffinity="1", density="0", rgba="0.35 0.65 0.9 0.25",
                                      friction=f"{float(robot.get('friction', 0.8))} 0.005 0.0001")
                geometry = item.find("geometry")
                shape = list(geometry)[0]
                attributes["type"] = shape.tag
                if shape.tag == "mesh":
                    filename = (URDF_PATH.parent / shape.attrib["filename"]).resolve()
                    if not filename.is_file():
                        raise FileNotFoundError(f"RCDog mesh missing: {filename}")
                    scale = shape.get("scale", "1 1 1")
                    key = (str(filename), scale)
                    if key not in mesh_names:
                        mesh_name = f"robot_mesh_{len(mesh_names):03d}"
                        ET.SubElement(asset, "mesh", name=mesh_name, file=str(filename), scale=scale, inertia="shell")
                        mesh_names[key] = mesh_name
                    attributes["mesh"] = mesh_names[key]
                elif shape.tag == "box":
                    attributes["size"] = _text([value/2 for value in _numbers(shape.get("size"), ())])
                elif shape.tag == "cylinder":
                    attributes["size"] = _text((float(shape.attrib["radius"]), float(shape.attrib["length"])/2))
                elif shape.tag == "sphere":
                    attributes["size"] = shape.attrib["radius"]
                else:
                    raise ValueError(f"Unsupported URDF geometry {shape.tag}")
                ET.SubElement(body, "geom", **attributes)
        for child_joint in children.get(name, []):
            add_link(body, child_joint.find("child").attrib["link"], child_joint)
        return body

    base = add_link(world, "base_link")
    sensor = config.get("sensor", {})
    ET.SubElement(base, "site", name="odin1", pos=_text(sensor.get("position", (0.1993, 0.0055, 0.1135))),
                  quat=_text(sensor.get("quaternion", (1, 0, 0, 0))), size="0.012", rgba="0.1 0.9 0.8 1", group="3")
    return joint_order, defaults, total_mass


def build_scene(output_path: str | Path, terrain: str = "robocon", difficulty: float = 0.25,
                seed: int = 0, config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Write a self-contained MJCF referencing training meshes by absolute path.

    ``config`` accepts normalized ``robot``, ``simulation`` and ``sensor``
    sections from the model manifest.  Robot vectors are interpreted in
    ``robot.joint_names`` order.  Checkpoint ``position`` values are base poses
    ready for reset, while lane ``start``/``finish`` values describe the ground.
    The generated ``home`` keyframe contains the exact configured standing pose.
    """
    config = config or {}
    terrain = terrain.lower().removeprefix("parkour_")
    terrain = _ALIASES.get(terrain, terrain)
    if terrain not in TERRAIN_CHOICES:
        raise ValueError(f"terrain must be one of {', '.join(TERRAIN_CHOICES)}")
    if not math.isfinite(difficulty) or not 0.0 <= difficulty <= 1.0:
        raise ValueError("difficulty must be between 0 and 1")
    output_path = Path(output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    root = ET.Element("mujoco", model="rcdog_sim2sim")
    ET.SubElement(root, "compiler", angle="radian", autolimits="true", inertiafromgeom="false", fusestatic="false")
    ET.SubElement(root, "option", timestep=str(float(config.get("simulation", {}).get("dt", 0.005))),
                  gravity="0 0 -9.81", integrator="implicitfast", solver="Newton", iterations="8")
    ET.SubElement(root, "size", nconmax="400", njmax="2000")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", azimuth="135", elevation="-25", offwidth="1280", offheight="720")
    ET.SubElement(visual, "quality", shadowsize="2048")
    ET.SubElement(visual, "map", znear="0.01", zfar="120", fogstart="40", fogend="100")
    asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "texture", name="sky", type="skybox", builtin="gradient", rgb1="0.20 0.29 0.38", rgb2="0.65 0.75 0.82", width="512", height="3072")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", name="sun", directional="true", pos="0 0 10", dir="-0.5 -0.3 -1", castshadow="true", diffuse="0.8 0.8 0.8")
    builder = _TerrainBuilder(world, asset, float(difficulty), int(seed), config.get("robot", {}).get("friction", 0.8))
    if terrain == "robocon":
        field = ET.parse(ROBOCON_PATH).getroot()
        root.insert(1, field.find("default"))
        for item in field.find("asset"):
            if item.tag != "texture" or item.get("type") != "skybox":
                asset.append(item)
        for item in field.find("worldbody"):
            if item.tag != "light":
                world.append(item)
        for geom in world.iter("geom"):
            # Match the existing robot contact masks and terrain-only ray scan.
            collides = geom.get("contype", "1") != "0" or geom.get("conaffinity", "1") != "0"
            geom.set("group", "0" if collides else "1")
            if collides:
                geom.set("contype", "1")
                geom.set("conaffinity", "2")
        lanes = [{"name": "robocon_start", "terrain": "robocon", "start": [0.0, 0.0, 0.0],
                  "bounds": [-7.0, 7.0, -3.0, 3.0]}]
    elif terrain == "course":
        # Keep the first, level lane at the origin for initial integration.
        lanes = [builder.lane(name, float(((index+1)//2)*4*(1 if index % 2 else -1)) if index else 0.0)
                 for index, name in enumerate(TERRAIN_NAMES)]
    else:
        lanes = [builder.lane(terrain, 0.0)]
    height = float(config.get("robot", {}).get("initial_base_height", 0.37))
    spawn = [0.0, 0.0, height]
    joint_order, defaults, total_mass = _add_robot(world, asset, config, spawn)
    actuator = ET.SubElement(root, "actuator")
    limits = _joint_values(config.get("robot", {}), "effort_limits", {name: 61.0 if "_calf_" in name else 19.94 for name in JOINT_NAMES})
    configured_names = list(config.get("robot", {}).get("joint_names", JOINT_NAMES))
    for name in configured_names:
        limit = limits[name]
        if limit <= 0:
            raise ValueError(f"Effort limit for {name} must be positive")
        ET.SubElement(actuator, "motor", name=name, joint=name, gear="1", ctrllimited="true", ctrlrange=_text((-limit, limit)))
    keyframes = ET.SubElement(root, "keyframe")
    ET.SubElement(keyframes, "key", name="home", qpos=_text([*spawn, 1, 0, 0, 0, *(defaults[name] for name in joint_order)]))
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(output_path, encoding="utf-8", xml_declaration=True)
    checkpoints = [{"name": lane["name"], "terrain": lane["terrain"],
                    "position": [lane["start"][0], lane["start"][1], height], "quaternion": [1.0, 0.0, 0.0, 0.0]}
                   for lane in lanes]
    return {"xml_path": str(output_path), "urdf_path": str(URDF_PATH), "terrain": terrain,
            "difficulty": float(difficulty), "seed": int(seed), "spawn_position": spawn,
            "spawn_quaternion": [1.0, 0.0, 0.0, 0.0], "spawn_joint_positions": defaults,
            "joint_names": configured_names, "joint_tree_order": joint_order,
            "lidar_site": "odin1", "robot_mass": total_mass, "lanes": lanes, "checkpoints": checkpoints,
            "terrain_geom_group": 0, "robot_visual_geom_group": 3, "robot_collision_geom_group": 4}
