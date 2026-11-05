"""RCDog terrain meshes, built in memory without generic terrain presets.

Meshes use tile-local coordinates. Waypoint XY is centred on the tile and
waypoint Z is stored in integer vertical_scale units for ParkourTerrainGenerator.
Every surface patch appears once, with exposed walls between different heights.
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import trimesh


def _level(difficulty, values):
    """Select one of the explicit L0..L5 dimensions used by curriculum rows."""
    return values[int(round(difficulty * (len(values) - 1)))]


def _surface_mesh(xs, ys, heights, base_depth=0.05):
    """Build a closed surface from X-linear cells; heights has shape (nx, ny, 2).

    The final dimension gives the left and right height of each cell. Constant
    pairs form blocks; different endpoints form ramps. Only the higher cell
    emits a shared vertical wall, so no ground plane lies under raised patches.
    """
    xs, ys, heights = np.asarray(xs), np.asarray(ys), np.asarray(heights)
    vertices, faces, vertex_indices = [], [], {}

    def polygon(points):
        indices = []
        for point in points:
            key = tuple(float(value) for value in point)
            if key not in vertex_indices:
                vertex_indices[key] = len(vertices)
                vertices.append(key)
            index = vertex_indices[key]
            if not indices or index != indices[-1]:
                indices.append(index)
        if len(indices) > 1 and indices[0] == indices[-1]:
            indices.pop()
        for k in range(1, len(indices) - 1):
            triangle = [indices[0], indices[k], indices[k + 1]]
            if len(set(triangle)) == 3:
                faces.append(triangle)

    nx, ny = heights.shape[:2]
    for i, (x0, x1) in enumerate(zip(xs[:-1], xs[1:])):
        for j, (y0, y1) in enumerate(zip(ys[:-1], ys[1:])):
            h0, h1 = heights[i, j]
            polygon([(x0, y0, h0), (x1, y0, h1), (x1, y1, h1), (x0, y1, h0)])
            polygon([(x0, y1, -base_depth), (x1, y1, -base_depth),
                     (x1, y0, -base_depth), (x0, y0, -base_depth)])
            left = heights[i - 1, j, 1] if i else -base_depth
            right = heights[i + 1, j, 0] if i + 1 < nx else -base_depth
            if h0 > left:
                polygon([(x0, y1, left), (x0, y0, left), (x0, y0, h0), (x0, y1, h0)])
            if h1 > right:
                polygon([(x1, y0, right), (x1, y1, right), (x1, y1, h1), (x1, y0, h1)])
            lower = heights[i, j - 1] if j else (-base_depth, -base_depth)
            upper = heights[i, j + 1] if j + 1 < ny else (-base_depth, -base_depth)
            if h0 > lower[0] or h1 > lower[1]:
                polygon([(x0, y0, lower[0]), (x1, y0, lower[1]),
                         (x1, y0, h1), (x0, y0, h0)])
            if h0 > upper[0] or h1 > upper[1]:
                polygon([(x1, y1, upper[1]), (x0, y1, upper[0]),
                         (x0, y1, h0), (x1, y1, h1)])
    return trimesh.Trimesh(vertices=np.asarray(vertices), faces=np.asarray(faces), process=True)


def _route(cfg, obstacle_length):
    size_x, size_y = cfg.size
    route_start = (size_x - cfg.approach_length - obstacle_length - cfg.departure_length) / 2
    obstacle_start = route_start + cfg.approach_length
    obstacle_end = obstacle_start + obstacle_length
    return route_start, obstacle_start, obstacle_end, obstacle_end + cfg.departure_length, size_y / 2


def _profile_mesh(cfg, xs, profile, route_width=None):
    """Raise one central corridor; everything beside it remains at ground level."""
    center_y = cfg.size[1] / 2
    width = cfg.route_width if route_width is None else route_width
    ys = [0.0, center_y - width / 2, center_y + width / 2, cfg.size[1]]
    heights = np.zeros((len(xs) - 1, 3, 2))
    heights[:, 1] = profile
    return _surface_mesh(xs, ys, heights)


def _profile_heights(x, xs, profile):
    x = np.asarray(x, dtype=float)
    indices = np.clip(np.searchsorted(xs, x, side="right") - 1, 0, len(profile) - 1)
    profile = np.asarray(profile)
    fraction = (x - np.asarray(xs)[indices]) / (np.asarray(xs)[indices + 1] - np.asarray(xs)[indices])
    return profile[indices, 0] + fraction * (profile[indices, 1] - profile[indices, 0])


def _metadata(cfg, goals, heights, edge_mask=None):
    size_x, size_y = cfg.size
    shape = (int(size_x / cfg.horizontal_scale) + 1, int(size_y / cfg.horizontal_scale) + 1)
    if edge_mask is None:
        edge_mask = np.zeros(shape, dtype=bool)
    return (
        goals - np.array([size_x / 2, size_y / 2]),
        np.rint(heights / cfg.vertical_scale).astype(np.int16),
        edge_mask,
        np.zeros(shape, dtype=bool),
        np.zeros(len(goals), dtype=float),
    )


def _profile_terrain(cfg, xs, profile, goal_x, route_width=None):
    goals = np.column_stack((goal_x, np.full(len(goal_x), cfg.size[1] / 2)))
    goal_heights = _profile_heights(goal_x, xs, profile)
    origin = np.array([cfg.size[0] / 2, cfg.size[1] / 2,
                       float(_profile_heights(cfg.size[0] / 2, xs, profile))])
    # Mark actual retaining walls and risers, while leaving continuous slopes clear.
    shape = (int(cfg.size[0] / cfg.horizontal_scale) + 1,
             int(cfg.size[1] / cfg.horizontal_scale) + 1)
    edge_mask = np.zeros(shape, dtype=bool)
    rx = np.arange(shape[0]) * cfg.horizontal_scale
    ry = np.arange(shape[1]) * cfg.horizontal_scale
    rx[-1], ry[-1] = cfg.size
    width = cfg.route_width if route_width is None else route_width
    y0, y1 = cfg.size[1] / 2 - width / 2, cfg.size[1] / 2 + width / 2
    raised = _profile_heights(rx, xs, profile) > 0
    edge_mask[raised, np.argmin(abs(ry - y0))] = True
    edge_mask[raised, np.argmin(abs(ry - y1))] = True
    for i in range(1, len(xs) - 1):
        if profile[i - 1][1] != profile[i][0]:
            edge_mask[np.argmin(abs(rx - xs[i])), (ry >= y0) & (ry <= y1)] = True
    return [_profile_mesh(cfg, xs, profile, width)], origin, *_metadata(cfg, goals, goal_heights, edge_mask)


def robocon_flat_terrain(difficulty, cfg, num_goals):
    size_x, size_y = cfg.size
    margin = max(cfg.border_width, 0.6)
    goals = np.column_stack((np.linspace(margin, size_x - margin, num_goals), np.full(num_goals, size_y / 2)))
    mesh = _surface_mesh([0.0, size_x], [0.0, size_y], np.zeros((1, 1, 2)))
    return [mesh], np.array([size_x / 2, size_y / 2, 0.0]), *_metadata(cfg, goals, np.zeros(num_goals))


def ramp_profile(difficulty, cfg):
    angle = _level(difficulty, cfg.slope_angles_deg)
    height = cfg.ramp_run * math.tan(math.radians(angle))
    route_start, start, end, route_end, center_y = _route(cfg, cfg.ramp_run)
    return {
        "size_x": cfg.size[0], "size_y": cfg.size[1],
        "route_start_x": route_start, "ramp_start_x": start,
        "ramp_end_x": end, "route_end_x": route_end, "route_center_y": center_y,
        "ramp_width": cfg.route_width, "ramp_run": cfg.ramp_run,
        "slope_angle_deg": angle, "height": height,
        "start_height": height if cfg.descending else 0.0,
        "end_height": 0.0 if cfg.descending else height,
        "descending": cfg.descending,
    }


def _ramp_height(x, profile):
    fraction = np.clip((np.asarray(x) - profile["ramp_start_x"]) / profile["ramp_run"], 0, 1)
    return profile["start_height"] + fraction * (profile["end_height"] - profile["start_height"])


def ramp_surface_height(x, y, difficulty, cfg):
    p = ramp_profile(difficulty, cfg)
    x, y = np.broadcast_arrays(np.asarray(x), np.asarray(y))
    on_route = ((x >= p["route_start_x"]) & (x <= p["route_end_x"])
                & (abs(y - p["route_center_y"]) <= cfg.route_width / 2))
    return np.where(on_route, _ramp_height(x, p), 0.0)


def robocon_ramp_terrain(difficulty, cfg, num_goals):
    p = ramp_profile(difficulty, cfg)
    xs = [0.0, p["route_start_x"], p["ramp_start_x"], p["ramp_end_x"], p["route_end_x"], cfg.size[0]]
    low, high = p["start_height"], p["end_height"]
    profile = [(0, 0), (low, low), (low, high), (high, high), (0, 0)]
    # Keep explicit targets on the short ramp instead of skipping it between targets.
    n_slope = max(1, num_goals // 3)
    n_before = (num_goals - n_slope + 1) // 2
    n_after = num_goals - n_slope - n_before
    goal_x = np.concatenate((
        np.linspace(p["route_start_x"] + 0.6, p["ramp_start_x"] - 0.2, n_before),
        np.linspace(p["ramp_start_x"] + cfg.ramp_run / 3,
                    p["ramp_end_x"] - cfg.ramp_run / 3, n_slope),
        np.linspace(p["ramp_end_x"] + 0.2, p["route_end_x"] - 0.6, n_after),
    ))
    return _profile_terrain(cfg, xs, profile, goal_x)


def robocon_gravel_terrain(difficulty, cfg, num_goals):
    """A static patch of square blocks with independently sampled top heights."""
    route_start, start, end, route_end, center_y = _route(cfg, cfg.patch_length)
    nx = round(cfg.patch_length / cfg.cell_size)
    ny = round(cfg.route_width / cfg.cell_size)
    xs = np.concatenate(([0.0, route_start], np.linspace(start, end, nx + 1), [route_end, cfg.size[0]]))
    ys = np.concatenate(([0.0], np.linspace(center_y - cfg.route_width / 2,
                                          center_y + cfg.route_width / 2, ny + 1), [cfg.size[1]]))
    heights = np.zeros((len(xs) - 1, len(ys) - 1))
    rng = np.random.default_rng(cfg.seed)
    low, high = _level(difficulty, cfg.top_height_ranges)
    heights[2:2 + nx, 1:1 + ny] = rng.uniform(low, high, (nx, ny))
    mesh = _surface_mesh(xs, ys, np.repeat(heights[:, :, None], 2, axis=2))
    goal_x = np.concatenate(([route_start + 0.6, start - 0.2],
                             np.linspace(start + 0.3, end - 0.3, num_goals - 5),
                             [end + 0.2, end + 0.7, route_end - 0.6]))
    goals = np.column_stack((goal_x, np.full(num_goals, center_y)))
    ix = np.searchsorted(xs, goal_x, side="right") - 1
    iy = np.searchsorted(ys, center_y, side="right") - 1
    origin_ix = np.searchsorted(xs, cfg.size[0] / 2, side="right") - 1
    origin = np.array([cfg.size[0] / 2, center_y, heights[origin_ix, iy]])
    return [mesh], origin, *_metadata(cfg, goals, heights[ix, iy])


def robocon_stairs_terrain(difficulty, cfg, num_goals):
    """Three rises, a top platform and three descents; tread depth stays fixed."""
    height = _level(difficulty, cfg.step_heights)
    tread = cfg.tread_depth
    obstacle_length = 5 * tread + cfg.platform_length
    route_start, start, end, route_end, _ = _route(cfg, obstacle_length)
    # Third ascent tread and the following top platform share the same height.
    widths = [tread, tread, tread, cfg.platform_length, tread, tread]
    edges = np.concatenate(([start], start + np.cumsum(widths)))
    xs = np.concatenate(([0.0, route_start], edges, [route_end, cfg.size[0]]))
    step_levels = [height, 2 * height, 3 * height, 3 * height, 2 * height, height]
    profile = [(0, 0), (0, 0), *((h, h) for h in step_levels), (0, 0), (0, 0)]
    goal_x = np.concatenate(([route_start + 0.6, start - 0.2],
                             np.linspace(start + tread / 2, end - tread / 2, num_goals - 5),
                             [end + 0.2, end + 0.7, route_end - 0.6]))
    return _profile_terrain(cfg, xs, profile, goal_x)


def robocon_blocks_terrain(difficulty, cfg, num_goals):
    """Four low transverse bars with clear landing space between bars."""
    height = _level(difficulty, cfg.block_heights)
    length = cfg.block_count * cfg.block_length + (cfg.block_count - 1) * cfg.block_spacing
    route_start, start, end, route_end, _ = _route(cfg, length)
    bar_starts = start + np.arange(cfg.block_count) * (cfg.block_length + cfg.block_spacing)
    xs = [0.0, route_start, start]
    profile = [(0, 0), (0, 0)]
    for i, bar_start in enumerate(bar_starts):
        xs.append(bar_start + cfg.block_length)
        profile.append((height, height))
        if i + 1 < cfg.block_count:
            xs.append(bar_starts[i + 1])
            profile.append((0, 0))
    xs.extend([route_end, cfg.size[0]])
    profile.extend([(0, 0), (0, 0)])
    goal_x = np.concatenate(([route_start + 0.6, start - 0.2],
                             np.linspace(bar_starts[0] + cfg.block_length / 2,
                                         bar_starts[-1] + cfg.block_length / 2, num_goals - 4),
                             [end + 0.7, route_end - 0.6]))
    return _profile_terrain(cfg, xs, profile, goal_x)



def gap_combo_layout(difficulty, cfg):
    """Tile-local dimensions for the stairs, two platforms, gap and turning ramp.

    The first platform is reached by two 12 cm treads and a third rise onto its
    top. The second platform connects to a 20 degree ramp along positive Y.
    Heights are above ground, including the ground at the bottom of the gap.
    """
    gap = _level(difficulty, cfg.gap_widths)
    length, width, height = cfg.platform_length, cfg.route_width, cfg.platform_height
    ax, ay = 3.5, 3.0
    bx = ax + length + gap
    a_bounds = (ax - length / 2, ax + length / 2, ay - width / 2, ay + width / 2)
    b_bounds = (bx - length / 2, bx + length / 2, ay - width / 2, ay + width / 2)
    stair_start = a_bounds[0] - 2 * cfg.tread_depth
    stair_edges = stair_start + np.arange(3) * cfg.tread_depth
    ramp_start = b_bounds[3]
    ramp_run = height / math.tan(math.radians(cfg.slope_angle_deg))
    ramp_end = ramp_start + ramp_run
    route_start = np.array([stair_start - cfg.approach_length, ay])
    route_end = np.array([bx, ramp_end + cfg.departure_length])
    goals = np.array([
        [stair_start - 1.0, ay],
        [stair_start + 0.5 * cfg.tread_depth, ay],
        [stair_start + 1.5 * cfg.tread_depth, ay],
        [ax, ay],
        [bx, ay],
        [bx, ramp_start + ramp_run / 2],
        [bx, ramp_end + 0.5],
        [bx, route_end[1] - 0.6],
    ])
    return {
        "gap": gap, "height": height, "width": width,
        "platform_a_center": np.array([ax, ay]), "platform_b_center": np.array([bx, ay]),
        "platform_a_bounds": a_bounds, "platform_b_bounds": b_bounds,
        "gap_bounds": (a_bounds[1], b_bounds[0], a_bounds[2], a_bounds[3]),
        "stairs_bounds": (stair_start, a_bounds[0], a_bounds[2], a_bounds[3]),
        "stairs_x_edges": stair_edges, "step_heights": np.array([cfg.step_height, 2 * cfg.step_height]),
        "ramp_bounds": (b_bounds[0], b_bounds[1], ramp_start, ramp_end),
        "ramp_run": ramp_run, "route_start": route_start, "route_end": route_end,
        "goals": goals,
        "goal_heights": np.array([0.0, cfg.step_height, 2 * cfg.step_height,
                                  height, height, height / 2, 0.0, 0.0]),
    }


def robocon_gap_combo_terrain(difficulty, cfg, num_goals):
    """A real L-shaped stairs-platform-gap-platform-ramp collision surface."""
    layout = gap_combo_layout(difficulty, cfg)
    a = layout["platform_a_bounds"]
    b = layout["platform_b_bounds"]
    ramp = layout["ramp_bounds"]
    # Build along Y, then exchange the mesh axes so the ramp can turn the route.
    us = [0.0, a[2], a[3], ramp[3], cfg.size[1]]
    vs = sorted(set([0.0, *layout["stairs_x_edges"], a[1], b[0], b[1], cfg.size[0]]))
    heights = np.zeros((len(us) - 1, len(vs) - 1, 2))
    for i, (u0, u1) in enumerate(zip(us[:-1], us[1:])):
        cy = (u0 + u1) / 2
        for j, (v0, v1) in enumerate(zip(vs[:-1], vs[1:])):
            cx = (v0 + v1) / 2
            if a[2] < cy < a[3]:
                if a[0] < cx < a[1] or b[0] < cx < b[1]:
                    heights[i, j] = layout["height"]
                elif layout["stairs_x_edges"][0] < cx < a[0]:
                    step = np.searchsorted(layout["stairs_x_edges"], cx) - 1
                    heights[i, j] = layout["step_heights"][step]
            elif ramp[0] < cx < ramp[1] and ramp[2] < cy < ramp[3]:
                heights[i, j] = layout["height"] * np.array([ramp[3] - u0, ramp[3] - u1]) / layout["ramp_run"]
    mesh = _surface_mesh(us, vs, heights)
    mesh.vertices = mesh.vertices[:, [1, 0, 2]]
    mesh.faces = mesh.faces[:, [0, 2, 1]]
    origin = np.array([cfg.size[0] / 2, cfg.size[1] / 2, 0.0])
    return [mesh], origin, *_metadata(cfg, layout["goals"], layout["goal_heights"])


def robocon_wall_terrain(difficulty, cfg, num_goals):
    """One transverse wall, with open ground on both sides."""
    height = _level(difficulty, cfg.wall_heights)
    route_start, start, end, route_end, _ = _route(cfg, cfg.wall_thickness)
    xs = [0.0, route_start, start, end, route_end, cfg.size[0]]
    profile = [(0, 0), (0, 0), (height, height), (0, 0), (0, 0)]
    goal_x = np.array([route_start + 0.6, start - 0.6, start - 0.25, end + 0.25,
                       end + 0.6, end + 0.9, end + 1.2, route_end - 0.6])
    meshes, origin, *metadata = _profile_terrain(cfg, xs, profile, goal_x)
    origin[2] = 0.0
    return meshes, origin, *metadata


def robocon_bridge_terrain(difficulty, cfg, num_goals):
    """A 3 m elevated straight bridge, narrowing independently of its height."""
    width = _level(difficulty, cfg.bridge_widths)
    route_start, start, end, route_end, _ = _route(cfg, cfg.bridge_length)
    xs = [0.0, route_start, start, end, route_end, cfg.size[0]]
    profile = [(0, 0), (0, 0), (cfg.bridge_height, cfg.bridge_height), (0, 0), (0, 0)]
    goal_x = np.concatenate(([route_start + 0.6, start - 0.25],
                             np.linspace(start + 0.35, end - 0.35, num_goals - 4),
                             [end + 0.25, route_end - 0.6]))
    meshes, origin, *metadata = _profile_terrain(cfg, xs, profile, goal_x, width)
    origin[2] = 0.0
    return meshes, origin, *metadata


def stepping_stones_layout(difficulty, cfg):
    """Two staggered rows of three rigid blocks between equal end platforms."""
    gap = _level(difficulty, cfg.longitudinal_gaps)
    pitch = cfg.stone_size + gap
    cx, cy = np.array(cfg.size) / 2
    row_x = np.arange(3) * pitch - pitch
    centers = np.concatenate((
        np.column_stack((cx + row_x + pitch / 4, np.full(3, cy - 0.2))),
        np.column_stack((cx + row_x - pitch / 4, np.full(3, cy + 0.2))),
    ))
    half = _level(difficulty, cfg.stone_top_sizes) / 2
    stone_bounds = np.column_stack((centers[:, 0] - half, centers[:, 0] + half,
                                    centers[:, 1] - half, centers[:, 1] + half))
    field_bounds = np.array([stone_bounds[:, 0].min(), stone_bounds[:, 1].max(),
                             stone_bounds[:, 2].min(), stone_bounds[:, 3].max()])
    entry_end = field_bounds[0] - cfg.platform_gap
    exit_start = field_bounds[1] + cfg.platform_gap
    platform_bounds = np.array([
        [entry_end - cfg.platform_size, entry_end,
         cy - cfg.platform_size / 2, cy + cfg.platform_size / 2],
        [exit_start, exit_start + cfg.platform_size,
         cy - cfg.platform_size / 2, cy + cfg.platform_size / 2],
    ])
    obstacle_bounds = np.array([platform_bounds[0, 0], platform_bounds[1, 1],
                                platform_bounds[0, 2], platform_bounds[0, 3]])
    goal_x = np.concatenate((
        [platform_bounds[0, 0] - 0.6, platform_bounds[0, :2].mean()],
        np.linspace(field_bounds[0] + half, field_bounds[1] - half, 4),
        [platform_bounds[1, :2].mean(), platform_bounds[1, 1] + 0.8],
    ))
    goals = np.column_stack((goal_x, np.full(8, cy)))
    return {
        "stone_bounds": stone_bounds, "platform_bounds": platform_bounds,
        "obstacle_bounds": obstacle_bounds, "field_bounds": field_bounds,
        "height": cfg.stone_height, "goals": goals,
        "goal_heights": np.array([0.0, *([cfg.stone_height] * 6), 0.0]),
        "route_start": goals[0].copy(), "route_end": goals[-1].copy(),
        "origin": np.array([cx, cy, 0.0]),
    }


def robocon_stepping_stones_terrain(difficulty, cfg, num_goals):
    """A ground surface with six raised square stones and two end platforms."""
    layout = stepping_stones_layout(difficulty, cfg)
    rectangles = np.concatenate((layout["stone_bounds"], layout["platform_bounds"]))
    xs = np.unique(np.concatenate(([0.0, cfg.size[0]], rectangles[:, :2].ravel())))
    ys = np.unique(np.concatenate(([0.0, cfg.size[1]], rectangles[:, 2:].ravel())))
    mid_x, mid_y = (xs[:-1] + xs[1:]) / 2, (ys[:-1] + ys[1:]) / 2
    heights = np.zeros((len(mid_x), len(mid_y), 2))
    for x0, x1, y0, y1 in rectangles:
        on_top = ((mid_x[:, None] > x0) & (mid_x[:, None] < x1)
                  & (mid_y[None, :] > y0) & (mid_y[None, :] < y1))
        heights[on_top] = layout["height"]
    mesh = _surface_mesh(xs, ys, heights)
    return [mesh], layout["origin"], *_metadata(cfg, layout["goals"], layout["goal_heights"])


def tires_layout(difficulty, cfg):
    """Eight tangent rigid tires: two across the route and four along it."""
    height = _level(difficulty, cfg.tire_heights)
    cx, cy = np.array(cfg.size) / 2
    outer_radius, inner_radius = cfg.outer_diameter / 2, cfg.inner_diameter / 2
    pitch = cfg.outer_diameter
    column_x = cx + (np.arange(4) - 1.5) * pitch
    row_y = cy + np.array([-0.5, 0.5]) * pitch
    centers = np.array([(x, y) for x in column_x for y in row_y])
    bounds = np.array([column_x[0] - outer_radius, column_x[-1] + outer_radius,
                       row_y[0] - outer_radius, row_y[-1] + outer_radius])
    goal_x = np.concatenate(([bounds[0] - 0.8, bounds[0] - 0.25], column_x,
                             [bounds[1] + 0.25, bounds[1] + 0.8]))
    goals = np.column_stack((goal_x, np.full(8, cy)))
    return {
        "centers": centers, "bounds": bounds, "height": height,
        "outer_radius": outer_radius, "inner_radius": inner_radius,
        "goals": goals,
        "goal_heights": np.array([0.0, 0.0, *([height / 2] * 4), 0.0, 0.0]),
        "route_start": goals[0].copy(), "route_end": goals[-1].copy(),
        "origin": np.array([cx, cy, 0.0]),
    }


@lru_cache(maxsize=1)
def tire_segment_geometry():
    """Read the shared convex sector; XY is metres and Z is unit tire height.

    The sector straddles +X between -pi/64 and +pi/64. Both simulators rotate
    this same final convex mesh 64 times; curriculum changes only its height.
    """
    path = Path(__file__).resolve().parents[4] / "deployment/rcdog_sim2sim/assets/robocon2027.xml"
    mesh = ET.parse(path).getroot().find("asset/mesh[@name='rcdog_tire_segment']")
    vertices = np.fromstring(mesh.get("vertex"), sep=" ").reshape(-1, 3)
    faces = np.fromstring(mesh.get("face"), sep=" ", dtype=np.int64).reshape(-1, 3)
    vertices[:, 2] /= vertices[:, 2].max()
    return vertices, faces


def _rigid_tire_mesh(center, height):
    """Replicate the map's shared convex sector without closing the tire hole."""
    vertices, faces = tire_segment_geometry()
    parts = []
    for i in range(64):
        angle = i * 2 * np.pi / 64
        rotation = np.array([[np.cos(angle), -np.sin(angle)],
                             [np.sin(angle), np.cos(angle)]])
        points = vertices.copy()
        points[:, :2] = points[:, :2] @ rotation.T + center
        points[:, 2] *= height
        parts.append(trimesh.Trimesh(vertices=points, faces=faces, process=False))
    return trimesh.util.concatenate(parts)


def robocon_tires_terrain(difficulty, cfg, num_goals):
    """Static tire collision meshes above a flat floor, including under the holes."""
    layout = tires_layout(difficulty, cfg)
    floor = _surface_mesh([0.0, cfg.size[0]], [0.0, cfg.size[1]], np.zeros((1, 1, 2)))
    meshes = [floor]
    meshes.extend(_rigid_tire_mesh(center, layout["height"]) for center in layout["centers"])
    return meshes, layout["origin"], *_metadata(cfg, layout["goals"], layout["goal_heights"])
