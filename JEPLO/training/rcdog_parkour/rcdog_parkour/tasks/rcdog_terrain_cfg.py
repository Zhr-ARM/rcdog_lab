"""RCDog terrain dimensions, sampling proportions and curriculum settings.

L4 matches the current project map; L5 adds a small difficulty margin.
"""

from copy import deepcopy
import math

from isaaclab.utils import configclass

from go2_parkour.terrain.parkour_terrain_generator_cfg import (
    ParkourSubTerrainBaseCfg,
    ParkourTerrainGeneratorCfg,
)

from .robocon_terrains import (
    robocon_flat_terrain,
    robocon_ramp_terrain,
    robocon_gravel_terrain,
    robocon_stairs_terrain,
    robocon_blocks_terrain,
    robocon_gap_combo_terrain,
    robocon_wall_terrain,
    robocon_bridge_terrain,
    robocon_stepping_stones_terrain,
    robocon_tires_terrain,
)


@configclass
class RCDogFlatTerrainCfg(ParkourSubTerrainBaseCfg):
    """The parkour_flat key keeps the existing free velocity commands."""

    function = robocon_flat_terrain


@configclass
class RoboconRouteTerrainCfg(ParkourSubTerrainBaseCfg):
    """A straight corridor with safe platforms before and after its obstacles."""

    route_width: float = 0.8
    approach_length: float = 2.0
    departure_length: float = 2.0


@configclass
class RoboconRampTerrainCfg(RoboconRouteTerrainCfg):
    function = robocon_ramp_terrain
    ramp_run: float = 0.989
    slope_angles_deg: tuple = (5.0, 8.75, 12.5, 16.25, math.degrees(math.atan2(0.36, 0.989)), 22.0)
    descending: bool = False


@configclass
class RoboconGravelTerrainCfg(RoboconRouteTerrainCfg):
    function = robocon_gravel_terrain
    patch_length: float = 3.0
    cell_size: float = 0.05
    top_height_ranges: tuple = ((0.02, 0.03), (0.04, 0.055), (0.06, 0.08),
                               (0.08, 0.105), (0.10, 0.13), (0.115, 0.15))


@configclass
class RoboconStairsTerrainCfg(RoboconRouteTerrainCfg):
    function = robocon_stairs_terrain
    tread_depth: float = 0.32
    platform_length: float = 0.64
    step_heights: tuple = (0.03, 0.05, 0.07, 0.09, 0.12, 0.14)


@configclass
class RoboconBlocksTerrainCfg(RoboconRouteTerrainCfg):
    function = robocon_blocks_terrain
    block_count: int = 4
    block_length: float = 0.18
    block_spacing: float = 0.75
    block_heights: tuple = (0.03, 0.04, 0.05, 0.065, 0.08, 0.09)


@configclass
class RoboconGapComboTerrainCfg(RoboconRouteTerrainCfg):
    function = robocon_gap_combo_terrain
    gap_widths: tuple = (0.08, 0.14, 0.20, 0.28, 0.36, 0.40)
    platform_length: float = 0.8
    platform_height: float = 0.36
    step_height: float = 0.12
    tread_depth: float = 0.32
    slope_angle_deg: float = 20.0
    velocity_range: tuple = (0.4, 0.7)


@configclass
class RoboconWallTerrainCfg(RoboconRouteTerrainCfg):
    function = robocon_wall_terrain
    wall_heights: tuple = (0.08, 0.12, 0.18, 0.24, 0.30, 0.33)
    wall_thickness: float = 0.08
    velocity_range: tuple = (0.3, 0.6)


@configclass
class RoboconBridgeTerrainCfg(RoboconRouteTerrainCfg):
    function = robocon_bridge_terrain
    bridge_widths: tuple = (0.8, 0.7, 0.6, 0.5, 0.4, 0.36)
    bridge_length: float = 3.0
    bridge_height: float = 0.1
    velocity_range: tuple = (0.25, 0.5)



@configclass
class RoboconSteppingStonesTerrainCfg(RoboconRouteTerrainCfg):
    function = robocon_stepping_stones_terrain
    route_width: float = 0.8
    stone_size: float = 0.2  # nominal width used by the fixed centre spacing
    stone_top_sizes: tuple = (0.20,) * 6
    stone_height: float = 0.1
    platform_size: float = 0.8
    platform_gap: float = 0.1
    longitudinal_gaps: tuple = (0.10, 0.18, 0.26, 0.34, 0.40, 0.44)
    velocity_range: tuple = (0.20, 0.45)


@configclass
class RoboconTiresTerrainCfg(RoboconRouteTerrainCfg):
    function = robocon_tires_terrain
    route_width: float = 1.1
    outer_diameter: float = 0.55
    inner_diameter: float = 0.33
    tire_heights: tuple = (0.06, 0.085, 0.11, 0.135, 0.165, 0.18)
    velocity_range: tuple = (0.25, 0.60)


def _generator(*, curriculum: bool, sub_terrains: dict) -> ParkourTerrainGeneratorCfg:
    return ParkourTerrainGeneratorCfg(
        size=(9.0, 9.0),
        border_width=20.0,
        sub_terrain_border_width=0.5,
        num_rows=6,
        num_cols=20,
        horizontal_scale=0.08,
        vertical_scale=0.005,
        slope_threshold=0.5,
        difficulty_range=(0.0, 1.0),
        use_cache=False,
        curriculum=curriculum,
        num_goals=8,
        random_difficulty=False,
        sub_terrains=sub_terrains,
    )


def _flat_generator() -> ParkourTerrainGeneratorCfg:
    return _generator(
        curriculum=False,
        sub_terrains={"parkour_flat": RCDogFlatTerrainCfg(proportion=1.0)},
    )


def _rough_generator() -> ParkourTerrainGeneratorCfg:
    """Neutral base; each Python stage task owns its training terrain mix."""
    return _flat_generator()


def terrain_catalog() -> dict:
    """All supported terrains, including those absent from the selected stage."""
    return {
        "parkour_flat": RCDogFlatTerrainCfg(),
        "robocon_ramp_up": RoboconRampTerrainCfg(),
        "robocon_ramp_down": RoboconRampTerrainCfg(descending=True),
        "robocon_gravel": RoboconGravelTerrainCfg(),
        "robocon_stairs": RoboconStairsTerrainCfg(),
        "robocon_blocks": RoboconBlocksTerrainCfg(),
        "robocon_gap_combo": RoboconGapComboTerrainCfg(),
        "robocon_wall": RoboconWallTerrainCfg(),
        "robocon_bridge": RoboconBridgeTerrainCfg(),
        "robocon_stepping_stones": RoboconSteppingStonesTerrainCfg(),
        "robocon_tires": RoboconTiresTerrainCfg(),
    }


@configclass
class RCDogTerrainCfg:
    """Geometry, success windows and the small optional L5 exposure budget."""

    num_rows: int = 6
    num_cols: int = 20
    curriculum_revision: str = "rcdog_shared"
    stone_review_probability: float = 0.40
    stone_clean_window: int = 10
    stone_clean_unlock_rate: float = 0.80
    stone_clean_relapse_rate: float = 0.60
    gap_full_route_probability: float = 0.30
    gap_full_route_probability_after_warmup: float = 0.80
    gap_full_route_start_iteration: int = 11000
    max_init_terrain_level: int = 0
    promotion_window: int = 5
    promotion_success_rate: float = 0.80
    demotion_success_rate: float = 0.40
    advanced_unlock_window: int = 20
    advanced_unlock_success_rate: float = 0.80
    advanced_probability: float = 0.10
    goal_tolerance_m: float = 0.20
    finish_hold_s: float = 0.5
    finish_max_tilt_deg: float = 15.0
    min_base_height_m: float = 0.20
    body_contact_force_n: float = 5.0
    fall_tilt_deg: float = 60.0
    fall_hold_s: float = 0.3
    stall_timeout_s: float = 5.0
    stall_progress_m: float = 0.10
    corridor_margin_m: float = 0.10
    play_terrain: str | None = None
    play_level: int | None = None
    flat: ParkourTerrainGeneratorCfg = _flat_generator()
    rough: ParkourTerrainGeneratorCfg = _rough_generator()


def apply_terrain_mode(env_cfg) -> None:
    """Select the training preset, or one explicitly requested play terrain."""
    settings = env_cfg.terrain_settings
    mode = str(env_cfg.terrain_mode).lower()
    generator = deepcopy(settings.flat if mode == "flat" else settings.rough)
    generator.num_rows = settings.num_rows
    generator.num_cols = settings.num_cols
    if settings.play_terrain is not None:
        key = "parkour_flat" if settings.play_terrain == "flat" else "robocon_" + settings.play_terrain
        available = {**terrain_catalog(), **settings.flat.sub_terrains,
                     **settings.rough.sub_terrains}
        terrain = deepcopy(available[key])
        terrain.proportion = 1.0
        generator.sub_terrains = {key: terrain}
        generator.curriculum = settings.play_terrain != "flat"
        generator.num_cols = 1
    env_cfg.terrain.terrain_type = "generator"
    env_cfg.terrain.terrain_generator = generator
    env_cfg.terrain.max_init_terrain_level = (
        settings.play_level if settings.play_level is not None else settings.max_init_terrain_level
    )
