"""Explicit, reproducible ODIN sensor ablations; no physical calibration claim."""
import hashlib
import json
from pathlib import Path

DEFAULT_PROFILE = Path(__file__).resolve().parent/'profiles/elevator_vigs_office2.json'


def configure_sensor_variant(cfg, variant='spatial', profile_path=None):
    if variant not in ('baseline', 'spatial', 'temporal'):
        raise ValueError(f'Unknown ODIN sensor variant: {variant}')
    sensor = cfg.mid360
    sensor.max_distance = 6.0
    sensor.observation_max_distance = 2.0
    sensor.pattern_cfg.rays_per_cell = 1 if variant == 'baseline' else 4
    aug = sensor.augmentation
    profile = Path(profile_path).expanduser().resolve() if profile_path else DEFAULT_PROFILE
    if variant != 'baseline' and not profile.is_file():
        raise FileNotFoundError(f'Generate the ODIN observation profile first: {profile}')
    aug.profile_path = None if variant == 'baseline' else str(profile)
    aug.missing_strength = 0.0 if variant == 'baseline' else 0.25
    aug.missing_probability_cap = 0.05
    aug.correlated_block_size = 2
    # These temporal values are labelled stress tests. The public package lacks
    # synchronized host reception times, so it cannot identify actual latency.
    aug.frame_drop_probability = 0.03 if variant == 'temporal' else 0.0
    aug.latency_range_s = (0.0, 0.08) if variant == 'temporal' else (0.0, 0.0)
    sensor.drift_range = (0.0, 0.0)
    cfg.lidar_num_stacked = 1
    cfg.lidar_bottom_dropout_fraction = 0.0
    cfg.sensor_variant = variant
    return dict(variant=variant, rays_per_cell=sensor.pattern_cfg.rays_per_cell,
                output_shape=[25, 60], profile_path=aug.profile_path,
                profile_sha256=hashlib.sha256(profile.read_bytes()).hexdigest() if aug.profile_path else None,
                missing_strength=aug.missing_strength, missing_probability_cap=aug.missing_probability_cap,
                correlated_block_size=aug.correlated_block_size,
                frame_drop_probability=aug.frame_drop_probability, latency_range_s=list(aug.latency_range_s),
                capture_period_s=sensor.update_period, raw_cast_range_m=sensor.max_distance,
                policy_range_m=sensor.observation_max_distance,
                persistence_period_conversion=True,
                network_period_s=cfg.depth_update_freq*cfg.sim.dt*cfg.decimation,
                interpretation='Empirical observation prior + conservative stress settings; not calibrated hardware errors')
