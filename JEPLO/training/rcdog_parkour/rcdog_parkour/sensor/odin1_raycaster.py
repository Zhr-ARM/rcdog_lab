"""ODIN1 angular sampling and timestamped observation delivery.

This geometric model uses conservative public-data augmentation, not calibrated
hardware optics, reflectance, or measured USB/control latency. See sim2real.py.
"""
from __future__ import annotations
from collections.abc import Callable, Sequence
import json
import math
from pathlib import Path
import torch
from isaaclab.sensors import RayCaster, RayCasterCfg
from isaaclab.sensors.ray_caster.patterns import PatternBaseCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import combine_frame_transforms, quat_apply, quat_apply_inverse
from go2_parkour.sensor.spherical_depth_generator import SphericalDepthGenerator
from .odin_preprocess import OdinObservationSpec, project_torch


def odin1_angular_grid_pattern(cfg: "Odin1PatternCfg", device: str):
    """One or square-grid subrays per output angular cell, elevation-major."""
    side = math.isqrt(cfg.rays_per_cell)
    if side*side != cfg.rays_per_cell or side < 1:
        raise ValueError("rays_per_cell must be a positive perfect square")
    sub_v, sub_h = torch.meshgrid(torch.arange(side, device=device), torch.arange(side, device=device), indexing="ij")
    vf = (sub_v.flatten()+0.5)/side
    hf = (sub_h.flatten()+0.5)/side
    row, col = torch.meshgrid(torch.arange(cfg.vertical_num_rays, device=device), torch.arange(cfg.horizontal_num_rays, device=device), indexing="ij")
    az = cfg.horizontal_fov_deg[0] + (col[..., None]+hf)*(cfg.horizontal_fov_deg[1]-cfg.horizontal_fov_deg[0])/cfg.horizontal_num_rays
    el = cfg.vertical_fov_deg[0] + (row[..., None]+vf)*(cfg.vertical_fov_deg[1]-cfg.vertical_fov_deg[0])/cfg.vertical_num_rays
    az, el = az*math.pi/180, el*math.pi/180
    rays = torch.stack((el.cos()*az.cos(), el.cos()*az.sin(), el.sin()), -1).reshape(-1, 3)
    return torch.zeros_like(rays), rays


@configclass
class Odin1PatternCfg(PatternBaseCfg):
    func: Callable = odin1_angular_grid_pattern
    horizontal_fov_deg: tuple[float, float] = (-60.0, 60.0)
    vertical_fov_deg: tuple[float, float] = (-45.0, 45.0)
    horizontal_num_rays: int = 60
    vertical_num_rays: int = 25
    rays_per_cell: int = 4


@configclass
class OdinAugmentationCfg:
    profile_path: str | None = None
    # These are conservative stress settings, NOT identified sensor failure rates.
    missing_strength: float = 0.25
    missing_probability_cap: float = 0.05
    correlated_block_size: int = 2
    frame_drop_probability: float = 0.0
    latency_range_s: tuple[float, float] = (0.0, 0.0)
    queue_length: int = 8


class Odin1RayCaster(RayCaster):
    """Capture on the physics clock instead of quantizing to lazy policy reads."""
    def _initialize_impl(self):
        super()._initialize_impl()
        self.scan_frame_id = torch.zeros(self._num_envs, dtype=torch.long, device=self.device)
        self.scan_time_s = torch.full((self._num_envs,), -torch.inf, device=self.device)
        self._next_scan_time = torch.full_like(self._timestamp, self.cfg.update_period)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        if hasattr(self, "scan_frame_id"):
            ids = slice(None) if env_ids is None else env_ids
            self.scan_frame_id[ids] = 0
            self.scan_time_s[ids] = -torch.inf
            self._next_scan_time[ids] = self.cfg.update_period

    def update(self, dt: float, force_recompute: bool = False):
        # SensorBase's relative timer rounds a 15 Hz period to 70/80 ms at
        # physics/policy reads. Retaining scheduled phase alternates ticks and
        # preserves the average rate without inventing intermediate poses.
        self._timestamp += dt
        self._is_outdated |= self._timestamp+1e-6 >= self._next_scan_time
        self._update_outdated_buffers()

    def _update_buffers_impl(self, env_ids: Sequence[int]):
        super()._update_buffers_impl(env_ids)
        parent_pos = self._data.pos_w[env_ids]
        parent_quat = self._data.quat_w[env_ids]
        offset = torch.as_tensor(self.cfg.offset.pos, device=self.device, dtype=parent_pos.dtype)
        origin = parent_pos+quat_apply(parent_quat, offset.expand_as(parent_pos))
        hits = self._data.ray_hits_w[env_ids]
        distance = torch.linalg.vector_norm(hits-origin[:, None], dim=-1)
        valid = torch.isfinite(distance) & (distance >= self.cfg.min_distance)
        self._data.ray_hits_w[env_ids] = torch.where(valid[..., None], hits, torch.inf)
        self.scan_frame_id[env_ids] += 1
        self.scan_time_s[env_ids] = self._timestamp[env_ids]
        period = self.cfg.update_period
        self._next_scan_time[env_ids] = (torch.floor((self._timestamp[env_ids]+1e-6)/period)+1)*period


@configclass
class Odin1RayCasterCfg(RayCasterCfg):
    class_type: type = Odin1RayCaster
    pattern_cfg: Odin1PatternCfg = Odin1PatternCfg()
    min_distance: float = 0.2
    # Raw geometry extends beyond the policy window, so a known far return
    # can be distinguished from no hit within this finite cast budget.
    max_distance: float = 6.0
    observation_max_distance: float = 2.0
    nominal_frame_rate_hz: float = 15.0
    update_period: float = 1.0/15.0
    augmentation: OdinAugmentationCfg = OdinAugmentationCfg()


class Odin1DepthGenerator(SphericalDepthGenerator):
    """Shared XYZ projection, fresh-frame noise and optional delayed delivery."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_distance = self.scanner.cfg.observation_max_distance
        self.spec = OdinObservationSpec(
            rows=self.vertical_num_rays, cols=self.horizontal_num_rays,
            azimuth_min_deg=self.horizontal_fov_deg[0], azimuth_max_deg=self.horizontal_fov_deg[1],
            elevation_min_deg=self.vertical_fov_deg[0], elevation_max_deg=self.vertical_fov_deg[1],
            min_range_m=self.scanner.cfg.min_distance, max_range_m=self.max_distance)
        self.augmentation = self.scanner.cfg.augmentation
        aug = self.augmentation
        if not 0 <= aug.frame_drop_probability <= 1 or not 0 <= aug.missing_probability_cap <= 1:
            raise ValueError("Drop probabilities must be in [0,1]")
        if not 0 <= aug.latency_range_s[0] <= aug.latency_range_s[1] or aug.correlated_block_size < 1:
            raise ValueError("Invalid latency range or correlated block size")
        if aug.queue_length*self.scanner.cfg.update_period <= aug.latency_range_s[1]:
            raise ValueError("Delivery queue is too short for the configured latency")
        self._probability = torch.zeros(self.spec.rows, self.spec.cols, device=self.device)
        self._persistence = self._probability.clone()
        if aug.profile_path:
            profile = json.loads(Path(aug.profile_path).read_text())
            if profile.get("schema_version") != 1:
                raise ValueError("Unsupported ODIN observation profile")
            if profile.get("observation_spec") != self.spec.to_dict():
                raise ValueError("ODIN profile FOV/range/grid contract differs from the sensor")
            p = torch.tensor(profile["empirical_empty_probability"], device=self.device)
            q = torch.tensor(profile["empirical_empty_persistence"], device=self.device)
            if p.shape != self._probability.shape or q.shape != p.shape:
                raise ValueError("Profile angular grid shape differs from the observation contract")
            if not torch.isfinite(p).all() or not torch.isfinite(q).all():
                raise ValueError("Non-finite observation probabilities")
            empirical_p = p.clamp(0, 1)
            self._probability = (empirical_p*aug.missing_strength).clamp(max=aug.missing_probability_cap)
            # Rescale the Markov correlation to the simulated capture period.
            # Always-empty cells have no measured transition time; use an
            # independent conservative mask there, rather than inventing one.
            correlation = torch.where(empirical_p < 1-1e-6,
                (q-empirical_p)/(1-empirical_p).clamp(min=1e-6), 0.0).clamp(0, 0.95)
            source_period = float(profile["nominal_period_s"])
            if not math.isfinite(source_period) or source_period <= 0:
                raise ValueError("Profile must have a positive packaged-frame period")
            correlation = correlation.pow(self.scanner.cfg.update_period/source_period)
            self._persistence = self._probability+(1-self._probability)*correlation
        shape = (self.num_envs, self.spec.rows, self.spec.cols)
        self._missing_mask = torch.zeros(shape, device=self.device, dtype=torch.bool)
        self._seen_frame_id = torch.full((self.num_envs,), -1, device=self.device, dtype=torch.long)
        self.delivered_frame_id = self._seen_frame_id.clone()
        self.delivered_capture_time_s = torch.full((self.num_envs,), -torch.inf, device=self.device)
        self.frame_age_s = torch.full_like(self.delivered_capture_time_s, torch.inf)
        self._queue_images = torch.ones((self.num_envs, aug.queue_length, self.spec.rows, self.spec.cols), device=self.device)
        self._queue_release = torch.full((self.num_envs, aug.queue_length), torch.inf, device=self.device)
        self._queue_stamp = torch.full_like(self._queue_release, -torch.inf)
        self._queue_id = torch.full(self._queue_release.shape, -1, device=self.device, dtype=torch.long)
        self.captured_frames = 0
        self.dropped_frames = 0
        self.last_projection = None

    def reset(self, env_ids):
        super().reset(env_ids)
        if hasattr(self, "_seen_frame_id"):
            self._seen_frame_id[env_ids] = -1
            self.delivered_frame_id[env_ids] = -1
            self.delivered_capture_time_s[env_ids] = -torch.inf
            self.frame_age_s[env_ids] = torch.inf
            self._missing_mask[env_ids] = False
            self._queue_images[env_ids] = 1.0
            self._queue_release[env_ids] = torch.inf
            self._queue_stamp[env_ids] = -torch.inf
            self._queue_id[env_ids] = -1

    def _project_to_spherical_grid(self):
        data = self.scanner.data
        offset = self._offset_pos.expand_as(data.pos_w)
        offset_q = self._offset_rot.expand_as(data.quat_w)
        pos, quat = combine_frame_transforms(data.pos_w, data.quat_w, offset, offset_q)
        local = quat_apply_inverse(quat[:, None].expand(-1, data.ray_hits_w.shape[1], -1), data.ray_hits_w-pos[:, None])
        self.last_projection = project_torch(local, self.spec)
        return self.last_projection["range_m"]

    def _process_fresh_scan(self, scan, ids):
        valid = torch.isfinite(scan) & (scan >= self.spec.min_range_m)
        noisy = scan+torch.randn_like(scan)*self.noise_std
        valid &= noisy >= self.spec.min_range_m
        p, q = self._probability, self._persistence
        enter = p*(1-q)/(1-p).clamp(min=1e-6)
        block = self.augmentation.correlated_block_size
        u = torch.rand((len(ids), math.ceil(self.spec.rows/block), math.ceil(self.spec.cols/block)), device=self.device)
        u = u.repeat_interleave(block, 1).repeat_interleave(block, 2)[:, :self.spec.rows, :self.spec.cols]
        missing = (u < torch.where(self._missing_mask[ids], q, enter)) | (p >= 1)
        self._missing_mask[ids] = missing
        valid &= ~missing
        return torch.where(valid, noisy.clamp(max=self.max_distance)/self.max_distance, 1.0)

    def update(self, step_counter: int):
        # Read captured frames. An unchanged physical scan does not draw fresh
        # measurement noise or enter the delivery queue for a second time.
        _ = self.scanner.data
        fresh = self.scanner.scan_frame_id != self._seen_frame_id
        ids = fresh.nonzero(as_tuple=False).flatten()
        if len(ids):
            scan = self._project_to_spherical_grid()[ids]
            image = self._process_fresh_scan(scan, ids)
            frame_id = self.scanner.scan_frame_id[ids]
            slot = frame_id % self.augmentation.queue_length
            dropped = torch.rand(len(ids), device=self.device) < self.augmentation.frame_drop_probability
            low, high = self.augmentation.latency_range_s
            latency = low+torch.rand(len(ids), device=self.device)*(high-low)
            stamp = self.scanner.scan_time_s[ids]
            self._queue_images[ids, slot] = image
            self._queue_stamp[ids, slot] = stamp
            self._queue_id[ids, slot] = frame_id
            self._queue_release[ids, slot] = torch.where(dropped, torch.inf, stamp+latency)
            self._seen_frame_id[ids] = frame_id
            self.captured_frames += len(ids)
            self.dropped_frames += int(dropped.sum().item())
        now = self.scanner._timestamp
        ready = (self._queue_release <= now[:, None]+1e-6) & (self._queue_stamp > self.delivered_capture_time_s[:, None])
        stamps = torch.where(ready, self._queue_stamp, -torch.inf)
        newest, slot = stamps.max(dim=1)
        ids = torch.isfinite(newest).nonzero(as_tuple=False).flatten()
        if len(ids):
            self._aggregated[ids] = self._queue_images[ids, slot[ids]]
            self.delivered_capture_time_s[ids] = newest[ids]
            self.delivered_frame_id[ids] = self._queue_id[ids, slot[ids]]
            self.hist_scans[ids, -1] = self._aggregated[ids]
        self.frame_age_s = now-self.delivered_capture_time_s

    def get_depth_image(self):
        # Public-data augmentation replaces the MID360 cage/Perlin assumptions.
        return self._aggregated
