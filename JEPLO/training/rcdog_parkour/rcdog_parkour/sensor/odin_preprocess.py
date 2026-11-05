"""ODIN1 observation contract shared by replay, deployment and simulation.

Points are sensor-frame metres (+X forward, +Y left, +Z up), and ranges are
Euclidean. Angular bins are half-open and ordered low-to-high. Missing returns
are distinct from known far returns internally; both map to 1 for the existing
25x60 network. NumPy is usable without Isaac Sim or ROS.
"""
from dataclasses import asdict, dataclass
import numpy as np


@dataclass(frozen=True)
class OdinObservationSpec:
    rows: int = 25
    cols: int = 60
    azimuth_min_deg: float = -60.0
    azimuth_max_deg: float = 60.0
    elevation_min_deg: float = -45.0
    elevation_max_deg: float = 45.0
    min_range_m: float = 0.2
    max_range_m: float = 2.0

    def __post_init__(self):
        if self.rows < 1 or self.cols < 1 or not 0 < self.min_range_m < self.max_range_m:
            raise ValueError("Invalid image size or measurement range")
        if self.azimuth_min_deg >= self.azimuth_max_deg or self.elevation_min_deg >= self.elevation_max_deg:
            raise ValueError("Invalid angular bounds")

    def to_dict(self):
        return asdict(self)


def project_numpy(points, spec=OdinObservationSpec()):
    """Project [R,3] or [N,R,3] XYZ; closest valid return wins each cell."""
    p = np.asarray(points)
    squeeze = p.ndim == 2
    if squeeze:
        p = p[None]
    if p.ndim != 3 or p.shape[-1] != 3:
        raise ValueError("Expected [R,3] or [N,R,3] sensor-frame points")
    p = p.astype(np.float64, copy=False)
    finite = np.isfinite(p).all(-1)
    clean = np.where(finite[..., None], p, 0.0)
    distance = np.linalg.norm(clean, axis=-1)
    azimuth = np.rad2deg(np.arctan2(clean[..., 1], clean[..., 0]))
    elevation = np.rad2deg(np.arctan2(clean[..., 2], np.linalg.norm(clean[..., :2], axis=-1)))
    azimuth, elevation = _snap_numpy(azimuth, elevation, spec)
    col = np.floor((azimuth-spec.azimuth_min_deg)/(spec.azimuth_max_deg-spec.azimuth_min_deg)*spec.cols).astype(np.int64)
    row = np.floor((elevation-spec.elevation_min_deg)/(spec.elevation_max_deg-spec.elevation_min_deg)*spec.rows).astype(np.int64)
    valid = finite & np.isfinite(distance) & (distance >= spec.min_range_m) & (row >= 0) & (row < spec.rows) & (col >= 0) & (col < spec.cols)
    size = spec.rows * spec.cols
    index = np.arange(len(p))[:, None] * size + row*spec.cols + col
    ranges = np.full(len(p)*size, np.inf)
    counts = np.zeros(len(p)*size, np.int64)
    np.minimum.at(ranges, index[valid], distance[valid])
    np.add.at(counts, index[valid], 1)
    shape = (len(p), spec.rows, spec.cols)
    ranges, counts = ranges.reshape(shape).astype(np.float32), counts.reshape(shape)
    has_return = counts > 0
    within_range = has_return & (ranges <= spec.max_range_m)
    normalized = np.minimum(ranges, spec.max_range_m)/spec.max_range_m
    result = dict(range_m=ranges, has_return=has_return, within_range=within_range,
                  counts=counts, normalized=normalized.astype(np.float32))
    return {k: v[0] if squeeze else v for k, v in result.items()}


def _snap_numpy(az, el, spec):
    # Snap only the outer boundaries within float32 angular roundoff. Interior
    # bins follow floor; fixture tests stay away from ambiguous float rounding.
    for bound in (spec.azimuth_min_deg, spec.azimuth_max_deg):
        az = np.where(np.abs(az-bound) < 1e-5, bound, az)
    for bound in (spec.elevation_min_deg, spec.elevation_max_deg):
        el = np.where(np.abs(el-bound) < 1e-5, bound, el)
    return az, el


def project_torch(points, spec=OdinObservationSpec()):
    """GPU equivalent of project_numpy; importing this function needs no Sim."""
    import torch
    p = points
    squeeze = p.ndim == 2
    if squeeze:
        p = p[None]
    if p.ndim != 3 or p.shape[-1] != 3:
        raise ValueError("Expected [R,3] or [N,R,3] sensor-frame points")
    finite = torch.isfinite(p).all(-1)
    clean = torch.where(finite[..., None], p, 0.0)
    distance = torch.linalg.vector_norm(clean, dim=-1)
    azimuth = torch.rad2deg(torch.atan2(clean[..., 1], clean[..., 0]))
    elevation = torch.rad2deg(torch.atan2(clean[..., 2], torch.linalg.vector_norm(clean[..., :2], dim=-1)))
    for bound in (spec.azimuth_min_deg, spec.azimuth_max_deg):
        azimuth = torch.where((azimuth-bound).abs() < 1e-5, bound, azimuth)
    for bound in (spec.elevation_min_deg, spec.elevation_max_deg):
        elevation = torch.where((elevation-bound).abs() < 1e-5, bound, elevation)
    col = torch.floor((azimuth-spec.azimuth_min_deg)/(spec.azimuth_max_deg-spec.azimuth_min_deg)*spec.cols).long()
    row = torch.floor((elevation-spec.elevation_min_deg)/(spec.elevation_max_deg-spec.elevation_min_deg)*spec.rows).long()
    valid = finite & torch.isfinite(distance) & (distance >= spec.min_range_m) & (row >= 0) & (row < spec.rows) & (col >= 0) & (col < spec.cols)
    size = spec.rows*spec.cols
    index = torch.arange(len(p), device=p.device)[:, None]*size + row*spec.cols+col
    ranges = torch.full((len(p)*size,), torch.inf, device=p.device, dtype=p.dtype)
    counts = torch.zeros(len(p)*size, device=p.device, dtype=torch.long)
    ranges.scatter_reduce_(0, index[valid], distance[valid], reduce="amin")
    counts.scatter_add_(0, index[valid], torch.ones_like(index[valid]))
    shape = (len(p), spec.rows, spec.cols)
    ranges, counts = ranges.reshape(shape), counts.reshape(shape)
    result = dict(range_m=ranges, has_return=counts > 0,
                  within_range=(counts > 0) & (ranges <= spec.max_range_m), counts=counts,
                  normalized=ranges.clamp(max=spec.max_range_m)/spec.max_range_m)
    return {k: v[0] if squeeze else v for k, v in result.items()}
