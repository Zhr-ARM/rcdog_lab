"""Select, verify and snapshot the paired RCDog student ONNX models.

No simulator imports are needed. Training YAML is read as inert data, including
the Python tuple tags emitted by Isaac Lab's configuration serializer.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any

import yaml


MODEL_FILES = ("policy.onnx", "sensor_estimator.onnx")
RECORD_FILENAME = "play_export.json"


class ModelSelectionError(ValueError):
    """A pair cannot be selected or its provenance cannot be verified."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _pair_hashes(directory: Path) -> dict[str, str]:
    for name in MODEL_FILES:
        if not (directory / name).is_file() or (directory / name).stat().st_size == 0:
            raise ModelSelectionError(f"Incomplete model pair: {directory / name} is missing or empty.")
    return {name: sha256_file(directory / name) for name in MODEL_FILES}


@dataclass(frozen=True)
class ModelSelection:
    export_dir: Path
    run_dir: Path
    source_checkpoint: str | None
    exported_at: str | None
    record_path: Path | None
    legacy: bool
    warnings: tuple[str, ...]
    hashes: dict[str, str]
    params_paths: dict[str, Path]
    record_hash: str | None = None
    params_hashes: dict[str, str] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "export_dir": str(self.export_dir), "run_dir": str(self.run_dir),
            "source_checkpoint": self.source_checkpoint, "exported_at": self.exported_at,
            "record_path": str(self.record_path) if self.record_path else None,
            "legacy": self.legacy, "warnings": list(self.warnings), "hashes": self.hashes,
            "params_paths": {key: str(path) for key, path in self.params_paths.items()},
            "record_hash": self.record_hash,
            "params_hashes": self.params_hashes,
        }


def _timestamp(value: Any) -> float:
    if not isinstance(value, str):
        raise ValueError("exported_at must be a UTC ISO 8601 timestamp")
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None or parsed.utcoffset().total_seconds() != 0:
        raise ValueError("exported_at must specify UTC")
    return parsed.timestamp()


def _resolve_params(directory: Path, record: dict | None = None) -> dict[str, Path]:
    result = {}
    for kind in ("env", "agent"):
        # Prefer adjacent params when a run has been copied to a different host.
        adjacent = directory.parent / "params" / f"{kind}.yaml"
        recorded = (record or {}).get("params", {}).get(kind)
        fallback = Path(recorded).expanduser() if recorded else adjacent
        if not fallback.is_absolute():
            fallback = directory / fallback
        result[kind] = adjacent if adjacent.is_file() else fallback
    return result


def _marked_selection(directory: Path) -> ModelSelection:
    marker = directory / RECORD_FILENAME
    try:
        record_bytes = marker.read_bytes()
        record = json.loads(record_bytes)
        if record.get("schema_version") != 1 or record.get("producer") != "play":
            raise ValueError("expected schema_version=1 and producer='play'")
        if record.get("status", "complete") != "complete":
            raise ValueError("play export is still in progress or was interrupted")
        _timestamp(record.get("exported_at"))
        checkpoint = record.get("source_checkpoint")
        if not isinstance(checkpoint, str) or not checkpoint:
            raise ValueError("source_checkpoint is missing")
        checkpoint_path = Path(checkpoint).expanduser()
        checkpoint = str(checkpoint_path if checkpoint_path.is_absolute() else directory / checkpoint_path)
        if not isinstance(record.get("params"), dict) or not all(record["params"].get(k) for k in ("env", "agent")):
            raise ValueError("params paths are missing")
        hashes = _pair_hashes(directory)
        for name in MODEL_FILES:
            if record.get("files", {}).get(name, {}).get("sha256") != hashes[name]:
                raise ValueError(f"SHA256 mismatch for {name}; training may have overwritten the play export")
        params_paths = _resolve_params(directory, record)
        actual_params_hashes = {kind: sha256_file(path) for kind, path in params_paths.items() if path.is_file()}
        recorded_params_hashes = record.get("params_hashes")
        config_warnings = ()
        if recorded_params_hashes is not None:
            if not isinstance(recorded_params_hashes, dict) or set(recorded_params_hashes) != {"env", "agent"}:
                raise ValueError("params_hashes must identify both env and agent configurations")
            for kind in ("env", "agent"):
                if actual_params_hashes.get(kind) != recorded_params_hashes[kind]:
                    raise ValueError(f"SHA256 mismatch for saved {kind} configuration; restore the parameters used by this play export")
        else:
            config_warnings = (f"Play export {directory} has no saved configuration hashes; its training configuration "
                               "provenance cannot be confirmed. Rerun play.py --student to create a complete record.",)
        return ModelSelection(directory, directory.parent, checkpoint, record["exported_at"],
                              marker, False, config_warnings, hashes, params_paths,
                              hashlib.sha256(record_bytes).hexdigest(), actual_params_hashes)
    except (OSError, ValueError, TypeError, AttributeError, OverflowError) as exc:
        raise ModelSelectionError(
            f"Rejected play export {directory}: {exc}. Stop concurrent export writers, then rerun play.py --student "
            "with the intended --load_run and --checkpoint to regenerate the pair and play_export.json."
        ) from exc


def _export_directory(path: Path) -> Path:
    path = path.expanduser().resolve()
    if (path / "exported").is_dir() and not any((path / name).exists() for name in MODEL_FILES):
        return path / "exported"
    return path


def _candidates(root: Path) -> list[Path]:
    root = root.expanduser().resolve()
    directories = set()
    if root.name == "exported" or any((root / name).exists() for name in (*MODEL_FILES, RECORD_FILENAME)):
        directories.add(root)
    # Supports a run directory, experiment directory or logs/rsl_rl directory.
    for pattern in ("exported", "*/exported", "*/*/exported"):
        directories.update(path.resolve() for path in root.glob(pattern) if path.is_dir())
    return sorted(directories)


def select_model(log_root: Path, model_dir: Path | None = None) -> ModelSelection:
    """Prefer verified play records by export time; only unmarked logs use mtime.

    Invalid marked candidates can never enter the legacy fallback. When another
    valid marked candidate exists they are rejected with a warning.
    """
    explicit = model_dir is not None
    directories = [_export_directory(Path(model_dir))] if explicit else _candidates(Path(log_root))
    marked, errors, legacy = [], [], []
    for directory in directories:
        if (directory / RECORD_FILENAME).exists():
            try:
                marked.append(_marked_selection(directory))
            except ModelSelectionError as exc:
                errors.append(str(exc))
                if explicit:
                    raise
        else:
            try:
                hashes = _pair_hashes(directory)
                params_paths = _resolve_params(directory)
                legacy.append(ModelSelection(directory, directory.parent, None, None, None, True,
                                             (), hashes, params_paths,
                                             params_hashes={kind: sha256_file(path) for kind, path in params_paths.items() if path.is_file()}))
            except ModelSelectionError:
                if explicit:
                    raise
    if marked:
        chosen = max(marked, key=lambda item: (_timestamp(item.exported_at), str(item.export_dir)))
        return ModelSelection(**{**chosen.__dict__, "warnings": (*chosen.warnings, *errors)})
    if errors:
        raise ModelSelectionError("No valid recorded play export remains.\n" + "\n".join(errors))
    if legacy:
        chosen = max(legacy, key=lambda item: (max((item.export_dir / n).stat().st_mtime_ns for n in MODEL_FILES),
                                               str(item.export_dir)))
        warning = ("LEGACY MODEL EXPORT: no play_export.json provenance record was found. Selected the newest "
                   f"complete pair by file mtime in {chosen.export_dir}; its producer/checkpoint cannot be confirmed. "
                   "Rerun play.py --student to create a verified record.")
        return ModelSelection(**{**chosen.__dict__, "warnings": (warning,)})
    raise ModelSelectionError(f"No complete policy.onnx + sensor_estimator.onnx pair found under {log_root}.")


class _InertYamlLoader(yaml.SafeLoader):
    pass


def _inert_unknown(loader: _InertYamlLoader, _tag: str, node: yaml.Node) -> Any:
    if isinstance(node, yaml.MappingNode):
        return loader.construct_mapping(node, deep=True)
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node, deep=True)
    return loader.construct_scalar(node)


_InertYamlLoader.add_multi_constructor("", _inert_unknown)


def read_training_yaml(path: Path) -> dict:
    """Ignore object constructors/tags while retaining their plain data."""
    with Path(path).open(encoding="utf-8") as stream:
        data = yaml.load(stream, Loader=_InertYamlLoader)
    if not isinstance(data, dict):
        raise ModelSelectionError(f"Expected a configuration mapping in {path}")
    return data


def _per_joint(value: Any, name: str, label: str) -> float:
    if isinstance(value, dict):
        matches = [number for pattern, number in value.items() if re.fullmatch(pattern, name)]
        if len(matches) != 1:
            raise ModelSelectionError(f"Expected one {label} value for joint {name}, got {len(matches)}")
        value = matches[0]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ModelSelectionError(f"Missing or invalid {label} for joint {name}: {value!r}")
    return float(value)


def _profile_path(value: Any, env_path: Path) -> Path | None:
    if not value:
        return None
    original = Path(str(value)).expanduser()
    # A copied release must use its bundled profile before the old host's path.
    candidates = [env_path.parent / original.name, env_path.parent / "profiles" / original.name]
    candidates += [original] if original.is_absolute() else [env_path.parent / original]
    candidates.append(Path(__file__).resolve().parents[2] / "training" / "rcdog_parkour" / "rcdog_parkour" /
                      "sensor" / "profiles" / original.name)
    for path in candidates:
        try:
            if path.is_file():
                return path.resolve()
        except OSError:
            # Original absolute paths may be inaccessible on a different host.
            continue
    return None


def _joint_target_contract(env: dict) -> dict:
    """Enable limits only from explicit saved-artifact fields, never today's defaults."""
    keys = ("joint_target_limit_factor", "joint_target_velocity_limits")
    present = [key in env for key in keys]
    if not any(present):
        return {}
    if not all(present):
        raise ModelSelectionError("Incomplete joint target contract: both limit factor and velocity limits are required")
    factor, rates = (env[key] for key in keys)
    if factor is None and rates is None:
        return {keys[0]: None, keys[1]: None}
    if factor is None or rates is None:
        raise ModelSelectionError("Incomplete joint target contract: both fields must be enabled or both None")
    if (isinstance(factor, bool) or not isinstance(factor, (int, float))
            or not math.isfinite(factor) or not 0.0 < factor <= 1.0):
        raise ModelSelectionError("joint_target_limit_factor must be finite and in (0,1]")
    if (not isinstance(rates, (list, tuple)) or len(rates) != 12
            or any(isinstance(value, bool) or not isinstance(value, (int, float))
                   or not math.isfinite(value) or value <= 0.0 for value in rates)):
        raise ModelSelectionError("joint_target_velocity_limits must contain 12 finite positive values in policy joint order")
    return {keys[0]: float(factor), keys[1]: [float(value) for value in rates]}


def _action_scale_contract(env: dict, names: list[str]) -> float | list[float]:
    """Honor saved joint overrides while keeping old scalar contracts unchanged."""
    base = float(env["action_scale"])
    hip = env.get("hip_action_scale")
    if hip is None:
        return base
    hip = float(hip)
    return [hip if name.endswith("_hip_joint") else base for name in names]


def extract_training_config(env_path: Path, agent_path: Path | None = None) -> dict:
    """Normalize the saved training contract into JSON suitable for the C++ runtime."""
    env_path = Path(env_path).resolve()
    env = read_training_yaml(env_path)
    agent = read_training_yaml(agent_path) if agent_path and Path(agent_path).is_file() else {}
    try:
        robot, sensor, obs = env["robot"], env["mid360"], env["observations"]
        names = env["policy_joint_names"]
        if not isinstance(names, list) or len(names) != 12 or len(set(names)) != 12:
            raise ModelSelectionError("RCDog expects exactly 12 unique policy_joint_names")
        actuators = robot["actuators"]
        joint_arrays = {key: [] for key in ("kp", "kd", "effort_limits", "velocity_limits", "armature")}
        for name in names:
            matches = [cfg for cfg in actuators.values()
                       if any(re.fullmatch(pattern, name) for pattern in cfg["joint_names_expr"])]
            if len(matches) != 1:
                raise ModelSelectionError(f"Expected one actuator for {name}, got {len(matches)}")
            cfg = matches[0]
            for output, keys in {"kp": ("stiffness",), "kd": ("damping",),
                                 "effort_limits": ("effort_limit_sim", "effort_limit"),
                                 "velocity_limits": ("velocity_limit_sim", "velocity_limit"),
                                 "armature": ("armature",)}.items():
                value = next((cfg.get(key) for key in keys if cfg.get(key) is not None), None)
                joint_arrays[output].append(_per_joint(value, name, output))
        pcfg, aug = sensor["pattern_cfg"], sensor.get("augmentation", {})
        profile = _profile_path(aug.get("profile_path"), env_path)
        if aug.get("profile_path") and profile is None:
            raise ModelSelectionError(f"Cannot resolve sensor profile {aug['profile_path']}; copy it beside env.yaml.")
        observations = {key: obs[key] for key in (
            "angular_velocity_scale", "gravity_scale", "linear_command_scale", "angular_command_scale",
            "joint_position_scale", "joint_velocity_scale", "previous_action_scale", "enable_noise",
            "angular_velocity_noise", "gravity_noise", "joint_position_noise", "joint_velocity_noise")}
        observations["num_history"] = env["num_obs_hist"]
        result = {
            "schema_version": 1,
            "simulation": {"dt": env["sim"]["dt"], "decimation": env["decimation"]},
            "robot": {"joint_names": names,
                      "default_joint_positions": [_per_joint(robot["init_state"]["joint_pos"], n, "default position") for n in names],
                      **joint_arrays, "initial_base_height": robot["init_state"]["pos"][2],
                      "friction": env["terrain"]["physics_material"]["dynamic_friction"]},
            "observations": observations,
            "actions": {"scale": _action_scale_contract(env, names), "target_clip": list(env["action_target_clip"]),
                        **_joint_target_contract(env)},
            "sensor": {"position": sensor["offset"]["pos"], "quaternion": sensor["offset"]["rot"],
                       "azimuth_deg": pcfg["horizontal_fov_deg"], "elevation_deg": pcfg["vertical_fov_deg"],
                       "rows": pcfg["vertical_num_rays"], "cols": pcfg["horizontal_num_rays"],
                       "rays_per_cell": pcfg["rays_per_cell"], "min_range": sensor["min_distance"],
                       "max_range": sensor["observation_max_distance"], "cast_range": sensor["max_distance"],
                       "period": sensor["update_period"], "noise_std": env["lidar_noise_std"],
                       "variant": env["sensor_variant"], "profile_path": str(profile) if profile else None,
                       "missing_strength": aug.get("missing_strength", 0),
                       "missing_probability_cap": aug.get("missing_probability_cap", 0),
                       "correlated_block_size": aug.get("correlated_block_size", 1),
                       "frame_drop_probability": aug.get("frame_drop_probability", 0),
                       "latency_range_s": aug.get("latency_range_s", [0, 0]),
                       "depth_stack": env["num_depth_stack"], "depth_delay": env["depth_delay"],
                       "update_interval": env["depth_update_freq"]},
            "commands": {"max_vx": max(abs(v) for v in env["commands"]["lin_vel_x"]),
                         "max_vy": max(abs(v) for v in env["commands"]["lin_vel_y"]),
                         "max_wz": max(abs(v) for v in env["commands"]["ang_vel_z"])},
        }
        if profile:
            result["sensor"]["profile_data"] = json.loads(profile.read_text(encoding="utf-8"))
        if agent.get("empirical_normalization") or agent.get("policy", {}).get("actor_obs_normalization"):
            raise ModelSelectionError("This runtime requires an ONNX pair without additional observation normalization.")
        interval = agent.get("jepa", {}).get("update_interval", env["depth_update_freq"])
        if interval != env["depth_update_freq"]:
            raise ModelSelectionError("Estimator update interval differs from the depth update interval")
        if (env["obs_proprio_dim"], env["num_obs_hist"], env["num_depth_stack"],
            pcfg["vertical_num_rays"], pcfg["horizontal_num_rays"]) != (45, 10, 2, 25, 60):
            raise ModelSelectionError("Unsupported model dimensions; expected 450 proprio and 2x25x60 depth")
        # Reject NaN/Inf and ensure all inert YAML objects are JSON serializable.
        return json.loads(json.dumps(result, allow_nan=False))
    except KeyError as exc:
        raise ModelSelectionError(f"Training configuration {env_path} is missing required key {exc}") from exc


def load_runtime_config(model_dir_or_selected: Path | ModelSelection) -> dict:
    if isinstance(model_dir_or_selected, ModelSelection):
        selection = model_dir_or_selected
        for kind, expected in selection.params_hashes.items():
            if sha256_file(selection.params_paths[kind]) != expected:
                raise ModelSelectionError(f"Saved {kind} configuration changed after model selection; select again.")
        return extract_training_config(selection.params_paths["env"], selection.params_paths["agent"])
    directory = Path(model_dir_or_selected)
    normalized = directory / "training_config.json"
    if normalized.is_file():
        return json.loads(normalized.read_text(encoding="utf-8"))
    selection = select_model(directory, directory)
    return load_runtime_config(selection)


def snapshot_model(selection: ModelSelection, cache_root: Path) -> Path:
    """Copy one verified pair and its contract before a writer can replace them."""
    cache_root = Path(cache_root).expanduser().resolve()
    cache_root.mkdir(parents=True, exist_ok=True)
    expected = selection.hashes
    if _pair_hashes(selection.export_dir) != expected:
        raise ModelSelectionError("Selected ONNX files changed before snapshot; select again after the export finishes.")
    snapshot = Path(tempfile.mkdtemp(prefix=".snapshot-", dir=cache_root))
    try:
        for name in MODEL_FILES:
            shutil.copy2(selection.export_dir / name, snapshot / name)
        for kind, source in selection.params_paths.items():
            if not source.is_file():
                raise ModelSelectionError(f"Missing training configuration {source}; copy the run's params directory.")
            before = sha256_file(source)
            if kind in selection.params_hashes and before != selection.params_hashes[kind]:
                raise ModelSelectionError(f"Saved {kind} configuration changed after model selection; select again.")
            shutil.copy2(source, snapshot / f"{kind}.yaml")
            if sha256_file(snapshot / f"{kind}.yaml") != before or sha256_file(source) != before:
                raise ModelSelectionError(f"Training configuration changed during snapshot: {source}")
        # Resolve profiles using the original location before making the snapshot portable.
        config = load_runtime_config(selection)
        for kind, source in selection.params_paths.items():
            if sha256_file(source) != sha256_file(snapshot / f"{kind}.yaml"):
                raise ModelSelectionError(f"Training configuration changed during normalization: {source}")
        if config["sensor"].get("profile_data") is not None:
            profile = snapshot / "sensor_profile.json"
            profile.write_text(json.dumps(config["sensor"]["profile_data"], indent=2) + "\n", encoding="utf-8")
            config["sensor"]["profile_path"] = "sensor_profile.json"
        if _pair_hashes(snapshot) != expected or _pair_hashes(selection.export_dir) != expected:
            raise ModelSelectionError("ONNX files changed during snapshot; stop concurrent exporters and retry.")
        if selection.record_path is not None:
            current = _marked_selection(selection.export_dir)
            if current.hashes != expected or current.record_hash != selection.record_hash:
                raise ModelSelectionError("Play export record changed during snapshot; select again.")
            shutil.copy2(selection.record_path, snapshot / RECORD_FILENAME)
            if sha256_file(snapshot / RECORD_FILENAME) != selection.record_hash:
                raise ModelSelectionError("Play export record changed while being copied; select again.")
        (snapshot / "training_config.json").write_text(json.dumps(config, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if _pair_hashes(selection.export_dir) != expected:
            raise ModelSelectionError("ONNX files changed before snapshot manifest; stop concurrent exporters and retry.")
        (snapshot / "selection.json").write_text(json.dumps(selection.as_dict(), indent=2) + "\n", encoding="utf-8")
        target = cache_root / snapshot.name.removeprefix(".")
        os.replace(snapshot, target)
        return target
    except BaseException:
        shutil.rmtree(snapshot, ignore_errors=True)
        raise
