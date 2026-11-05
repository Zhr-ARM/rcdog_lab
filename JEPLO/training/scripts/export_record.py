"""Record the provenance of a completed play export without importing Isaac Sim."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile


MODEL_FILES = ("policy.onnx", "sensor_estimator.onnx")
RECORD_FILENAME = "play_export.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_hashes(export_dir: Path) -> dict[str, str]:
    export_dir = Path(export_dir)
    result = {}
    for name in MODEL_FILES:
        path = export_dir / name
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Incomplete ONNX export: missing or empty {path}")
        result[name] = sha256_file(path)
    return result


def _atomic_json(path: Path, record: dict) -> Path:
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                         prefix=".play-export-", suffix=".json", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(record, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return path


def mark_play_export_in_progress(export_dir: Path) -> Path:
    """Prevent a partially replaced pair from entering the unmarked legacy path."""
    export_dir = Path(export_dir).resolve()
    export_dir.mkdir(parents=True, exist_ok=True)
    return _atomic_json(export_dir / RECORD_FILENAME,
                        {"schema_version": 1, "producer": "play", "status": "in_progress"})


def write_play_export_record(
    export_dir: Path,
    source_checkpoint: Path,
    *,
    env_path: Path | None = None,
    agent_path: Path | None = None,
    expected_hashes: dict[str, str] | None = None,
    exported_at: str | None = None,
) -> Path:
    """Atomically publish a marker only after both installed files match the export.

    Pass hashes computed in the staging directory to prevent a concurrent trainer
    from being mistaken for the play process that produced this export.
    """
    export_dir = Path(export_dir).resolve()
    source_checkpoint = Path(source_checkpoint).resolve()
    if not source_checkpoint.is_file():
        raise ValueError(f"Source checkpoint does not exist: {source_checkpoint}")
    hashes = model_hashes(export_dir)
    if expected_hashes is not None and hashes != expected_hashes:
        raise RuntimeError("ONNX files changed during play export; stop the writer and export again.")
    params_dir = source_checkpoint.parent / "params"
    params_paths = {"env": Path(env_path or params_dir / "env.yaml").resolve(),
                    "agent": Path(agent_path or params_dir / "agent.yaml").resolve()}
    for kind, path in params_paths.items():
        if not path.is_file():
            raise ValueError(f"Cannot record play export without saved {kind} configuration: {path}")
    params_hashes = {kind: sha256_file(path) for kind, path in params_paths.items()}
    record = {
        "schema_version": 1,
        "producer": "play",
        "status": "complete",
        "exported_at": exported_at or datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "source_checkpoint": os.path.relpath(source_checkpoint, export_dir),
        "files": {name: {"sha256": hashes[name], "size_bytes": (export_dir / name).stat().st_size}
                  for name in MODEL_FILES},
        "params": {kind: os.path.relpath(path, export_dir) for kind, path in params_paths.items()},
        "params_hashes": params_hashes,
    }
    record_path = export_dir / RECORD_FILENAME
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=export_dir,
                                         prefix=".play-export-", suffix=".json", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(record, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        if model_hashes(export_dir) != hashes:
            raise RuntimeError("ONNX files changed before recording play export; export again.")
        if any(sha256_file(path) != params_hashes[kind] for kind, path in params_paths.items()):
            raise RuntimeError("Saved training parameters changed before recording play export; export again.")
        os.replace(temporary, record_path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return record_path
