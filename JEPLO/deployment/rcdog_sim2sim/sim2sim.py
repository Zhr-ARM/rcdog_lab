#!/usr/bin/env python3
"""Launch RCDog in MuJoCo's native C++ Simulate window.

The first launch prepares an isolated, pinned runtime in this directory's
ignored build folder. It never activates the Isaac Sim Python environment.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import importlib.metadata
import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
REQUIREMENTS = ROOT / "requirements.txt"
CACHE = Path(os.environ.get("RCDOG_SIM2SIM_CACHE", ROOT / "build")).expanduser().resolve()


# sim2sim 速度配置：直接修改这里即可，命令行同名参数优先。
# max_vx/max_vy 为 m/s，max_wz 为 rad/s；按键目标 = 对应上限 × speed_scale。
# 各轴设为 0 可禁用，设为 None 沿用模型训练上限；数值可自行指定。
SIM2SIM_SPEED = {
    "max_vx": 0.30,        # W/S 前进、后退
    "max_vy": 0.6,       # A/D 左右横移
    "max_wz": 1.0,        # Q/E 左右转向
    "speed_scale": 1.0,   # 初始档位 0.1～1.0，1.0 表示直接使用上述速度
    "command": None,      # None 使用键盘；例如 [0.6, 0.0, 0.0] 使用固定速度
}


def ensure_runtime() -> None:
    """Re-exec into the project venv when the invoking Python differs."""
    wanted = {"mujoco": "3.3.7", "onnxruntime": "1.23.2", "glfw": "2.10.0",
              "numpy": "1.26.4", "PyYAML": "6.0.2"}
    try:
        ready = all(importlib.metadata.version(k) == v for k, v in wanted.items())
    except importlib.metadata.PackageNotFoundError:
        ready = False
    if ready:
        return
    venv = CACHE / "venv"
    python = venv / "bin" / "python"
    if not python.is_file():
        print(f"[SETUP] Creating isolated sim2sim runtime: {venv}", flush=True)
        subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True)
    if Path(sys.prefix).resolve() == venv.resolve():
        print("[SETUP] Installing pinned MuJoCo / ONNX Runtime dependencies.", flush=True)
        subprocess.run([str(python), "-m", "pip", "install", "-r", str(REQUIREMENTS)], check=True)
    # Clear Isaac's runtime hooks when launching from a training terminal.
    env = os.environ.copy()
    for name in ("PYTHONPATH", "PYTHONHOME", "LD_PRELOAD", "LD_LIBRARY_PATH"):
        env.pop(name, None)
    os.execve(str(python), [str(python), str(Path(__file__).resolve()), *sys.argv[1:]], env)


def validate_onnx(model_dir: Path, samples_dir: Path | None = None) -> dict:
    """Check named float32 interfaces and optionally recorded training outputs."""
    import numpy as np
    import onnxruntime as ort
    shapes = {
        "policy": ({"proprio_hist": [1, 450], "high_feat": [1, 512]}, {"actions": [1, 12]}),
        "sensor_estimator": ({"prop_hist": [1, 450], "depth_stack": [1, 2, 25, 60],
                              "hidden_in": [1, 512]},
                             {"feature": [1, 512], "hidden_out": [1, 512],
                              "depth_latent": [1, 64], "prop_hist_latent": [1, 32]}),
    }
    result = {}
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    for name, (inputs, outputs) in shapes.items():
        session = ort.InferenceSession(str(model_dir / f"{name}.onnx"), sess_options=options,
                                       providers=["CPUExecutionProvider"])
        for nodes, expected in ((session.get_inputs(), inputs), (session.get_outputs(), outputs)):
            actual = {node.name: node.shape for node in nodes}
            if actual != expected or any(node.type != "tensor(float)" for node in nodes):
                raise ValueError(f"{name} ONNX interface differs: {actual}, expected {expected}")
        samples = sorted((samples_dir / name).glob("sample_*.npz")) if samples_dir else []
        max_error = 0.0
        for sample in samples:
            with np.load(sample, allow_pickle=False) as case:
                feed = {key: case[key] for key in inputs}
                actual = session.run(list(outputs), feed)
                for key, value in zip(outputs, actual):
                    expected = case[key]
                    if value.shape != expected.shape or not np.allclose(value, expected, rtol=1e-4, atol=2e-5):
                        raise ValueError(f"ONNX differs from recorded outputs: {sample}, {key}. "
                                         "Regenerate test cases with the same checkpoint as the exported pair.")
                    max_error = max(max_error, float(np.max(np.abs(value - expected))))
        result[name] = {"inputs": inputs, "outputs": outputs, "samples_checked": len(samples),
                        "max_absolute_error": max_error}
    return result


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise argparse.ArgumentTypeError("speed values must be finite")
    return number


def resolve_keyboard_commands(training_limits: dict, *, max_vx: float | None = None,
                              max_vy: float | None = None, max_wz: float | None = None,
                              speed_scale: float = 0.5) -> dict:
    """Choose keyboard caps without changing the saved training contract."""
    if not math.isfinite(speed_scale) or not 0.1 <= speed_scale <= 1.0:
        raise ValueError("--speed-scale must be within [0.1, 1.0]")
    result = {"speed_scale": speed_scale}
    for key, requested in (("max_vx", max_vx), ("max_vy", max_vy), ("max_wz", max_wz)):
        value = float(training_limits[key] if requested is None else requested)
        option = "--" + key.replace("_", "-")
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"{option} must be finite and nonnegative")
        result[key] = value
    return result


def validate_fixed_command(command: list[float] | None) -> None:
    """Check the configured fixed command's shape and finite values."""
    if command is None:
        return
    if len(command) != 3:
        raise ValueError("--command requires VX VY WZ")
    for value in command:
        if not math.isfinite(value):
            raise ValueError("--command values must be finite")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, help="Exported pair or run directory; default: latest completed play export")
    parser.add_argument("--log-root", type=Path, default=PROJECT / "training/logs/rsl_rl/rcdog_loco")
    parser.add_argument("--terrain", default="robocon", choices=("robocon", "course", "flat", "boxes", "obstacles", "grid",
                        "stairs", "inverted_stairs", "slope", "inverted_slope", "wave", "gap"))
    parser.add_argument("--difficulty", type=float, default=.25)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--duration", type=float, default=0, help="Simulation seconds; 0 keeps the window open, headless defaults to 10")
    parser.add_argument("--speed-preset", choices=("normal", "obstacle"), default="normal",
                        help="normal keeps SIM2SIM_SPEED; obstacle uses gentler lateral and turning caps")
    parser.add_argument("--max-vx", type=_finite_float, help="Override preset keyboard forward/backward cap in m/s")
    parser.add_argument("--max-vy", type=_finite_float, help="Override preset keyboard lateral cap in m/s")
    parser.add_argument("--max-wz", type=_finite_float, help="Override preset keyboard yaw-rate cap in rad/s")
    parser.add_argument("--speed-scale", type=_finite_float, help="Override preset initial keyboard gear in [0.1,1.0]")
    parser.add_argument("--command", type=_finite_float, nargs=3, default=SIM2SIM_SPEED["command"], metavar=("VX", "VY", "WZ"), help="Fixed command instead of keyboard; independent of keyboard caps and speed scale")
    parser.add_argument("--no-noise", action="store_true", help="Disable observation/sensor noise for diagnosis")
    parser.add_argument("--no-velocity-limits", action="store_true", help="Diagnose dynamics without the saved PhysX joint speed bounds")
    parser.add_argument("--validate-onnx", action="store_true", help="Also compare available test_cases/*.npz against ONNX")
    parser.add_argument("--prepare-only", action="store_true", help="Select/snapshot models, validate interfaces and compile the MJCF, then exit")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--screenshot", type=Path, help="Save the native window on timed exit; requires --duration")
    parser.add_argument("--max-points", type=int, default=2200)
    parser.add_argument("--inference-threads", type=int, default=2)
    args = parser.parse_args()
    # 显式速度参数优先；未指定时才使用所选预设。
    speed_defaults = SIM2SIM_SPEED if args.speed_preset == "normal" else {
        "max_vx": 0.35, "max_vy": 0.12, "max_wz": 0.4, "speed_scale": 1.0,
    }
    for name in ("max_vx", "max_vy", "max_wz", "speed_scale"):
        if getattr(args, name) is None:
            setattr(args, name, speed_defaults[name])
    if any(value is not None and (not math.isfinite(value) or value < 0.0) for value in (args.max_vx, args.max_vy, args.max_wz)):
        parser.error("--max-vx/--max-vy/--max-wz must be finite and nonnegative (0 disables an axis)")
    if not 0.1 <= args.speed_scale <= 1.0:
        parser.error("--speed-scale must be within [0.1, 1.0]")
    if not 0 <= args.difficulty <= 1:
        parser.error("--difficulty must be within [0,1]")
    if args.duration < 0 or args.max_points < 0 or args.inference_threads < 1:
        parser.error("duration/max-points must be nonnegative and inference-threads positive")
    if args.screenshot and (args.headless or args.duration <= 0):
        parser.error("--screenshot needs a graphical run with positive --duration")
    ensure_runtime()
    from models import select_model, snapshot_model, load_runtime_config
    from scene import build_scene
    from build_native import ensure_native
    import mujoco

    selected = select_model(args.log_root, args.model_dir)
    for warning in selected.warnings:
        print(f"[MODEL] {warning}", flush=True)
    snapshot = snapshot_model(selected, CACHE / "models")
    config = load_runtime_config(snapshot)
    try:
        keyboard = resolve_keyboard_commands(config["commands"], max_vx=args.max_vx,
                                            max_vy=args.max_vy, max_wz=args.max_wz,
                                            speed_scale=args.speed_scale)
        validate_fixed_command(args.command)
    except ValueError as exc:
        parser.error(str(exc))
    stamp = datetime.now().astimezone().strftime("%Y-%m-%d_%H-%M-%S")
    output = (args.output_dir or PROJECT / "training/logs/rcdog_sim2sim" / f"{stamp}_{os.getpid()}").expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    scene = build_scene(output / "scene.xml", args.terrain, args.difficulty, args.seed, config)
    model = mujoco.MjModel.from_xml_path(scene["xml_path"])
    if (model.nq, model.nv, model.nu) != (19, 18, 12):
        raise ValueError(f"Unexpected RCDog dimensions: nq={model.nq}, nv={model.nv}, nu={model.nu}")
    validation = validate_onnx(snapshot, selected.export_dir / "test_cases" if args.validate_onnx else None)
    if args.validate_onnx and not all(row["samples_checked"] for row in validation.values()):
        raise ValueError("No test samples for both models. Run play.py --student --onnx_test_samples 10 for the selected checkpoint.")
    (output / "onnx_validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    config["paths"] = {"scene_xml": scene["xml_path"], "policy": str(snapshot / "policy.onnx"),
                       "sensor_estimator": str(snapshot / "sensor_estimator.onnx"), "output_dir": str(output)}
    config["scene"] = scene
    config["selection"] = selected.as_dict()
    config["runtime"] = {"headless": args.headless, "duration": args.duration or (10 if args.headless else 0),
                         "command": args.command, "keyboard": keyboard, "seed": args.seed, "observation_noise": not args.no_noise,
                         "sensor_noise": not args.no_noise, "max_points": args.max_points,
                         "velocity_limits": not args.no_velocity_limits,
                         "inference_threads": args.inference_threads,
                         "screenshot": str(args.screenshot.expanduser().resolve()) if args.screenshot else ""}
    if args.screenshot:
        args.screenshot.expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
    runtime_json = output / "runtime.json"
    runtime_json.write_text(json.dumps(config, indent=2, allow_nan=False) + "\n")
    print(f"[MODEL] Run: {selected.run_dir.name}\n[MODEL] Checkpoint: {selected.source_checkpoint or 'unknown (legacy export)'}\n"
          f"[MODEL] Exported: {selected.exported_at or 'legacy file mtime'}\n[MODEL] Pair: {selected.export_dir}\n"
          f"[SCENE] {args.terrain}, difficulty={args.difficulty}, seed={args.seed}\n[OUTPUT] {output}", flush=True)
    if args.command is None:
        print(f"[COMMAND] Keyboard caps: vx={keyboard['max_vx']} m/s, vy={keyboard['max_vy']} m/s, "
              f"wz={keyboard['max_wz']} rad/s; initial gear={keyboard['speed_scale']:.0%}", flush=True)
    else:
        print(f"[COMMAND] Fixed VX/VY/WZ={args.command}; keyboard caps and gear are inactive", flush=True)
    if args.prepare_only:
        print("[OK] Models, configuration, interfaces and MJCF are ready.", flush=True)
        return 0
    executable = ensure_native(CACHE, python_executable=sys.executable)
    env = os.environ.copy()
    if not args.headless and not (env.get("DISPLAY") or env.get("WAYLAND_DISPLAY")):
        raise ValueError("No desktop display is available. Run in a desktop terminal or use --headless.")
    return subprocess.call([str(executable), "--config", str(runtime_json)], env=env)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        raise SystemExit(1)
