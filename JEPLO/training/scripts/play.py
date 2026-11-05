# This file is part of JEPLO: Joint-Embedding Predictive Learning for LiDAR-Based Legged Locomotion
#
# Copyright (c) 2026 Qihao Yuan
#
# Developer: Qihao Yuan <qihao.yuan@rug.nl>
#
# For commercial use, please contact me at <qihao.yuan@rug.nl> or Kailai Li at <kailai.li@liu.se>.
#
# This file is subject to the terms and conditions outlined in the 'LICENSE' file,
# which is included as part of this source code package.

# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Launch Isaac Sim Simulator first."""

import argparse
import json
import os
import traceback

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--task", type=str, default=None)
parser.add_argument("--video", action="store_true", default=False)
parser.add_argument("--video_length", type=int, default=200)
parser.add_argument("--disable_fabric", action="store_true", default=False)
parser.add_argument("--num_envs", type=int, default=3)
parser.add_argument("--terrain-mode", "--terrain_mode", choices=("flat", "rough", "mixed"), default=None)
parser.add_argument("--terrain", default=None,
                    help="RCDog: flat, gravel, ramp_up, ramp_down, stairs, blocks, gap_combo, wall, bridge, stepping_stones or tires.")
parser.add_argument("--terrain-level", type=int, default=None,
                    help="Hold RCDog playback at difficulty L0 through L5.")
parser.add_argument("--entry-yaw", type=float, default=None, help="RCDog stones/tires: fixed entry yaw relative to the route, in degrees.")
parser.add_argument("--entry-offset", type=float, default=None, help="RCDog stones/tires: fixed lateral entry offset in meters.")
parser.add_argument("--student", action="store_true", help="Play the student branch instead of the teacher.")
parser.add_argument("--evaluate-stones", action="store_true",
                    help="Evaluate one RCDog branch at each of L0-L4, then exit without exporting.")
parser.add_argument("--eval-branch", choices=("student", "teacher"), default="student",
                    help="Policy branch for --evaluate-stones; automatic evaluations keep the student default.")
parser.add_argument("--eval-episodes", type=int, default=32, help="First episodes per level in --evaluate-stones mode.")
parser.add_argument("--eval-output", default=None, help="JSON output path for --evaluate-stones.")
parser.add_argument("--eval-speed", type=float, default=0.35, help="Fixed target speed in m/s for --evaluate-stones.")
parser.add_argument("--eval-control", choices=("body_forward", "waypoint"), default="body_forward",
                    help="Stone evaluation: constant body-frame forward command or native waypoint control.")
parser.add_argument("--student_env_ratio", type=float, default=None, help="Fraction of CTS environments using student actions.")
parser.add_argument("--onnx_test_samples", type=int, default=0)
parser.add_argument("--onnx_test_sample_probability", type=float, default=0.05)
parser.add_argument("--onnx_test_seed", type=int, default=None)
parser.add_argument("--onnx_test_log_interval", type=int, default=25)

# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)

# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
task_explicit = args_cli.task is not None
args_cli.task = args_cli.task or os.environ.get("RCDOG_DEFAULT_TASK", "RCDog-Stage1-Flat")

if args_cli.evaluate_stones:
    if not task_explicit:
        args_cli.task = "RCDog-Stage4-Precision"
    args_cli.student = args_cli.eval_branch == "student"
    args_cli.headless = True
    args_cli.enable_cameras = False
    args_cli.video = False
    args_cli.onnx_test_samples = 0
    args_cli.num_envs = 5 * args_cli.eval_episodes
    args_cli.terrain = "stepping_stones"
    args_cli.terrain_mode = "rough"
    args_cli.terrain_level = None
    args_cli.entry_offset = None

# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

if args_cli.onnx_test_samples > 0:
    args_cli.enable_cameras = True
    print(f"[INFO] ONNX test case export enabled: {args_cli.onnx_test_samples} samples per model.")
    print("[INFO] Cameras enabled for depth image capture.")

# set task name
task_name = args_cli.task
print("=" * 50)
print("Playing locomotion policy.")
print("=" * 50)

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Start playing after the app is launched."""

import asyncio
import time

import go2_parkour.tasks  # noqa: F401

if task_name.startswith("RCDog-"):
    import rcdog_parkour.tasks  # noqa: F401

import gymnasium as gym
import torch
from isaaclab.envs.ui import BaseEnvWindow
from isaaclab.utils.dict import print_dict
from isaaclab_tasks.utils import get_checkpoint_path, parse_env_cfg
from go2_parkour.rsl_rl_wrapper import RslRlVecEnvWrapper
from go2_parkour.tasks.go2_loco_env_window import Go2LocoEnvWindow
from rsl_rl.runners.on_policy_runner_teacher_cts import OnPolicyRunnerTeacherCTS


def setup_native_viewer_window(raw_env):
    """Expose the official viewer controls after the playback scene is ready."""
    import omni.ui as ui
    from omni.kit.menu.utils import MenuItemDescription, add_menu_items

    def show_window(*_):
        window = ui.Workspace.get_window("IsaacLab")
        if window is None:
            return
        window.visible = True
        property_window = ui.Workspace.get_window("Property")
        if property_window is not None:
            window.dock_in(property_window, ui.DockPosition.SAME)
        window.dock_tab_bar_enabled = True
        window.dock_tab_bar_visible = True
        window.focus()

    menu_items = [MenuItemDescription(name="IsaacLab", onclick_fn=show_window)]
    add_menu_items(menu_items, "Window")

    async def reveal_after_layout():
        for _ in range(3):
            await raw_env.sim.app.next_update_async()
        show_window()
        await raw_env.sim.app.next_update_async()
        window = ui.Workspace.get_window("IsaacLab")
        if window is None:
            return
        window.focus()
        for _ in range(3):
            await raw_env.sim.app.next_update_async()
        print(
            f"[INFO] Window > IsaacLab: visible={window.visible}, "
            f"docked={window.docked}, selected={window.is_selected_in_dock()}. "
            f"Viewer Settings > Environment Index: 1-{raw_env.num_envs}"
        )

    return menu_items, asyncio.ensure_future(reveal_after_layout())


def evaluate_stones(env, runner, checkpoint):
    """Measure first episodes with the same five-level protocol used for model comparison."""
    import json
    from pathlib import Path
    from isaaclab.utils import math as math_utils

    raw = env.unwrapped
    per_level = args_cli.eval_episodes
    levels = torch.arange(5, device=raw.device).repeat_interleave(per_level)
    raw._ui_terrain_levels.copy_(levels)
    raw._terrain.terrain_levels.copy_(levels)
    raw.common_step_counter = 25000 * raw.cfg.rewards.curriculum_steps_per_iteration
    original_geometry = raw._set_route_geometry

    def fixed_directions(env_ids):
        original_geometry(env_ids)
        reverse = env_ids % 2 == 1
        changed = env_ids[raw._route_reversed[env_ids] != reverse]
        raw._env_goals[changed] = raw._env_goals[changed].flip(1)
        raw._route_reversed[env_ids] = reverse

    original_speed = raw._reset_speed

    def fixed_speed(masks=None):
        original_speed(masks)
        speed = (raw.episode_length_buf * raw.step_dt >= warmup_s) * args_cli.eval_speed
        if masks is None:
            raw._cmd_speed[:, 0] = speed
        else:
            ids = masks.reshape(-1)
            raw._cmd_speed[ids, 0] = speed[ids]

    raw._set_route_geometry = fixed_directions
    raw._reset_speed = fixed_speed
    control = args_cli.eval_control
    branch = args_cli.eval_branch
    warmup_s = 1.0
    original_reset = raw._reset_idx
    original_pre = raw._pre_physics_step

    def evaluation_reset(env_ids):
        original_reset(env_ids)
        ids = raw._robot._ALL_INDICES if env_ids is None else env_ids
        raw._forward_intent[ids] = control == "body_forward"
        raw._cmd_heading_offset[ids] = 0.0
        raw._cmd_lin_vel[ids] = 0.0
        raw._cmd_ang_vel[ids] = 0.0
        if args_cli.entry_yaw is not None:
            pose = raw._robot.data.root_state_w[ids, :7].clone()
            roll, pitch, _ = math_utils.euler_xyz_from_quat(pose[:, 3:7])
            tangent = raw._env_goals[ids, -1, :2] - raw._env_goals[ids, 0, :2]
            yaw = torch.atan2(tangent[:, 1], tangent[:, 0]) + args_cli.entry_yaw * torch.pi / 180
            pose[:, 3:7] = math_utils.quat_from_euler_xyz(roll, pitch, yaw)
            raw._robot.write_root_pose_to_sim(pose, env_ids=ids)

    def evaluation_pre(actions):
        # The current policy action consumed the preceding observation's command.
        previous_linear = raw._cmd_lin_vel.clone()
        previous_angular = raw._cmd_ang_vel.clone()
        warming_up = raw.episode_length_buf * raw.step_dt < warmup_s
        speed = (~warming_up) * args_cli.eval_speed
        raw._cmd_speed[:, 0] = speed
        original_pre(actions)
        raw._cmd_speed[:, 0] = speed
        if control == "body_forward":
            target = torch.zeros_like(previous_linear)
            target[:, 0] = args_cli.eval_speed
            target[warming_up] = 0.0
            linear_step = raw.cfg.commands.linear_command_acceleration * raw.step_dt
            angular_step = raw.cfg.commands.angular_command_acceleration * raw.step_dt
            raw._cmd_lin_vel.copy_(previous_linear + (target - previous_linear).clamp(
                -linear_step, linear_step))
            raw._cmd_ang_vel.copy_(previous_angular + (-previous_angular).clamp(
                -angular_step, angular_step))
        raw._cmd_lin_vel[warming_up] = 0.0
        raw._cmd_ang_vel[warming_up] = 0.0

    raw._reset_idx = evaluation_reset
    raw._pre_physics_step = evaluation_pre
    seen = torch.zeros(raw.num_envs, dtype=torch.bool, device=raw.device)
    ground_events = torch.zeros(raw.num_envs, dtype=torch.long, device=raw.device)
    episodes = []
    original_dones = raw._get_dones

    def capture_episode():
        died, timed_out = original_dones()
        active = ~seen
        ground_events.add_((raw._stone_single_ground_contact & active).long())
        finished = (died | timed_out) & active
        if not finished.any():
            return died, timed_out

        xy, sole_z = raw._foot_soles()
        forces = raw._contact_sensor.data.net_forces_w[:, raw._feet_ids_cs]
        force_norm = torch.linalg.vector_norm(forces, dim=-1)
        contact = forces[..., 2] > raw.cfg.rewards.gait_contact_on_force_n
        bounds = raw._obstacle_bounds[:, None]
        ground = contact & (sole_z < 0.025)
        ground &= (xy[..., 0] > bounds[..., 0]) & (xy[..., 0] < bounds[..., 1])
        two_ground = ground.sum(1) >= 2
        distance, _ = raw._route_distance_and_progress()
        outside = distance > raw._route_half_width
        settings = raw.cfg.terrain_settings
        fall = raw._route_fall_time >= settings.fall_hold_s
        stall = raw._route_stall_time >= settings.stall_timeout_s
        roll, pitch, _ = math_utils.euler_xyz_from_quat(raw._robot.data.root_quat_w)
        signed_roll, signed_pitch = math_utils.wrap_to_pi(roll), math_utils.wrap_to_pi(pitch)
        roll, pitch = signed_roll.abs(), signed_pitch.abs()
        root_xy = raw._robot.data.root_pos_w[:, :2]
        start_xy, end_xy = raw._env_goals[:, 0, :2], raw._env_goals[:, -1, :2]
        tangent = end_xy - start_xy
        tangent = tangent / tangent.norm(dim=1, keepdim=True)
        normal = torch.stack((-tangent[:, 1], tangent[:, 0]), dim=1)
        signed_remaining = ((end_xy - root_xy) * tangent).sum(1)
        cross_track = ((root_xy - start_xy) * normal).sum(1)
        obstacle_clear = (raw._stone_contacts.all(1) & raw._stone_exit_contact
                          & raw._discrete_entered & raw._discrete_crossed)
        hard = ((roll > raw.cfg.terminations.max_roll_rad)
                | (pitch > raw.cfg.terminations.max_pitch_rad)
                | (raw._robot.data.root_pos_w[:, 2] < raw.cfg.terminations.minimum_world_height_m))
        if raw.cfg.terminations.base_contact_force_n is not None:
            base_forces = raw._contact_sensor.data.net_forces_w_history[:, :, raw._base_id_cs]
            hard |= (torch.linalg.vector_norm(base_forces, dim=-1).amax(dim=(1, 2))
                     > raw.cfg.terminations.base_contact_force_n)
        for index in finished.nonzero().flatten().tolist():
            success = bool(raw._route_success[index])
            count = int(ground_events[index])
            episodes.append({
                "env": index, "level": int(levels[index]), "branch": branch,
                "reverse": bool(raw._route_reversed[index]),
                "success": success, "zero_ground_success": success and not bool(raw._stone_touched_ground[index]),
                "ground_events": count,
                "obstacle_clear": bool(obstacle_clear[index]),
                "clean_obstacle_clear": bool(obstacle_clear[index]) and not bool(raw._stone_touched_ground[index]),
                "root_xy": root_xy[index].tolist(), "end_xy": end_xy[index].tolist(),
                "signed_remaining": float(signed_remaining[index]),
                "cross_track": float(cross_track[index]),
                "roll_rad": float(signed_roll[index]), "pitch_rad": float(signed_pitch[index]),
                "foot_xy_world": xy[index].tolist(),
                "foot_sole_z_m": sole_z[index].tolist(),
                "foot_net_fz_n": forces[index, :, 2].tolist(),
                "foot_force_norm_n": force_norm[index].tolist(),
                "covered": int(raw._stone_contacts[index].sum()),
                "exit_platform": bool(raw._stone_exit_contact[index]),
                "entered": bool(raw._discrete_entered[index]),
                "crossed": bool(raw._discrete_crossed[index]),
                "duration_s": float(raw.episode_length_buf[index]) * raw.step_dt,
                "two_ground": bool(two_ground[index]),
                "outside": bool(outside[index]), "fall": bool(fall[index]),
                "stall": bool(stall[index]), "hard": bool(hard[index]),
                "true_timeout": bool(timed_out[index]) and not success,
                "unexplained": bool(died[index]) and not bool(
                    two_ground[index] | outside[index] | fall[index] | stall[index] | hard[index]),
            })
        seen.logical_or_(finished)
        return died, timed_out

    raw._get_dones = capture_episode
    with torch.inference_mode():
        obs, extras = env.reset()
        policy = (runner.get_inference_policy(device=raw.device) if branch == "student" else
                  runner.get_teacher_inference_policy(device=raw.device))
        for _ in range(raw.max_episode_length + 1):
            actions = policy(obs, extras) if branch == "student" else policy(obs)
            obs, _, dones, extras = env.step(actions)
            if branch == "student":
                policy.reset(dones.bool())
            if seen.all():
                break

    summary = []
    for level in range(5):
        rows = [row for row in episodes if row["level"] == level]
        successes = sum(row["success"] for row in rows)
        zero_ground = sum(row["zero_ground_success"] for row in rows)
        row = {
            "name": f"{branch}_L{level}_{control}", "branch": branch, "level": level,
            "yaw": args_cli.entry_yaw or 0.0, "mode": control, "n": len(rows),
            "successes": successes, "success_rate": successes / len(rows),
            "zero_ground_successes": zero_ground,
            "zero_ground_success_rate": zero_ground / len(rows),
            "obstacle_clears": sum(item["obstacle_clear"] for item in rows),
            "obstacle_clear_rate": sum(item["obstacle_clear"] for item in rows) / len(rows),
            "clean_obstacle_clears": sum(item["clean_obstacle_clear"] for item in rows),
            "clean_obstacle_clear_rate": sum(item["clean_obstacle_clear"] for item in rows) / len(rows),
            "mean_ground_events": sum(item["ground_events"] for item in rows) / len(rows),
            "mean_covered": sum(item["covered"] for item in rows) / len(rows),
            "mean_duration_s": sum(item["duration_s"] for item in rows) / len(rows),
        }
        for reason in ("two_ground", "outside", "fall", "stall", "hard", "true_timeout", "unexplained"):
            row[reason] = sum(item[reason] for item in rows)
        for direction, reverse in (("forward", False), ("reverse", True)):
            selected = [item for item in rows if item["reverse"] == reverse]
            row[f"{direction}_n"] = len(selected)
            row[f"{direction}_successes"] = sum(item["success"] for item in selected)
        summary.append(row)
    output = (Path(args_cli.eval_output) if args_cli.eval_output else
              Path(checkpoint).parent / "evaluation" / f"stones_{branch}_{Path(checkpoint).stem}.json")
    result = {
        "checkpoint": os.path.relpath(checkpoint, output.parent),
        "completed_iterations": int(runner.current_learning_iteration),
        "seed": 103, "speed_mps": args_cli.eval_speed, "per_group": per_level,
        "push_enabled": False, "noise_enabled": bool(raw.cfg.observations.enable_noise),
        "other_randomization": "same as current play",
        "samples": "first complete episode per environment; alternating forward/reverse",
        "eval_branch": branch, "eval_control": control, "warmup_s": warmup_s, "entry_yaw_deg": args_cli.entry_yaw,
        "angles": "fixed root yaw after reset; no route augmentation or heading offset",
        "finish_rule": ("physical_exit_and_upright_hold" if control == "body_forward" else
                        "waypoint_endpoint_and_upright_hold"),
        "ground_contact_rule": "positive_vertical_force",
        "stone_top_sizes_m": list(raw.cfg.terrain.terrain_generator.sub_terrains[
            "robocon_stepping_stones"].stone_top_sizes),
        "min_score": min(row["zero_ground_success_rate"] for row in summary),
        "score": sum(row["zero_ground_success_rate"] for row in summary) / 5,
        "success_score": sum(row["success_rate"] for row in summary) / 5,
        "summary": summary, "episodes": sorted(episodes, key=lambda row: row["env"]),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    os.replace(temporary, output)
    print(f"[INFO] Stone evaluation: score={result['score']:.4f}, JSON={output}")


def restore_snapshot_fields(target, saved):
    """Restore saved data into existing config objects without resolving saved callables."""
    for key, value in saved.items():
        if key.startswith("_") or not (key in target if isinstance(target, dict) else hasattr(target, key)):
            continue
        current = target[key] if isinstance(target, dict) else getattr(target, key)
        if callable(current):
            continue
        if key in {"usd_path", "profile_path", "sensor_profile_path"} and isinstance(value, str):
            if not os.path.isabs(value):
                from pathlib import Path
                value = str(Path(__file__).resolve().parents[1] / value)
        if isinstance(value, dict):
            if isinstance(current, dict) or hasattr(current, "__dict__"):
                if key == "sub_terrains" and isinstance(current, dict):
                    for name in set(current) - set(value):
                        del current[name]
                restore_snapshot_fields(current, value)
            continue
        if isinstance(value, list):
            if not isinstance(current, (list, tuple)):
                continue
            if any(isinstance(item, dict) for item in value):
                for member, saved_member in zip(current, value):
                    if isinstance(saved_member, dict) and (isinstance(member, dict) or hasattr(member, "__dict__")):
                        restore_snapshot_fields(member, saved_member)
                continue
            value = tuple(value) if isinstance(current, tuple) else value
        elif value is not None and not isinstance(value, (str, int, float, bool)):
            continue
        elif value is not None and current is not None and not isinstance(current, (str, int, float, bool)):
            continue
        if isinstance(target, dict):
            target[key] = value
        else:
            setattr(target, key, value)


def main():
    global task_name
    if args_cli.onnx_test_samples > 0 and not args_cli.student:
        raise ValueError("--onnx_test_samples requires --student.")

    # Resolve the checkpoint first so a saved run can select its original stage.
    agent_cfg = cli_args.parse_rsl_rl_cfg(task_name, args_cli)
    if task_name.startswith("RCDog-"):
        if args_cli.load_run is None:
            agent_cfg.load_run = agent_cfg.run_name
        if args_cli.checkpoint is None:
            agent_cfg.load_checkpoint = r"model_[0-9]+[.]pt"
    log_root_path = os.path.abspath(os.path.join(
        os.path.dirname(__file__), "..", "logs", "rsl_rl",
        args_cli.experiment_name or agent_cfg.experiment_name,
    ))
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
    log_dir = os.path.dirname(resume_path)
    print(f"resume path: {resume_path}")
    print(f"log dir: {log_dir}")
    stage_path = os.path.join(log_dir, "params", "stage.json")
    stage_record = None
    if os.path.isfile(stage_path):
        with open(stage_path) as stream:
            stage_record = json.load(stream)
        if not task_explicit:
            task_name = args_cli.task = stage_record["task_name"]
            if task_name.startswith("RCDog-"):
                import rcdog_parkour.tasks  # noqa: F401
            agent_cfg = cli_args.parse_rsl_rl_cfg(task_name, args_cli)

    # Build registered config objects, then restore this run's saved numerical settings.
    env_cfg = parse_env_cfg(
        task_name,
        device=args_cli.device,
        num_envs=args_cli.num_envs,
        use_fabric=not args_cli.disable_fabric,
    )
    if stage_record and task_name == stage_record["task_name"]:
        from rcdog_parkour.tasks.rcdog_terrain_cfg import terrain_catalog
        saved_terrains = stage_record.get("environment", {}).get("terrain_settings", {}).get("rough", {}).get("sub_terrains", {})
        catalog = terrain_catalog()
        env_cfg.terrain_settings.rough.sub_terrains = {
            name: catalog[name] for name in saved_terrains
        }
        restore_snapshot_fields(env_cfg, stage_record.get("environment", {}))
        restore_snapshot_fields(agent_cfg, stage_record.get("agent", {}))
        agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
        env_cfg.scene.num_envs = args_cli.num_envs
        if args_cli.device is not None:
            env_cfg.sim.device = args_cli.device
        print(f"[INFO] Restored saved stage: {stage_record['stage_name']} ({task_name})")
    if args_cli.evaluate_stones:
        env_cfg.seed = agent_cfg.seed = 103
    if task_name.startswith("RCDog-"):
        from rcdog_parkour.tasks.rcdog_terrain_cfg import apply_terrain_mode
        if args_cli.terrain_mode is not None:
            env_cfg.terrain_mode = args_cli.terrain_mode
        if args_cli.terrain is not None:
            env_cfg.terrain_mode = "flat" if args_cli.terrain == "flat" else "rough"
        env_cfg.terrain_settings.play_terrain = args_cli.terrain
        env_cfg.terrain_settings.play_level = args_cli.terrain_level
        env_cfg.commands.play_entry_yaw_deg = None if args_cli.evaluate_stones else args_cli.entry_yaw
        env_cfg.commands.play_entry_offset_m = args_cli.entry_offset
        if args_cli.evaluate_stones:
            env_cfg.commands.play_control = args_cli.eval_control
            # Keep benchmark geometry fixed while training uses wider early rows.
            if "robocon_stepping_stones" not in env_cfg.terrain_settings.rough.sub_terrains:
                from rcdog_parkour.tasks.rcdog_terrain_cfg import terrain_catalog
                env_cfg.terrain_settings.rough.sub_terrains["robocon_stepping_stones"] = terrain_catalog()["robocon_stepping_stones"]
            env_cfg.terrain_settings.rough.sub_terrains["robocon_stepping_stones"].stone_top_sizes = (0.20,) * 6
        apply_terrain_mode(env_cfg)

    if task_name.startswith("RCDog-"):
        from rcdog_parkour.tasks.mdp.joint_targets import restore_saved_joint_target_contract
        restore_saved_joint_target_contract(env_cfg, os.path.join(log_dir, "params", "env.yaml"))
        print(f"[INFO] Saved joint target limiter factor: {env_cfg.joint_target_limit_factor}")

    # update env cfg
    env_cfg.is_play_env = True
    if task_name == "Unitree-Go2-Locomotion":
        env_cfg.ui_window_class_type = Go2LocoEnvWindow
    elif task_name.startswith("RCDog-"):
        env_cfg.ui_window_class_type = BaseEnvWindow
        env_cfg.viewer.origin_type = "world"
        env_cfg.viewer.eye = (-1.0, -2.0, 1.2)
        env_cfg.viewer.lookat = (0.0, 0.0, 0.1)
    env_cfg.events.randomize_push_robot = None
    if args_cli.evaluate_stones:
        env_cfg.ui_window_class_type = None

    # create the environment
    env = gym.make(task_name, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    raw_env = env.unwrapped
    if task_name.startswith("RCDog-"):
        # Let Isaac Lab's native viewer select and follow each robot.
        raw_env._track_camera = False
        if raw_env._window is not None:
            follow_model = raw_env._window.ui_window_elements["viewer_follow"]
            robot_option = raw_env._window._viewer_assets_options.index("robot")
            follow_model.get_item_value_model().set_value(robot_option)
        print("[INFO] Native Viewer Settings: select Environment Index to inspect each terrain.")
        for index, name in enumerate(raw_env._env_terrain_names[:, -1]):
            print(f"[INFO] Environment Index {index + 1}: {name}")

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    # load previously trained model
    train_cfg = agent_cfg.to_dict()
    if args_cli.student_env_ratio is not None:
        train_cfg["algorithm"]["student_env_ratio"] = args_cli.student_env_ratio
    train_cfg["task_name"] = task_name
    print("=" * 50)
    print("CTS checkpoint playback enabled.")
    print(f"  branch: {'student' if args_cli.student else 'teacher'}")
    print("=" * 50)

    ppo_runner = OnPolicyRunnerTeacherCTS(
        env,
        train_cfg,
        log_dir=None,
        device=agent_cfg.device,
    )
    ppo_runner.load(resume_path, load_optimizer=False)

    if args_cli.evaluate_stones:
        evaluate_stones(env, ppo_runner, resume_path)
        env.close()
        simulation_app.close()
        return

    # export policy to onnx
    export_succeeded = False
    export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
    if args_cli.student:
        print("\n\nExporting the CTS student policy and sensor estimator: [ONNX]")
        try:
            import tempfile
            from pathlib import Path
            from export_record import MODEL_FILES, mark_play_export_in_progress, model_hashes, write_play_export_record

            if task_name.startswith("RCDog-"):
                # Publish a matched pair only after both staged ONNX exports finish.
                with tempfile.TemporaryDirectory(prefix=".play-export-", dir=log_dir) as staging_dir:
                    ppo_runner.export_policy_onnx(staging_dir)
                    hashes = model_hashes(Path(staging_dir))
                    os.makedirs(export_model_dir, exist_ok=True)
                    mark_play_export_in_progress(Path(export_model_dir))
                    for filename in MODEL_FILES:
                        os.replace(Path(staging_dir) / filename, Path(export_model_dir) / filename)
                    record_path = write_play_export_record(
                        Path(export_model_dir), Path(resume_path), expected_hashes=hashes
                    )
                print(f"[INFO] Verified play export record: {record_path}")
            else:
                # Existing Go2 pretrained runs may not include saved params.
                ppo_runner.export_policy_onnx(export_model_dir)
            export_succeeded = True
            print("*** successfully exported CTS student policy and sensor estimator to onnx. ***")
        except Exception:
            import traceback

            traceback.print_exc()
            print("*" * 50)
            print("failed to export CTS student onnx models.")
            print("*" * 50)
    else:
        print("[INFO] Skipping ONNX export. Export is CTS-student only.")
    if args_cli.onnx_test_samples > 0 and not export_succeeded:
        raise RuntimeError("ONNX export failed, so ONNX test case collection was not started.")

    # obtain the trained policy for inference
    if args_cli.student:
        if args_cli.onnx_test_samples > 0:
            test_case_dir = os.path.join(export_model_dir, "test_cases")
            print(f"[INFO] Writing ONNX test cases to: {test_case_dir}")
            policy = ppo_runner.get_inference_policy(
                device=env.unwrapped.device,
                onnx_test_case_dir=test_case_dir,
                onnx_test_case_samples=args_cli.onnx_test_samples,
                onnx_test_case_seed=args_cli.onnx_test_seed,
                onnx_test_case_sample_probability=args_cli.onnx_test_sample_probability,
                onnx_test_case_log_interval=args_cli.onnx_test_log_interval,
            )
        else:
            policy = ppo_runner.get_inference_policy(device=env.unwrapped.device)
    else:
        policy = ppo_runner.get_teacher_inference_policy(device=env.unwrapped.device)

    obs, extras = env.get_observations()
    timestep = 0
    dones = None
    viewer_menu_items = []
    if task_name.startswith("RCDog-") and raw_env._window is not None:
        viewer_menu_items, viewer_reveal_task = setup_native_viewer_window(raw_env)

    # simulate environment
    while simulation_app.is_running():
        if task_name.startswith("RCDog-") and raw_env.viewport_camera_controller is not None:
            raw_env._track_env_id = raw_env.viewport_camera_controller.cfg.env_index
        # run everything in inference mode
        with torch.inference_mode():
            # agent stepping
            if args_cli.student:
                actions = policy(obs, extras)
            else:
                actions = policy(obs)
            # env stepping
            obs, _, dones, infos = env.step(actions)
            if args_cli.student:
                extras = infos
                policy.reset(dones.bool())

        timestep += 1

        if args_cli.video:
            # Exit the play loop after recording one video
            if timestep == args_cli.video_length:
                break

        if args_cli.onnx_test_samples > 0 and policy.onnx_test_cases_complete:
            print(f"[INFO] Collected requested ONNX test cases after {timestep} play steps. Exiting.")
            break

    # close the simulator
    if viewer_menu_items:
        import omni.kit.menu.utils
        viewer_reveal_task.cancel()
        omni.kit.menu.utils.remove_menu_items(viewer_menu_items, "Window")
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
