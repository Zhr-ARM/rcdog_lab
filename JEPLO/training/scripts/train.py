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
import shlex
import sys
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

launch_command = shlex.join(getattr(sys, "orig_argv", [sys.executable, *sys.argv]))
launch_cwd = os.getcwd()

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--task", type=str, default="RCDog-Stage1-Flat")
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--max_iterations", type=int, default=None)
parser.add_argument("--iterations", type=int, default=None,
                    help="RCDog stage update budget; a new run starts this budget at the selected checkpoint.")
parser.add_argument("--terrain-mode", "--terrain_mode", choices=("flat", "rough", "mixed"), default=None,
                    help="Override the selected RCDog stage's terrain mode; ODIN and JEPA stay enabled.")
parser.add_argument("--gui", action="store_true")
parser.add_argument("--wandb_proj", type=str, default=None)
parser.add_argument(
    "--student_env_ratio", type=float, default=None, help="Override the configured fraction of student environments."
)
parser.add_argument(
    "--warmup_iters",
    type=int,
    nargs=2,
    default=None,
    metavar=("TEACHER_ONLY_END", "FULL_CTS_START"),
    help="CTS rollout schedule: teacher-only end iteration and full-CTS start iteration.",
)
parser.add_argument("--student_encoder_learning_rate", type=float, default=None)
parser.add_argument("--student_encoder_loss_coef", type=float, default=None)
parser.add_argument("--disable_student_encoder_loss", action="store_true")
parser.add_argument(
    "--onnx_test_samples",
    type=int,
    default=10,
    help="Number of current training samples per ONNX model to export for reference validation.",
)

# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)

# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

# --gui takes precedence over --headless
args_cli.headless = not args_cli.gui

# set task name
task_name = args_cli.task
print("=" * 50)
print("Training locomotion teacher policy.")
print("=" * 50)

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""After the app is launched, start training."""

from datetime import datetime

import go2_parkour.tasks  # noqa: F401

if task_name.startswith("RCDog-"):
    import rcdog_parkour.tasks  # noqa: F401

import gymnasium as gym
import torch
from isaaclab.utils.io import dump_yaml
from isaaclab_tasks.utils import get_checkpoint_path, parse_env_cfg
from go2_parkour.rsl_rl_wrapper import RslRlVecEnvWrapper
from rsl_rl.runners.on_policy_runner_teacher_cts import OnPolicyRunnerTeacherCTS

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


def portable_environment_snapshot(value):
    """Keep bundled asset/profile references relative to this training directory."""
    if isinstance(value, dict):
        return {key: portable_environment_snapshot(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [portable_environment_snapshot(item) for item in value]
    if isinstance(value, str) and os.path.isabs(value):
        training = Path(__file__).resolve().parents[1]
        try:
            return str(Path(value).relative_to(training))
        except ValueError:
            pass
    return value


def main():
    # load configs from the registry
    env_cfg = parse_env_cfg(
        task_name,
        device=args_cli.device,
        num_envs=args_cli.num_envs,
        use_fabric=True,
    )
    agent_cfg = cli_args.parse_rsl_rl_cfg(task_name, args_cli)

    if task_name.startswith("RCDog-"):
        from rcdog_parkour.tasks.rcdog_terrain_cfg import apply_terrain_mode
        if args_cli.terrain_mode is not None:
            env_cfg.terrain_mode = args_cli.terrain_mode
            apply_terrain_mode(env_cfg)
    elif args_cli.terrain_mode is not None:
        raise ValueError("--terrain-mode applies to RCDog tasks")
    else:
        # Preserve the original Go2 entry-point defaults.
        if args_cli.num_envs is None:
            env_cfg.scene.num_envs = 1024
        if args_cli.max_iterations is None:
            agent_cfg.max_iterations = 10000

    # override configurations with non-hydra CLI arguments
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)

    # set number of environments
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs

    # set maximum iterations
    agent_cfg.max_iterations = (
        args_cli.max_iterations if args_cli.max_iterations is not None else agent_cfg.max_iterations
    )

    # set the environment seed
    env_cfg.seed = agent_cfg.seed

    # set device: default cuda:0
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    student_env_ratio = (args_cli.student_env_ratio if args_cli.student_env_ratio is not None
                         else getattr(agent_cfg.algorithm, "student_env_ratio", 0.25))
    warmup_iters = (args_cli.warmup_iters if args_cli.warmup_iters is not None
                    else getattr(agent_cfg.algorithm, "warmup_iters", (0, 0)))
    student_encoder_learning_rate = (args_cli.student_encoder_learning_rate
        if args_cli.student_encoder_learning_rate is not None
        else getattr(agent_cfg.algorithm, "student_encoder_learning_rate", 2e-4))
    student_encoder_loss_coef = (args_cli.student_encoder_loss_coef
        if args_cli.student_encoder_loss_coef is not None
        else getattr(agent_cfg.algorithm, "student_encoder_loss_coef", 1.0))
    if not 0.0 <= student_env_ratio <= 1.0:
        raise ValueError("--student_env_ratio must be in [0, 1].")
    if not 0 <= warmup_iters[0] <= warmup_iters[1]:
        raise ValueError("--warmup_iters must satisfy 0 <= TEACHER_ONLY_END <= FULL_CTS_START.")
    if args_cli.onnx_test_samples < 1:
        raise ValueError("--onnx_test_samples must be positive.")
    student_encoder_loss_coef = 0.0 if args_cli.disable_student_encoder_loss else student_encoder_loss_coef
    if task_name.startswith("RCDog-"):
        # Keep step-based reward curricula aligned with the configured rollout.
        env_cfg.rewards.curriculum_steps_per_iteration = agent_cfg.num_steps_per_env

    # specify directory for logging experiments
    log_root_path = os.path.abspath(
        os.path.join(
            os.path.dirname(__file__), "..",
            "logs", "rsl_rl", agent_cfg.experiment_name,
        )
    )
    print(f"[INFO] Logging experiment in directory: {log_root_path}")

    # set run name
    run_timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_dir = run_timestamp
    wandb_run_name = run_timestamp
    if agent_cfg.run_name:
        log_dir = agent_cfg.run_name
        wandb_run_name = f"{agent_cfg.run_name}_{run_timestamp}"

    print(f"Exact experiment name requested from command line: {log_dir}")
    log_dir = os.path.join(log_root_path, log_dir)
    # Resolve the source before creating the environment or writing run outputs.
    resume_path = None
    if agent_cfg.resume:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
        print("=" * 50)
        print(f"Loading checkpoint from: {resume_path}")
        print("=" * 50)
    resuming_same_run = bool(resume_path and os.path.realpath(os.path.dirname(resume_path)) == os.path.realpath(log_dir))
    if task_name.startswith("RCDog-") and os.path.isdir(log_dir) and os.listdir(log_dir) and not resuming_same_run:
        raise FileExistsError(f"Training output already exists: {log_dir}; choose a new --run_name or resume this same run")

    # update env config
    env_cfg.is_play_env = False

    # create environment
    env = gym.make(task_name, cfg=env_cfg, render_mode=None)
    if task_name.startswith("RCDog-"):
        pd_event = getattr(env_cfg.events, "randomize_pd_gains", None)
        pd_info = "nominal 30/1"
        if pd_event is not None:
            pd_info = (f"Kp={pd_event.params['stiffness_distribution_params']}, "
                       f"Kd={pd_event.params['damping_distribution_params']} (reset uniform)")
        print(f"[RCDog] terrain={env_cfg.terrain_mode}, envs={env.unwrapped.num_envs}, "
              f"observations={env_cfg.observation_space}, depth=(2,25,60), "
              f"sensor={env_cfg.sensor_variant}, PD={pd_info}")

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env)

    train_cfg = agent_cfg.to_dict()
    train_cfg["algorithm"]["student_env_ratio"] = student_env_ratio
    train_cfg["algorithm"]["warmup_iters"] = warmup_iters
    train_cfg["algorithm"]["student_encoder_learning_rate"] = student_encoder_learning_rate
    train_cfg["algorithm"]["student_encoder_loss_coef"] = student_encoder_loss_coef
    train_cfg["onnx_test_samples"] = args_cli.onnx_test_samples
    train_cfg["launch_command"] = launch_command
    train_cfg["launch_cwd"] = launch_cwd
    train_cfg["wandb_run_name"] = wandb_run_name
    train_cfg["task_name"] = task_name
    print("=" * 50)
    print("CTS training enabled.")
    print(f"  student_env_ratio: {student_env_ratio}")
    print(f"  warmup_iters: {warmup_iters}")
    print(f"  student_encoder_loss_coef: {student_encoder_loss_coef}")
    print("=" * 50)

    # create runner from rsl-rl
    runner = OnPolicyRunnerTeacherCTS(
        env,
        train_cfg,
        log_dir=log_dir,
        device=agent_cfg.device,
        wandb_project=(args_cli.wandb_proj or agent_cfg.wandb_project
                       if task_name.startswith("RCDog-") else args_cli.wandb_proj),
    )

    # write git state to logs
    runner.add_git_repo_to_log(__file__)

    # load the checkpoint
    if agent_cfg.resume:
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        # load previously trained model
        runner.load(resume_path)

    # A stage owns an update budget; an explicit legacy global target still wins.
    if task_name.startswith("RCDog-") and hasattr(agent_cfg, "stage_iterations"):
        stage_budget = args_cli.iterations if args_cli.iterations is not None else agent_cfg.stage_iterations
        num_learning_iterations = runner.set_stage_context(
            task_name, stage_budget, resume_path if agent_cfg.resume else None,
            target_iteration=args_cli.max_iterations,
            override_iterations=args_cli.iterations is not None,
        )
        train_cfg["stage_iterations"] = runner.stage_iterations
        train_cfg["max_iterations"] = runner.current_learning_iteration + num_learning_iterations
        agent_cfg.max_iterations = train_cfg["max_iterations"]
        print(f"[RCDog] Stage {env_cfg.stage_id}: {env_cfg.stage_name}; "
              f"reference={env_cfg.stage_reference}")
        print(f"[RCDog] Stage start={runner.stage_start_iteration}, budget={runner.stage_iterations}, "
              f"remaining={num_learning_iterations}, target={agent_cfg.max_iterations}")
        stage_record = runner.get_stage_state()
        stage_record.update({
            "stage_id": env_cfg.stage_id,
            "stage_name": env_cfg.stage_name,
            "stage_reference": env_cfg.stage_reference,
            "target_iteration": agent_cfg.max_iterations,
            # Playback restores data into known configuration objects, never imports saved code.
            "environment": portable_environment_snapshot(env_cfg.to_dict()),
            "agent": {key: value for key, value in train_cfg.items()
                      if key not in {"launch_command", "launch_cwd"}},
        })
        os.makedirs(os.path.join(log_dir, "params"), exist_ok=True)
        with open(os.path.join(log_dir, "params", "stage.json"), "w") as stream:
            json.dump(stage_record, stream, ensure_ascii=False, indent=2,
                      default=lambda _: {"__runtime_only__": True})
            stream.write("\n")
    else:
        num_learning_iterations = max(agent_cfg.max_iterations - runner.current_learning_iteration, 0)

    # Keep readable run snapshots as records; task Python files remain the editing entry points.
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), train_cfg)
    if agent_cfg.resume:
        print(
            f"[INFO] Resume target: {runner.current_learning_iteration} iterations already completed; "
            f"running {num_learning_iterations} more to reach {agent_cfg.max_iterations}."
        )

    # run training
    if num_learning_iterations > 0:
        runner.learn(num_learning_iterations=num_learning_iterations)
    else:
        print(f"[INFO] Training target of {agent_cfg.max_iterations} iterations is already complete.")

    # close the simulator
    env.close()


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        # Unsubscribe Lab's timeline-stop callback before closing Kit, including
        # errors before env.close(); otherwise it can keep rendering forever.
        from isaaclab.sim import SimulationContext
        SimulationContext.clear_instance()
        simulation_app.close()
