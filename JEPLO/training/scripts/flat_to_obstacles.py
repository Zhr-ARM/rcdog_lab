"""在 L40 的 tmux 中接力训练。参数依次为平地日志目录名和正在训练的 PID。"""

import argparse
import fcntl
import os
import re
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

TRAIN = Path(__file__).resolve().parents[1]
LOGS = TRAIN / "logs/rsl_rl/cdutdog_parkour"
FLAT_ITERS = 2000
OBSTACLE_ITERS = 20000


def process_start(pid):
    """同时认 PID 和进程启动时刻，避免误等复用同一 PID 的程序。"""
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return None if fields[0] == "Z" else fields[19]
    except (FileNotFoundError, ProcessLookupError):
        return None


def training_pids():
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            if proc.joinpath("cwd").readlink() != TRAIN:
                continue
            args = (proc / "cmdline").read_bytes().split(b"\0")
            if any(arg.endswith(b"scripts/train.py") for arg in args):
                yield int(proc.name)
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue


def check_flat(run, pid):
    start = process_start(pid)
    if not start or pid not in training_pids() or not any(run.glob(f"events.out.tfevents.*.{pid}.*")):
        raise RuntimeError("平地进程和日志目录不匹配")
    if "flat_only: true" not in (run / "params/env.yaml").read_text().splitlines():
        raise RuntimeError("来源并非纯平地训练")
    if f"max_iterations: {FLAT_ITERS}" not in (run / "params/agent.yaml").read_text().splitlines():
        raise RuntimeError("平地目标轮数不匹配")
    return start


def check_checkpoint(path):
    # 只在平地进程退出后加载到 CPU。提前停止、缺文件或未写完都不接力。
    import torch

    state = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    if state["completed_iterations"] != FLAT_ITERS or state["iter"] != FLAT_ITERS - 1:
        raise RuntimeError("平地断点未完成 2000 轮")
    if not state["curriculum_state"]["curriculum"]["flat_only"]:
        raise RuntimeError("断点不是平地模型")
    if not state["model_state_dict"] or not state["estimator_state_dict"]:
        raise RuntimeError("策略或感知网络权重为空")


def command(run, checkpoint, destination):
    # Isaac Lab 把目录、文件参数当作正则，必须精确匹配这一次平地训练。
    return [
        sys.executable, "-u", "scripts/train.py", "--task", "cdutdog", "--obstacles",
        "--resume", "--load_run", f"^{re.escape(run.name)}$",
        "--checkpoint", f"^{re.escape(checkpoint.name)}$",
        "--max_iterations", str(OBSTACLE_ITERS),
        "--student_env_ratio", "0.25",
        "--warmup_iters", "0", "1000",
        "--run_name", destination,
    ]


def relay(run, pid, log):
    start = check_flat(run, pid)
    checkpoint = run / f"model_{FLAT_ITERS - 1}.pt"
    log(f"等待平地 {run.name}，PID {pid}，目标 {checkpoint.name}")
    while process_start(pid) == start:
        time.sleep(15)

    if any(training_pids()):
        raise RuntimeError("检测到其他 JEPLO 训练，避免重复启动")
    check_checkpoint(checkpoint)
    destination = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_orig30_obstacles")
    if (LOGS / destination).exists() or any(training_pids()):
        raise RuntimeError("训练目录或进程冲突")
    cmd = command(run, checkpoint, destination)
    log(f"平地已完成，迁移策略和感知网络，障碍阶段从 0 训练 {OBSTACLE_ITERS} 轮")
    log(shlex.join(cmd))
    subprocess.run(cmd, cwd=TRAIN, check=True)
    log(f"障碍训练正常退出，日志目录 {LOGS / destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("pid", type=int)
    args = parser.parse_args()
    run = LOGS / args.run
    with (run / "relay.log").open("a") as file:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)

        def log(message):
            line = f"[{datetime.now():%F %T}] {message}"
            print(line, flush=True)
            print(line, file=file, flush=True)

        try:
            relay(run, args.pid, log)
        except (Exception, KeyboardInterrupt) as exc:
            log(f"接力停止，{type(exc).__name__} {exc}")
            raise
