#!/usr/bin/env python3
"""Passive rc_dog2027 flight recorder. Run in a separate terminal before launch."""
import argparse
import fcntl
import json
import os
import shutil
import signal
import sqlite3
import subprocess as sp
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[3]
BUSES = ("can_lf", "can_rf", "can_lh", "can_rh")
TOPICS = ("/imu/data", "/joint_states", "/joy", "/cmd_vel",
          "/dog_motion/posture", "/dog_motion/estop", "/rosout")
LOGS = Path(os.getenv("ROS_LOG_DIR") or Path(os.getenv("ROS_HOME") or Path.home()/".ros")/"log")
RESERVE = 2 * 1024**3


def snapshot(run, label):
    with (run / f"can-{label}.txt").open("w") as out:
        sp.run(["ip", "-s", "-d", "link", "show", "type", "can"],
               stdout=out, stderr=sp.STDOUT, timeout=4)


def save_configs(run):
    dest = run / "defaults"
    dest.mkdir()
    for pkg, name in [("description", "urdf/robot.urdf.xacro"),
                      ("dog_motion", "config/motion.yaml"),
                      ("dog_motion", "config/default_model.txt"),
                      ("dog_teleop", "config/teleop.yaml"),
                      ("dog_real_control", "config/controllers.yaml")]:
        path = ROOT / "install" / pkg / "share" / pkg / name
        if path.is_file():
            shutil.copyfile(path, dest / path.name)


def save_logs(run, start_ns):
    dest = run / "launch"
    dest.mkdir()
    for pattern in ("ros2_control_node_*.log", "dog_teleop_node_*.log",
                    "joy_linux_node_*.log", "20*/launch.log"):
        for path in LOGS.glob(pattern):
            if path.is_symlink() or not path.is_file() or path.stat().st_mtime_ns < start_ns:
                continue
            name = path.name
            if name == "launch.log":
                with path.open("rb") as f:
                    if b"ros2_control_node" not in f.read(65536):
                        continue
                name = path.parent.name + ".launch.log"
            shutil.copyfile(path, dest / name)


def topic_counts(run):
    counts = Counter(dict.fromkeys(TOPICS, 0))
    for db in (run / "bag").glob("*.db3"):
        con = sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)
        try:
            counts.update(dict(con.execute(
                "SELECT topics.name, COUNT(*) FROM messages JOIN topics "
                "ON messages.topic_id=topics.id GROUP BY topics.name")))
        finally:
            con.close()
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description="被动记录本机四路 CAN、ROS 话题和启动日志。不会启动机器人。")
    parser.add_argument("--seconds", type=int, default=0, help="就绪后录制秒数，默认直到 Ctrl+C")
    parser.add_argument("--out", type=Path, default=ROOT/"log"/"recordings", help="录制根目录")
    args = parser.parse_args()
    if args.seconds < 0:
        parser.error("--seconds 不能为负")
    os.umask(0o077)
    base = args.out.resolve()
    base.mkdir(parents=True, exist_ok=True)
    lock = (base / ".record.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("该目录已有记录进程。")
    if shutil.disk_usage(base).free < RESERVE:
        raise SystemExit("剩余空间不足 2 GiB。")
    for bus in BUSES:
        if not (int(Path(f"/sys/class/net/{bus}/flags").read_text(), 16) & 1):
            raise SystemExit(f"{bus} 未开启，记录器不会更改 CAN 配置。")
    stamp = datetime.now(ZoneInfo("Asia/Taipei")).strftime("%Y%m%d-%H%M%S-%f")
    run = base / stamp
    run.mkdir()
    print(f"记录目录 {run}", flush=True)
    meta = dict(start_ns=time.time_ns(), domain=os.getenv("ROS_DOMAIN_ID", "0"),
                buses=BUSES, topics=TOPICS, time_zone="Asia/Taipei")
    info = run / "session.json"
    info.write_text(json.dumps(meta, indent=2))
    save_configs(run)
    snapshot(run, "before")
    # Keep high-rate subscriptions best effort even if publishers offer reliable QoS.
    qos = {t: dict(history="keep_last", depth=128, durability="volatile",
                   reliability="reliable" if t.startswith("/dog_motion/") else "best_effort")
           for t in TOPICS}
    (run / "qos.yaml").write_text(json.dumps(qos, indent=2))
    env = dict(os.environ, ROS_LOCALHOST_ONLY="1", ROS_LOG_DIR=str(run/"recorder"))
    commands = {
        "can": ["candump", "-L", "-d", "-r", "212992",
                *(b + ",0:0,#1FFFFFFF" for b in BUSES)],
        "rosbag": ["bash", "-c", 'source /opt/ros/humble/setup.bash && exec ros2 bag record "$@"',
                   "record", "-o", "bag", "-s", "sqlite3", "-p", "50", "-d", "60",
                   "--max-cache-size", "4194304", "--qos-profile-overrides-path", "qos.yaml", *TOPICS],
    }
    jobs = {}
    stop = None

    def request_stop(sig, _frame):
        nonlocal stop
        stop = signal.Signals(sig).name

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, request_stop)
    os.nice(5)
    ready = None
    can_seen = False
    begin = time.monotonic()
    try:
        for name, cmd in commands.items():
            with (run/f"{name}.log").open("wb") as out, (run/f"{name}.err").open("wb") as err:
                jobs[name] = sp.Popen(cmd, cwd=run, env=env, start_new_session=True,
                                      stdin=sp.DEVNULL, stdout=out, stderr=err)
        while stop is None:
            now = time.monotonic()
            for name, proc in jobs.items():
                if proc.poll() is not None:
                    raise RuntimeError(f"{name} 提前退出，请查看 {run}/{name}.err")
            if ready is None:
                if any((run/"bag").glob("*.db3")) and now-begin >= 0.5:
                    ready = now
                    meta["ready_ns"] = time.time_ns()
                    print("记录器已就绪，等待数据。此终端 Ctrl+C 只结束记录。", flush=True)
                elif now-begin > 15:
                    raise RuntimeError("rosbag 未就绪，请检查 rosbag.err")
            elif args.seconds and now-ready >= args.seconds:
                stop = "duration"
            if ready and not can_seen and (run/"can.log").stat().st_size:
                print("已收到 CAN 数据。", flush=True)
                can_seen = True
            if shutil.disk_usage(run).free < RESERVE:
                stop = "low_disk"
                print("剩余空间不足 2 GiB，停止记录。", flush=True)
            time.sleep(0.2)
    finally:
        meta.update(stop_ns=time.time_ns(), reason=stop or "error")
        for proc in jobs.values():
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
        for proc in jobs.values():
            try:
                proc.wait(timeout=12)
            except sp.TimeoutExpired:
                proc.kill()
                proc.wait()
        meta["exit_codes"] = {name: p.returncode for name, p in jobs.items()}
        info.write_text(json.dumps(meta, indent=2))
        snapshot(run, "after")
        save_logs(run, meta["start_ns"])
        meta["counts"] = topic_counts(run)
        meta["can_bytes"] = (run/"can.log").stat().st_size
        info.write_text(json.dumps(meta, indent=2))
        print("各话题消息数", meta["counts"])
        print(f"CAN 日志 {meta['can_bytes']:,} 字节，记录保存在 {run}")
    if any(meta["exit_codes"].values()) or not (run/"bag"/"metadata.yaml").exists():
        raise SystemExit("记录未正常结束，请保留原始目录并检查 *.err 和 session.json。")
    if not meta["can_bytes"] or not all(meta["counts"][t] for t in TOPICS[:4]):
        print("部分数据为空，不能用这份记录完整判断步态。")
    if stop == "low_disk":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
