"""L40 单机交互仿真。浏览器只传键盘与界面事件，无客户端时休眠。"""

import argparse
import logging
import os
import time
from pathlib import Path

# 独立 CPU 进程，不加载训练用的 CUDA 设备。
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import torch
from config import DEFAULT_MODELS, DEPTH_INTERVAL, PERIOD, PORT
from policy import Policy, runs
from robot import Robot
from sensor import Mid360
from terrain import build_model, generate, is_inverted_mount
from viewer import Viewer


def refresh(ui, logs, current):
    """先在内存中完成校验，任何一个文件读不到都继续用原模型。"""
    ui.refresh.disabled = True
    try:
        names = runs(logs)
        selected = ui.run.value
        ui.run.options = ["最新训练", *names]
        name = names[0] if selected == "最新训练" else selected
        if name not in names:
            raise ValueError("找不到该训练记录")
        policy = Policy(logs / name)
        if policy.version == current.version:
            ui.result.content = "已校验，当前已是最新版本"
            return current
        ui.show_model(policy)
        print("已加载", name, policy.step, flush=True)
        return policy
    except Exception:
        logging.getLogger(__name__).exception("刷新失败，保留原模型")
        ui.result.content = "刷新失败，仍使用原模型。请稍后再试。"
        return current
    finally:
        ui.refresh.disabled = False


@torch.inference_mode()
def run(logs, port, initial_run=None):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    names = runs(logs)
    if not names:
        raise RuntimeError(f"未找到导出的训练记录 {logs}")
    # 服务维护时可沿用重启前的模型，后续刷新仍按界面选择加载。
    policy = Policy(logs / (initial_run or names[0]))
    ui = Viewer(port, names, flat_test=policy.flat_only, sensor_cfg=policy.sensor_cfg)
    ui.show_model(policy)
    current = None
    deadline = time.monotonic()
    print(f"Viser http://127.0.0.1:{ui.server.get_port()}  {policy.name}  Iter {policy.step}", flush=True)
    while True:
        if not ui.server.get_clients():
            time.sleep(0.1)
            deadline = time.monotonic()
            continue

        # 界面回调不直接修改物理状态，所有切换都在两次控制之间完成。
        mount_inv = is_inverted_mount(policy.sensor_cfg)
        settings = (*ui.settings(), mount_inv)
        if settings != current:
            kind, level, variant, seed, randomize, random_mask, random_mount, _ = settings
            parts, info = generate(kind, level, variant, seed)
            robot = Robot(build_model(parts, policy.sensor_cfg), info, randomize)
            sensor = Mid360(robot, parts, random_mask=random_mask, random_mount=random_mount, sensor_cfg=policy.sensor_cfg)
            policy.reset()
            with ui.server.atomic():
                if current is not None and current[-1] != mount_inv:
                    ui.update_robot_meshes(policy.sensor_cfg)
                ui.terrain(parts, robot)
            current = settings
            print("场景", settings[:-1], "mount=" + ("倒装14°" if mount_inv else "正装30°"), flush=True)

        while not ui.requests.empty():
            request = ui.requests.get()
            if request == "refresh":
                new = refresh(ui, logs, policy)
                if new is policy:
                    continue
                prev_inv = is_inverted_mount(policy.sensor_cfg)
                policy = new
                if is_inverted_mount(policy.sensor_cfg) != prev_inv:
                    # 支架物理质量与碰撞体变化，立即更新 3D 支架并在下一帧重建 MuJoCo 模型
                    with ui.server.atomic():
                        ui.update_robot_meshes(policy.sensor_cfg)
                    current = None
                    ui.result.content = f"已切换至 {policy.mount_label} 并同步物理支架"
                    continue
                sensor.apply_cfg(policy.sensor_cfg)
                ui.result.content = "已加载并校验最新模型"
            else:
                ui.result.content = "已重置"
            robot.reset()
            sensor.reset()
            policy.reset()

        if robot.info.name == "robocon" and ui.auto_run.value:
            if ui.has_manual_keys():
                ui.auto_run.value = False
                ui.set_auto_keys("")
                cmd = ui.command(robot.track.tile.flat.item())
            else:
                cmd = robot.pilot.command(robot)
                ui.set_auto_keys(robot.pilot.active_keys, robot.pilot.speed_cap, robot.pilot.yaw_cap)
        else:
            ui.set_auto_keys("")
            cmd = ui.command(robot.track.tile.flat.item())
        tick = sensor.ticks
        depth = sensor.update()
        action = policy.predict(robot.observe(cmd, policy.action), depth)
        if tick % DEPTH_INTERVAL in (0, 2, 4):  # 50 Hz 控制，30 Hz 姿态，10 Hz 深度图
            with ui.server.atomic():
                ui.draw(robot, sensor, cmd, tick)
        reason = robot.step(action, cmd)
        if reason:
            ui.result.content = f"上次 · {reason}，已重置"
            robot.reset()
            sensor.reset()
            policy.reset()

        deadline = max(deadline + PERIOD, time.monotonic())
        time.sleep(max(0, deadline - time.monotonic()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CDUT Dog · MuJoCo + Viser")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--logs", type=Path, default=DEFAULT_MODELS, help="模型根目录（默认 JEPLO/models，也可指向训练日志目录）")
    parser.add_argument("--initial-run", help="启动时加载指定训练记录，默认加载最新记录")
    args = parser.parse_args()
    try:
        run(args.logs, args.port, args.initial_run)
    except KeyboardInterrupt:
        print("服务已停止")
