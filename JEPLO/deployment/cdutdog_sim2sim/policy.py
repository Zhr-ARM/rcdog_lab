"""成对校验并切换 ONNX。推理只使用学生端观测，并按 env.yaml 自动匹配雷达外参与视场。"""

import json
import math

import numpy as np
import onnxruntime as ort
import yaml
from config import AZIMUTH, DEPTH_INTERVAL, ELEVATION, LIDAR_POS, LIDAR_QUAT, MAX_RANGE

ESTIMATOR, ACTOR = "sensor_estimator", "policy"


def runs(logs):
    if not logs.is_dir():
        return []
    names = sorted((p.name for p in logs.iterdir() if (p / "exported").is_dir()))
    # 训练时间戳目录按最新倒序排列；预置模型目录保持清晰正序（主力 inverted14_optb_v4_iter16500 优先）。
    if names and names[0][:4].isdigit():
        names.reverse()
    return names


def snapshot(folder):
    """导出时会先清空旧目录，再写两份模型和样本。用前后两次文件状态检测覆盖。"""
    out = folder / "exported"
    files = [out / f"{name}.onnx" for name in (ESTIMATOR, ACTOR)]
    files += [out / "test_cases/metadata.json"]
    files += sorted((out / "test_cases").glob("*/*.npz"))
    stats = [p.stat() for p in files]
    step = max((int(p.stem[6:]) for p in folder.glob("model_*.pt") if p.stem[6:].isdigit()), default=None)
    if step is not None and (folder / f"model_{step}.pt").stat().st_mtime_ns > min(
        s.st_mtime_ns for s in stats[:2]
    ):
        raise ValueError("本轮 ONNX 尚未导出完成")
    return step, [(s.st_ino, s.st_size, s.st_mtime_ns) for s in stats]


def load_model(out, name, count):
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = opt.inter_op_num_threads = 1
    opt.add_session_config_entry("session.intra_op.allow_spinning", "0")
    net = ort.InferenceSession((out / f"{name}.onnx").read_bytes(), opt, providers=["CPUExecutionProvider"])
    samples = sorted((out / "test_cases" / name).glob("sample_*.npz"))
    if len(samples) != count or not samples:
        raise ValueError("导出样本不完整，请稍后刷新")
    # 训练端使用 GPU，CPU 重算会有小幅浮点差异。
    for path in samples:
        with np.load(path) as sample:
            values = net.run(None, {i.name: sample[i.name] for i in net.get_inputs()})
            for desc, value in zip(net.get_outputs(), values):
                ref = sample[desc.name]
                error = np.linalg.norm(value - ref)
                ref_norm = np.linalg.norm(ref)
                # 训练端启用了 GPU TF32（10-bit 尾数），6 层 ViT 的 depth_latent 在 CPU FP32 重算时会有约 1%–3% 舍入差。
                rtol = 0.05 if desc.name == "depth_latent" else 0.02
                if not error <= rtol * ref_norm + 1e-5:
                    raise ValueError(f"{name} 校验失败，输出 {desc.name}（rel={error / (ref_norm + 1e-12):.4f} > {rtol}）")
    return net


def _mount_label(cfg):
    w, x, y, z = cfg["rot"]
    # 雷达局部 +Z 轴在机身系下的 z 分量：< 0 表示倒装
    z_up = 1.0 - 2.0 * (x * x + y * y)
    # 雷达局部 +X 轴在机身系下的 z 分量：负值表示前倾下俯
    x_z = 2.0 * (x * z - y * w)
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, -x_z))))
    style = f"倒装{abs(pitch):.0f}°" if z_up < 0 else f"正装{pitch:.0f}°"
    el0, el1 = cfg["elevation"]
    return f"{style} · {el0:g}~{el1:g}° · {cfg['max_range']:g}m"


class Policy:
    def __init__(self, folder):
        self.name = folder.name
        before = snapshot(folder)
        self.version = (folder.name, before)
        out = folder / "exported"
        meta = json.loads((out / "test_cases/metadata.json").read_text())
        self.step = int(meta["checkpoint_step"]) if "checkpoint_step" in meta else before[0]
        count = int(meta["max_samples_per_model"])
        self.sensor = load_model(out, ESTIMATOR, count)
        self.actor = load_model(out, ACTOR, count)
        if before != snapshot(folder):
            raise ValueError("读取时训练刚好更新了模型，请重新刷新")
        env = yaml.load((folder / "params/env.yaml").read_text(), Loader=yaml.BaseLoader)
        self.flat_only = str(env.get("flat_only", False)).lower() == "true"
        mid = env["mid360"]
        pat = mid["pattern_cfg"]
        off = mid.get("offset", {})
        self.sensor_cfg = {
            "pos": tuple(map(float, off.get("pos", LIDAR_POS))),
            "rot": tuple(map(float, off.get("rot", LIDAR_QUAT))),
            "azimuth": tuple(map(float, pat["horizontal_fov_deg"])),
            "elevation": tuple(map(float, pat["vertical_fov_deg"])),
            "max_range": float(mid.get("max_distance", MAX_RANGE)),
            "num_stacked": int(mid.get("num_stacked", 7)),
            "mount_range": tuple(map(float, mid.get("mount_range", (-0.008, 0.008)))),
            "occlusion_range": tuple(map(float, mid.get("occlusion_range", (0.0, 0.20)))),
            "delay_steps_range": tuple(map(int, mid.get("delay_steps_range", (1, 3)))),
        }
        self.mount_label = _mount_label(self.sensor_cfg)
        self.side = True
        self.reset()
        self.predict(np.zeros(45), np.ones((1, 2, 25, 60), np.float32))
        self.reset()

    def reset(self):
        self.history = np.zeros((1, 450), np.float32)
        self.hidden = np.zeros((1, 512), np.float32)
        self.feature = None
        self.ticks = 0
        self.action = np.zeros(12, np.float32)

    def predict(self, obs, depth):
        # 本体的最新帧在前，深度图的最新帧在后。
        self.history[:, 45:] = self.history[:, :-45].copy()
        self.history[0, :45] = obs
        # 与训练同步：第 0、5、10… 步才推进 GRU，期间 Actor 仍用最新本体观测。
        if self.ticks % DEPTH_INTERVAL == 0:
            self.feature, self.hidden = self.sensor.run(
                ["feature", "hidden_out"],
                {"prop_hist": self.history, "depth_stack": depth, "hidden_in": self.hidden},
            )
        inputs = {"proprio_hist": self.history, "high_feat": self.feature}
        self.action = self.actor.run(["actions"], inputs)[0][0]
        if self.action.shape != (12,) or not np.isfinite(self.action).all():
            raise ValueError("动作输出异常")
        self.ticks += 1
        return self.action
