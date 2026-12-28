"""Viser 只接收显示数据与键盘输入，所有控制和物理计算都在服务器端。"""

import time
from base64 import b64encode
from html import escape
from io import BytesIO
from queue import SimpleQueue
from xml.etree import ElementTree as ET

import numpy as np
import torch
import trimesh
import viser
from cdutdog_parkour.mdp import limit_command
from cdutdog_parkour.terrains import VARIANTS
from config import APPROACH, DEPTH_INTERVAL, TERRAINS, XML
from terrain import load_robot_xml
from PIL import Image
from viser import _messages

MAX_ACCUMULATED_POINTS = 2500  # 只限制发给浏览器的累积点云

# Viser 1.1.1 用同一条 WebSocket 回传按键，不需要再转发其他端口。
# 用捕获阶段截住按键，避免触发 Viser 内置相机平移。按住时每 100 ms 发送一次。
KEYBOARD = """
window.cdutStop?.();
const abort = new AbortController(), held = new Set();
const panel = document.createElement("div");
panel.id = "cdut-keys";
panel.style.cssText = "position:fixed;left:22px;bottom:24px;z-index:80;display:grid;grid-template-columns:repeat(3,42px);gap:5px;padding:9px;border-radius:13px;background:#101b29dd;pointer-events:none;box-shadow:0 6px 24px #0003";
for (const k of "QWEASD") {
  const tile = document.createElement("span");
  tile.style.cssText = "text-align:center;font:bold 15px/31px monospace;border-radius:6px";
  tile.textContent = k;
  panel.append(tile);
}
document.body.append(panel);
let seq = 0;
window.cdutAutoKeys = "";
function renderKeys() {
  const active = held.size ? held : new Set(window.cdutAutoKeys);
  for (const tile of panel.children) {
    const on = active.has(tile.textContent);
    tile.style.background = on ? "#57e1ca" : "#304154";
    tile.style.color = on ? "#12202e" : "#e3f1ff";
  }
}
window.cdutRenderKeys = renderKeys;
function send() {
  renderKeys();
  window.__viserMutable?.sendMessage({
    type:"GuiUpdateMessage", uuid:"__CHANNEL__", updates:{value:(++seq)+":"+[...held].join("")}
  });
}
function clear() { held.clear(); send(); }
function key(e) {
  if (!/^Key[QWEASD]$/.test(e.code)) return;
  const k = e.code.slice(-1), down = e.type === "keydown";
  if (down && (e.ctrlKey || e.altKey || e.metaKey ||
      e.target.matches?.('textarea,input:not([type=checkbox],[type=range],[readonly],[role=combobox]),[role=combobox][aria-expanded=true],[contenteditable="true"]'))) return;
  e.preventDefault(); e.stopImmediatePropagation();
  if (e.repeat) return;
  if (down) held.add(k); else held.delete(k);
  send();
}
const opts = {capture:true, signal:abort.signal};
addEventListener("keydown", key, opts);
addEventListener("keyup", key, opts);
for (const name of ["blur","pagehide","visibilitychange"]) addEventListener(name, clear, opts);
const timer = setInterval(() => { if (held.size) send(); }, 100);
window.cdutStop = () => { clearInterval(timer); abort.abort(); panel.remove(); };
send();
"""


def robot_meshes(sensor_cfg=None):
    """把同一连杆的各色零件合并，运行时只传位姿。简化仅用于浏览器显示。"""
    root = load_robot_xml(sensor_cfg)
    files = {m.get("name"): m.get("file") for m in root.find("asset")}
    for link in root.iter("body"):
        pieces = []
        for geom in link.findall("geom[@group='1']"):
            mesh_name = geom.get("mesh")
            if mesh_name is not None:
                path = XML.parent / "meshes/visual" / files[mesh_name]
                mesh = trimesh.load_mesh(path.with_suffix(".STL"))  # 雷达 MSH 对应同名原始 STL
                if len(mesh.faces) > 3500:
                    mesh = mesh.simplify_quadric_decimation(face_count=3500)
            elif geom.get("type") == "box":
                size = np.fromstring(geom.get("size"), sep=" ")
                mesh = trimesh.creation.box(extents=2.0 * size)
            elif geom.get("type") == "sphere":
                mesh = trimesh.creation.icosphere(radius=float(geom.get("size").split()[0]))
            elif geom.get("type") == "cylinder":
                r, h = np.fromstring(geom.get("size"), sep=" ")[:2]
                mesh = trimesh.creation.cylinder(radius=r, height=2.0 * h)
            elif geom.get("type") == "capsule":
                r, h = np.fromstring(geom.get("size"), sep=" ")[:2]
                mesh = trimesh.creation.capsule(radius=r, height=2.0 * h)
            else:
                continue
            quat = np.fromstring(geom.get("quat", "1 0 0 0"), sep=" ")
            mesh.apply_transform(trimesh.transformations.quaternion_matrix(quat))
            mesh.apply_translation(np.fromstring(geom.get("pos", "0 0 0"), sep=" "))
            color = np.fromstring(geom.get("rgba", "0.5 0.5 0.5 1"), sep=" ")[:3]
            mesh.visual.vertex_colors = np.uint8(np.r_[color, 1] * 255)
            pieces.append(mesh)
        if pieces:
            yield link.get("name"), trimesh.util.concatenate(pieces)


def heading(text):
    return f'<div style="color:#70d7c6;font-size:12px;font-weight:700;letter-spacing:1px;margin:8px 9px 0">{text}</div>'


def colors(values):
    """近处为青色，远处为金色。最大量程和无效格单独显示成深色。"""
    ramp = [(59, 208, 186), (84, 178, 243), (253, 203, 103)]
    return np.stack([np.interp(values, [0, 0.5, 1], channel) for channel in zip(*ramp)], -1).astype("uint8")


class Viewer:
    def __init__(self, port, names, *, flat_test=False, sensor_cfg=None):
        self.server = s = viser.ViserServer(host="127.0.0.1", port=port, label="CDUT Dog  /  Sim2Sim")
        self.requests = SimpleQueue()
        self.keys = (None, "", 0.0)
        self.move_keys = None
        self._auto_keys = ""
        s.on_client_connect(self.connect)
        s.on_client_disconnect(self.disconnect)
        gui = s.gui
        gui.configure_theme(
            control_layout="fixed",
            control_width="medium",
            dark_mode=True,
            show_logo=False,
            show_share_button=False,
            brand_color=(26, 157, 145),
        )
        gui.add_html(heading("CDUT DOG　/　学生策略"))
        self.status = gui.add_html("加载中…")
        self.run = gui.add_dropdown("训练记录", ["最新训练", *names])
        self.refresh = gui.add_button("刷新并加载最新模型", icon=viser.Icon.REFRESH)
        self.refresh.on_click(lambda _: self.requests.put("refresh"))

        gui.add_html(heading("测试场地"))
        self.flat = gui.add_checkbox(
            "平地测试", flat_test, hint=f"关闭后从障碍前 {APPROACH:g} 米起步。通过后继续走，点重置可再来一次。"
        )
        obstacles = [label for label, name in TERRAINS.items() if name != "flat"]
        self.kind = gui.add_dropdown("地形", obstacles, initial_value="ROBOCON 障碍赛全场")
        self.level = gui.add_slider("难度", 0, 9, 1, 8, hint="L8 比赛标称尺寸，L9 随机尺寸")
        self.variants = [
            f"{i} · {'反向' if r else '正向'}{'镜像' if m else ''} · 提前 {d} m 计时"
            for i, (r, m, d) in enumerate(VARIANTS)
        ]
        self.variant = gui.add_dropdown("布局", self.variants)
        self.auto_run = gui.add_checkbox(
            "自动跑全场 (不走限高框架)",
            False,
            hint="ROBOCON 全场自动依次越过全部 7 个障碍并返回启动区 1；按 WASD/QE 可随时接管。",
        )
        self.reset = gui.add_button("重置机器人", icon=viser.Icon.ROTATE, color="gray")
        self.reset.on_click(lambda _: self.requests.put("reset"))
        self.result = gui.add_html("")

        gui.add_html(heading("键盘遥控"))
        self.speed = gui.add_slider("平移上限 m/s", 0.0, 1.0, 0.05, 0.75, hint="WASD 共享上限，越障推荐 0.70–0.85 m/s")
        self.yaw = gui.add_slider("转向上限 rad/s", 0.0, 1.2, 0.05, 0.6, hint="Q 左转，E 右转")
        self.stats = gui.add_html("")
        gui.add_html(heading("MID-360　/　自适应"))
        self.mode = gui.add_dropdown(
            "点云",
            ["实时扫描", "累积 10 扫", "策略图反投影", "前腿挡住的点", "关闭"],
            initial_value="累积 10 扫",
        )
        self.depth = gui.add_html("")
        self.legend = gui.add_html(
            '<div style="color:#aabccd;text-align:center;font-size:12px">历史帧　　　　策略最新帧</div>'
        )
        self.show_depth = gui.add_checkbox("显示双帧深度图", True)
        self.random_mask = gui.add_checkbox(
            "随机遮挡", False, hint="叠加随机形状和 Perlin 遮挡。切换后重置，前腿遮挡始终生效。"
        )
        self.random_mount = gui.add_checkbox(
            "随机安装偏移",
            False,
            hint="默认使用标称安装位置。开启后每回合沿三轴各偏移 ±8 mm，切换后重置。",
        )
        self.follow = gui.add_checkbox("跟随机器狗", True)
        self.show_ground = gui.add_checkbox("显示地形", True)
        with gui.add_folder("其他设置", expand_by_default=False):
            self.seed = gui.add_number("地形种子", 42, min=0, max=1000000, step=1)
            self.randomize = gui.add_checkbox("随机机身质量和摩擦", False)
            gui.add_html("W / S 前后　A / D 左右　Q / E 左右转<br>拖动旋转视角，滚轮缩放。")

        s.initial_camera.position = (-0.63, -1.58, 1.15)
        s.initial_camera.look_at = (0.59, 0.0, 0.22)
        self.root = s.scene.add_frame("/sim", show_axes=False)
        self.body = {name: s.scene.add_mesh_trimesh("/sim/" + name, mesh) for name, mesh in robot_meshes(sensor_cfg)}
        self.field = s.scene.add_frame("/sim/field", show_axes=False)
        self.tiles = []
        self.settings()
        self.points = s.scene.add_point_cloud(
            "/sim/lidar",
            points=np.zeros((1, 3)),
            colors=(65, 220, 191),
            point_size=0.011,
            point_shape="circle",
        )

    def connect(self, client):
        channel = client.gui.add_text("键盘", "", visible=False)

        @channel.on_update
        async def receive(event):
            keys = event.target.value.partition(":")[2]
            if keys or self.keys[0] == client.client_id:
                self.keys = (client.client_id, keys, time.monotonic())

        script = KEYBOARD.replace("__CHANNEL__", channel._impl.uuid)
        client._websock_connection.queue_message(_messages.RunJavascriptMessage(source=script))
        if self._auto_keys:
            client._websock_connection.queue_message(
                _messages.RunJavascriptMessage(
                    source=f'window.cdutAutoKeys="{self._auto_keys}";window.cdutRenderKeys?.();'
                )
            )

    def disconnect(self, client):
        if self.keys[0] == client.client_id:
            self.keys = (None, "", 0.0)

    def has_manual_keys(self):
        _, keys, stamp = self.keys
        return bool(keys) and (time.monotonic() - stamp <= 0.4)

    def set_auto_keys(self, keys: str, speed=None, yaw=None):
        norm = "".join(sorted(set(keys) & set("QWEASD")))
        if norm != self._auto_keys:
            self._auto_keys = norm
            msg = _messages.RunJavascriptMessage(
                source=f'window.cdutAutoKeys="{norm}";window.cdutRenderKeys?.();'
            )
            for client in self.server.get_clients().values():
                client._websock_connection.queue_message(msg)
        if speed is not None and abs(self.speed.value - speed) >= 0.025:
            self.speed.value = round(float(speed) * 20) / 20
        if yaw is not None and abs(self.yaw.value - yaw) >= 0.025:
            self.yaw.value = round(float(yaw) * 20) / 20

    def command(self, flat):
        _, keys, stamp = self.keys
        if time.monotonic() - stamp > 0.4:
            keys = ""
        x, y, w = [int(a in keys) - int(b in keys) for a, b in ("WS", "AD", "QE")]
        # 按住同一组方向键跨区时保持速度，松开或换方向后使用所在区域的限幅。
        if (x, y) != self.move_keys:
            self.move_keys = (x, y)
            self.flat_limits = flat
        scale = self.speed.value / max(1, np.hypot(x, y))
        cmd = torch.tensor([[x * scale, y * scale, w * self.yaw.value]], dtype=torch.float32)
        return limit_command(cmd, self.flat_limits)[0].numpy()

    def settings(self):
        flat = self.flat.value
        kind = "flat" if flat else TERRAINS[self.kind.value]
        is_robocon = kind == "robocon"
        # 保留上一次障碍选择。滑块和自动跑全场开关不触发场景重建。
        self.kind.visible = not flat
        self.level.visible = (not flat) and (not is_robocon)
        self.variant.visible = (not flat) and (not is_robocon)
        self.seed.visible = not flat
        self.auto_run.visible = is_robocon
        if not is_robocon and self.auto_run.value:
            self.auto_run.value = False
        return (
            kind,
            0 if (flat or is_robocon) else int(self.level.value),
            0 if (flat or is_robocon) else self.variants.index(self.variant.value),
            0 if flat else int(self.seed.value),
            self.randomize.value,
            self.random_mask.value,
            self.random_mount.value,
        )

    def update_robot_meshes(self, sensor_cfg):
        for name, mesh in robot_meshes(sensor_cfg):
            if name in ("mid360_head_struct", "lidar_link"):
                if name in self.body:
                    self.body[name].remove()
                self.body[name] = self.server.scene.add_mesh_trimesh("/sim/" + name, mesh)

    def show_model(self, policy):
        step = f"Iter {policy.step}" if policy.step is not None else "ONNX"
        mount = f"<br><span style='color:#9bb6ce'>雷达：{escape(policy.mount_label)}</span>"
        self.status.content = f'<div style="padding:2px 9px;font-size:12px"><b style="color:#77ddc6">{step}</b>　{escape(policy.name)}{mount}</div>'

    def _terrain_robocon(self, parts, robot):
        scene = self.server.scene
        decor = robot.info.params["decor"]
        for name, mesh in parts.items():
            if name == "pit_fill":
                # 按训练同款对角线区分碎砖头(砖红)与腐熟松树皮(深棕)
                colored = mesh.copy()
                brick = np.asarray(mesh.face_attributes.get("brick", np.ones(len(mesh.faces), bool)))
                fcols = np.where(brick[:, None], [176, 98, 68, 255], [104, 72, 48, 255]).astype(np.uint8)
                colored.visual.face_colors = fcols
                self.tiles.append(scene.add_mesh_trimesh("/sim/field/" + name, colored))
                continue
            if name == "ground":
                color = (38, 48, 58)
            elif name.startswith("tire_"):
                color = (44, 48, 56)
            elif name == "gap_landing":
                color = (224, 202, 72)
            elif name.startswith("stones_stone_"):
                color = (108, 190, 94)
            elif name.startswith("stones_"):
                color = (78, 148, 70)
            else:
                color = (88, 162, 78)
            self.tiles.append(
                scene.add_mesh_simple(
                    "/sim/field/" + name,
                    mesh.vertices,
                    mesh.faces,
                    color=color,
                    flat_shading=True,
                    side="double",
                )
            )

        # 14m × 6m 比赛黄色场地表面
        x0, y0, x1, y1 = decor["arena_floor"]
        floor_v = np.array([[x0, y0, 0.0012], [x1, y0, 0.0012], [x1, y1, 0.0012], [x0, y1, 0.0012]], np.float32)
        floor_f = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
        self.tiles.append(
            scene.add_mesh_simple("/sim/field/arena_floor", floor_v, floor_f, color=(220, 198, 70), flat_shading=True)
        )
        # 蓝色场地外边界框 (6 cm 宽实体边框条，任意视角清晰锐利)
        bw = 0.06
        borders = [
            trimesh.creation.box([x1 - x0 + 2 * bw, bw, 0.005]).apply_translation([0, y0 - bw / 2, 0.003]),
            trimesh.creation.box([x1 - x0 + 2 * bw, bw, 0.005]).apply_translation([0, y1 + bw / 2, 0.003]),
            trimesh.creation.box([bw, y1 - y0, 0.005]).apply_translation([x0 - bw / 2, 0, 0.003]),
            trimesh.creation.box([bw, y1 - y0, 0.005]).apply_translation([x1 + bw / 2, 0, 0.003]),
        ]
        border_mesh = trimesh.util.concatenate(borders)
        self.tiles.append(
            scene.add_mesh_simple(
                "/sim/field/arena_border", border_mesh.vertices, border_mesh.faces, color=(32, 104, 218), flat_shading=True
            )
        )
        # 1m 轻度参考网格
        self.tiles.append(
            scene.add_grid(
                "/sim/field/grid",
                float(x1 - x0),
                float(y1 - y0),
                cell_size=0.5,
                section_size=2,
                position=(0, 0, 0.0022),
                cell_color=(198, 178, 60),
                section_color=(172, 152, 48),
            )
        )
        # 高墙顶部包钢装饰面
        wx0, wy0, wx1, wy1 = decor["wall_cap"]
        cap_v = np.array([[wx0, wy0, 0.301], [wx1, wy0, 0.301], [wx1, wy1, 0.301], [wx0, wy1, 0.301]], np.float32)
        self.tiles.append(
            scene.add_mesh_simple("/sim/field/wall_cap", cap_v, floor_f, color=(146, 156, 166), flat_shading=True)
        )
        # 红色虚线：启动区 1、启动区 2、绕桩 3 个圆形必达区
        self.tiles.append(
            scene.add_line_segments(
                "/sim/field/dashed_red", points=decor["dashed_red"], colors=(232, 54, 54), thickness=0.024
            )
        )
        # 场地各区域 3D 标签
        for i, (text, pos) in enumerate(decor["labels"]):
            self.tiles.append(scene.add_label(f"/sim/field/label_{i}", text=text, position=pos, font_size_mode="scene", font_scene_height=0.055, depth_test=True, anchor="center-center"))

        self.root.position = (-robot.spawn[0], -robot.spawn[1], 0)
        self.result.content = robot.track.referee.summary_html(auto_mode=self.auto_run.value)

    def terrain(self, parts, robot):
        info = robot.info
        self.move_keys = None
        scene = self.server.scene
        for tile in self.tiles:
            tile.remove()
        self.tiles.clear()
        if info.name == "robocon":
            self._terrain_robocon(parts, robot)
            return
        for name, mesh in parts.items():
            color = (177, 154, 111)
            if name == "ground":
                color = (46, 60, 73)
            elif name.startswith("tire_"):
                color = (61, 66, 77)
            elif name in ("start", "end", "landing"):
                color = (92, 123, 139)
            elif name == "fill":
                color = (157, 103, 74)
            self.tiles.append(
                scene.add_mesh_simple(
                    "/sim/field/" + name,
                    mesh.vertices,
                    mesh.faces,
                    color=color,
                    flat_shading=True,
                    side="double",
                )
            )
        self.tiles.append(
            scene.add_grid(
                "/sim/field/grid",
                float(parts["ground"].extents[0]),
                float(parts["ground"].extents[1]),
                cell_size=0.25,
                section_size=1,
                position=(0, 0, 0.001),
                cell_color=(61, 77, 90),
                section_color=(86, 105, 122),
            )
        )
        if info.name != "flat":
            self.tiles.append(
                scene.add_line_segments(
                    "/sim/field/gates",
                    points=np.pad(np.stack([info.entrance, info.exit]), ((0, 0), (0, 0), (0, 1))),
                    colors=(250, 194, 93),
                    thickness=0.012,
                    position=(0, 0, 0.006),
                )
            )
        self.root.position = (-robot.spawn[0], -robot.spawn[1], 0)
        self.result.content = '<div style="padding-left:9px;font-size:12px">就绪 · WASD 移动，QE 转向</div>'

    def draw(self, robot, sensor, cmd, tick):
        d = robot.d
        if self.follow.value:
            # 所有物体共用一个父节点，跟随时仍能用鼠标自由旋转和缩放。
            self.root.position = (-d.qpos[0], -d.qpos[1], 0)
        for name, node in self.body.items():
            link = d.body(name)
            node.position = link.xpos.copy()
            node.wxyz = link.xquat.copy()
        self.field.visible = self.show_ground.value
        mode = self.mode.value
        accumulated = mode == "累积 10 扫"
        if mode == "关闭":
            self.points.visible = False
        elif not accumulated or tick % DEPTH_INTERVAL == 0:
            cloud = sensor.cloud
            if accumulated:
                # 与深度图同步到 10 Hz，从最近十扫均匀抽点，不改原始扫描。
                cloud = np.concatenate(sensor.clouds)
                if len(cloud) > MAX_ACCUMULATED_POINTS:
                    indices = np.linspace(0, len(cloud) - 1, MAX_ACCUMULATED_POINTS, dtype=np.intp)
                    cloud = cloud[indices]
            elif mode == "策略图反投影":
                cloud = sensor.projected
            elif mode == "前腿挡住的点":
                cloud = sensor.blocked
            self.points.visible = bool(len(cloud))
            if len(cloud):
                self.points.points = cloud + [0, 0, 0.002]
                self.points.colors = (
                    np.full(cloud.shape, [255, 102, 82], np.uint8)
                    if mode == "前腿挡住的点"
                    else colors(np.clip(cloud[:, 2] / 0.4, 0, 1))
                )
        if tick % DEPTH_INTERVAL == 0:
            self.depth.visible = self.legend.visible = self.show_depth.value
            if self.depth.visible:
                older, newer = sensor.frames[:2]
                values = np.column_stack((older, np.ones((25, 2)), newer))
                image = colors(values)
                image[values >= 1] = [19, 28, 40]
                # 发原始分辨率的 PNG，交给浏览器就近放大，不在服务器上插值。
                buf = BytesIO()
                Image.fromarray(image).save(buf, format="PNG", compress_level=1)
                png = b64encode(buf.getvalue()).decode()
                self.depth.content = (
                    f'<img alt="策略深度图" src="data:image/png;base64,{png}" '
                    'style="image-rendering:pixelated;width:100%;display:block">'
                )
            gx, gy, gz = d.xmat[robot.base, 6:]
            roll, pitch = np.rad2deg([np.arctan2(gy, gz), np.arcsin(-gx.clip(-1, 1))])
            self.stats.content = (
                f'<div style="padding:4px 9px;font:12px/1.7 monospace;color:#bfceda">'
                f'<b style="color:#70d7c6">{robot.track.phase}</b>'
                f"<br>Vx {cmd[0]:+.2f}　Vy {cmd[1]:+.2f}　Wz {cmd[2]:+.2f}"
                f"<br>高度 {d.qpos[2]:.2f} m　横滚 {roll:+.1f}°　俯仰 {pitch:+.1f}°</div>"
            )
            if robot.info.name == "robocon":
                self.result.content = robot.track.referee.summary_html(auto_mode=self.auto_run.value)
