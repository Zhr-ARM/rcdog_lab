#!/usr/bin/env python3
"""Offline export of a record.py directory. No ROS node, no playback, no CAN sockets."""
import argparse
import csv
import json
import re
import sqlite3
from collections import Counter
from contextlib import ExitStack, closing
from pathlib import Path

from j60_decode import decode, load_layout

JOINTS = [f"{leg}_{axis}_joint" for leg in ("fl", "fr", "rl", "rr")
          for axis in ("hip", "thigh", "calf")]
FRAME = re.compile(rb"\((\d+)\.(\d+)\)\s+(\w+)\s+([0-9a-fA-F]{3})#([0-9a-fA-F]{0,16})\s*$")


def csv_file(stack, dest, name, header):
    handle = stack.enter_context((dest / (name + ".csv")).open("w", newline=""))
    writer = csv.writer(handle)
    writer.writerow(header.split())
    return writer.writerow


def export_can(run, dest, start):
    """Keep TX and RX separate. A received frame has no matching command counter."""
    layout = load_layout(run / "defaults" / "robot.urdf.xacro")
    print("本次录制映射", {leg: bus for bus, (leg, _, _) in layout.items()})
    prev, counts, longest = {}, Counter(), Counter()
    skipped = 0
    with ExitStack() as stack:
        common = "time_ns t_s joint gap_ms "
        cmd = csv_file(stack, dest, "command", common + "q_ref_rad dq_ref_rad_s kp kd tau_ff_Nm")
        fb = csv_file(stack, dest, "feedback", common + "q_rad dq_rad_s tau_feedback_Nm byte7")
        event = csv_file(stack, dest, "can_events", "time_ns t_s joint kind op raw")
        with (run/"can.log").open("rb") as lines:
            for line in lines:
                match = FRAME.fullmatch(line.strip())
                item = None
                if match:
                    sec, frac, bus, cid, hexdata = match.groups()
                    ns = int(sec) * 10**9 + int(frac[:9].ljust(9, b'0'))
                    if len(hexdata) % 2 == 0:
                        item = decode(bus.decode(), int(cid, 16), bytes.fromhex(hexdata.decode()), layout)
                if not item:
                    skipped += 1
                    event(["", "", "", "", "unparsed", line.decode(errors="replace").strip()])
                    continue
                joint, kind = item["joint"], item["kind"]
                key = (joint, kind)
                row = [ns, f"{(ns-start)/1e9:.9f}", joint]
                if kind not in ("cmd", "fb"):
                    event(row + [kind, item["op"], line.decode().strip()])
                    continue
                gap = ns-prev[key] if key in prev else None
                prev[key] = ns
                longest[key] = max(longest[key], gap or 0)
                counts[key] += 1
                row.extend(["" if gap is None else gap/1e6, round(item["q"], 7), round(item["dq"], 7)])
                if kind == "cmd":
                    cmd(row + [item["kp"], item["kd"], round(item["tau"], 7)])
                else:
                    fb(row + [round(item["tau"], 7), item["byte7"]])
        summary = csv_file(stack, dest, "coverage", "joint commands feedback max_cmd_gap_ms max_fb_gap_ms")
        for joint in JOINTS:
            a, b = (joint, "cmd"), (joint, "fb")
            summary([joint, counts[a], counts[b],
                     longest[a]/1e6 if counts[a] > 1 else "", longest[b]/1e6 if counts[b] > 1 else ""])
    print(f"CAN 有指令和反馈的关节 {sum(bool(counts[j,'cmd'] and counts[j,'fb']) for j in JOINTS)}/12，"
          f"未解析行数 {skipped}。详见 coverage.csv 和 can_events.csv。")


def stamp_ns(t):
    return t.sec*10**9 + t.nanosec


def xyz(v):
    return [v.x, v.y, v.z]


def export_ros(run, dest, start):
    # deserialize_message is local. Never create publishers or play a bag on the robot.
    from rclpy.serialization import deserialize_message
    from geometry_msgs.msg import Twist
    from rcl_interfaces.msg import Log
    from sensor_msgs.msg import Imu, JointState, Joy
    from std_msgs.msg import Bool, String
    types = {"/imu/data": Imu, "/joint_states": JointState, "/joy": Joy, "/cmd_vel": Twist,
             "/dog_motion/posture": String, "/dog_motion/estop": Bool, "/rosout": Log}
    with ExitStack() as stack:
        common = "time_ns t_s "
        imu = csv_file(stack, dest, "imu", common + "header_ns qx qy qz qw gx gy gz ax ay az")
        joy = csv_file(stack, dest, "joy", common + "header_ns axes buttons")
        vel = csv_file(stack, dest, "cmd_vel", common + "vx vy wz")
        events = csv_file(stack, dest, "events", common + "source_ns topic node value")
        joint = csv_file(stack, dest, "joint_states", common + "header_ns " +
                         " ".join(f"{k}_{j}" for k in ("q", "dq", "tau") for j in JOINTS))
        for db in sorted((run/"bag").glob("*.db3"), key=lambda p: int(p.stem.split("_")[-1])):
            with closing(sqlite3.connect(db.as_uri()+"?mode=ro", uri=True)) as con:
                for ns, topic, data in con.execute(
                        "SELECT m.timestamp, t.name, m.data FROM messages m JOIN topics t "
                        "ON m.topic_id=t.id ORDER BY m.timestamp"):
                    if topic not in types:
                        continue
                    m = deserialize_message(data, types[topic])
                    row = [ns, f"{(ns-start)/1e9:.9f}"]
                    if topic == "/imu/data":
                        imu(row + [stamp_ns(m.header.stamp)] + xyz(m.orientation) + [m.orientation.w]
                            + xyz(m.angular_velocity) + xyz(m.linear_acceleration))
                    elif topic == "/joint_states":
                        idx = {name: i for i, name in enumerate(m.name)}
                        joint(row + [stamp_ns(m.header.stamp)] +
                              [v[idx[j]] if j in idx and idx[j] < len(v) else ""
                               for v in (m.position, m.velocity, m.effort) for j in JOINTS])
                    elif topic == "/joy":
                        joy(row + [stamp_ns(m.header.stamp), list(m.axes), list(m.buttons)])
                    elif topic == "/cmd_vel":
                        vel(row + [m.linear.x, m.linear.y, m.angular.z])
                    elif topic == "/rosout":
                        events(row + [stamp_ns(m.stamp), topic, m.name, m.msg])
                    else:
                        events(row + ["", topic, "", m.data])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="离线解码四路 CAN 和 ROS 记录，不回放。请先 source /opt/ros/humble/setup.bash。")
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    run = args.directory.resolve()
    start = json.loads((run/"session.json").read_text())["start_ns"]
    dest = run / "csv"
    dest.mkdir(exist_ok=True)
    export_ros(run, dest, start)
    export_can(run, dest, start)
    print(dest)
