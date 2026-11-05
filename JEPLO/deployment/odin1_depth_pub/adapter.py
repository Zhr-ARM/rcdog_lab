#!/usr/bin/env python3
"""Offline ODIN1 projection and optional ROS2 -> loopback ZMQ adapter."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import importlib.util
import json
from pathlib import Path
import struct
import sys
import time

import numpy as np


# Loading the leaf module avoids importing the Isaac-dependent task package.
_contract_path = (Path(__file__).resolve().parents[2] / "training" / "rcdog_parkour"
                  / "rcdog_parkour" / "sensor" / "odin_preprocess.py")
_module_spec = importlib.util.spec_from_file_location("_odin1_observation_contract", _contract_path)
if _module_spec is None or _module_spec.loader is None:
    raise ImportError(f"Cannot load shared ODIN1 observation contract: {_contract_path}")
_contract = importlib.util.module_from_spec(_module_spec)
sys.modules[_module_spec.name] = _contract
_module_spec.loader.exec_module(_contract)
OdinObservationSpec = _contract.OdinObservationSpec
project_numpy = _contract.project_numpy


def encode_depth(normalized):
    """Existing wire layout: little-endian uint32 width, height, then float32."""
    image = np.asarray(normalized)
    if image.ndim != 2 or min(image.shape) < 1:
        raise ValueError("Depth must be a nonempty two-dimensional array")
    if not np.isfinite(image).all() or (image < 0).any() or (image > 1).any():
        raise ValueError("Normalized depth must be finite and inside [0,1]")
    height, width = image.shape
    return struct.pack("<II", width, height) + image.astype("<f4").tobytes(order="C")


def decode_depth(payload):
    """Decode the unchanged protocol, useful for offline golden checks."""
    if len(payload) < 8:
        raise ValueError("Incomplete depth header")
    width, height = struct.unpack_from("<II", payload)
    if not width or not height or len(payload) != 8 + width * height * 4:
        raise ValueError("Invalid dimensions or depth payload size")
    return np.frombuffer(payload, dtype="<f4", offset=8).reshape(height, width).copy()


def ros_points_to_xyz(message, read_points, expected_frame_id=None):
    """Use PointField names; padding, field order and byte order belong to ROS."""
    if expected_frame_id is not None and message.header.frame_id != expected_frame_id:
        raise ValueError(f"Expected frame {expected_frame_id!r}, got {message.header.frame_id!r}")
    available = {field.name for field in message.fields}
    if not {"x", "y", "z"}.issubset(available):
        raise ValueError(f"PointCloud2 needs x/y/z fields; got {sorted(available)}")
    rows = read_points(message, field_names=("x", "y", "z"), skip_nans=False)
    if isinstance(rows, np.ndarray) and rows.dtype.names:
        return np.column_stack([rows[key].reshape(-1) for key in ("x", "y", "z")])
    if isinstance(rows, np.ndarray):
        return np.asarray(rows).reshape(-1, 3)
    return np.asarray(list(rows), dtype=np.float64).reshape(-1, 3)


@dataclass
class DepthFrame:
    sequence: int
    result: dict
    metadata: dict
    received_monotonic_ns: int


class Diagnostics:
    def __init__(self, path=None):
        self.file = None
        if path is not None:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            self.file = Path(path).open("a", encoding="utf-8")

    def record(self, event, **fields):
        if self.file:
            item = dict(event=event, wall_time_ns=time.time_ns(), **fields)
            self.file.write(json.dumps(item, allow_nan=False) + "\n")
            self.file.flush()

    def close(self):
        if self.file:
            self.file.close()


class ProjectionAdapter:
    def __init__(self, diagnostics, output_dir=None):
        self.spec = OdinObservationSpec()
        self.diagnostics = diagnostics
        self.output_dir = Path(output_dir) if output_dir is not None else None
        if self.output_dir:
            self.output_dir.mkdir(parents=True, exist_ok=True)
        self.latest = None
        self.sequence = 0

    def accept(self, points, metadata):
        received = time.monotonic_ns()
        result = project_numpy(points, self.spec)
        self.sequence += 1
        metadata = dict(metadata, sequence=self.sequence, input_points=int(len(points)),
                        cells_with_return=int(result["has_return"].sum()),
                        cells_within_range=int(result["within_range"].sum()),
                        spec=self.spec.to_dict())
        frame = DepthFrame(self.sequence, result, metadata, received)
        if self.output_dir:
            stem = Path(metadata.get("source", "ros_frame")).stem
            path = self.output_dir / f"{self.sequence:06d}_{stem}_depth.npz"
            np.savez_compressed(path, **result, metadata_json=json.dumps(metadata))
        self.latest = frame
        self.diagnostics.record("frame", **metadata)
        return frame


class LocalPublisher:
    def __init__(self, port, diagnostics, max_age_ms=250.0):
        if not np.isfinite(max_age_ms) or max_age_ms < 0:
            raise ValueError("max_age_ms must be finite and nonnegative")
        import zmq  # Optional: importing or replaying the adapter does not need ZMQ.
        self.zmq = zmq
        self.diagnostics = diagnostics
        self.max_age_ms = float(max_age_ms)
        self._clock_ns = time.monotonic_ns
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.PUB)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.setsockopt(zmq.SNDHWM, 1)
        self.endpoint = f"tcp://127.0.0.1:{port}"
        try:
            self.socket.bind(self.endpoint)
        except Exception:
            self.close()
            raise
        self.previous_sequence = None

    def publish(self, frame):
        if frame is None:
            return
        now = self._clock_ns()
        age_ms = max(0.0, (now-frame.received_monotonic_ns)/1e6)
        stale = age_ms > self.max_age_ms
        # Do not mutate the captured frame or its offline export. Expiry changes
        # only the network observation; missing input uses the existing all-1 code.
        image = np.ones_like(frame.result["normalized"]) if stale else frame.result["normalized"]
        payload = encode_depth(image)
        self.socket.send(payload, flags=self.zmq.NOBLOCK)
        self.diagnostics.record(
            "publish", sequence=frame.sequence,
            held=self.previous_sequence == frame.sequence,
            stale=stale, max_age_ms=self.max_age_ms,
            header_timestamp_ns=frame.metadata.get("header_timestamp_ns"),
            source_timestamp_ns=frame.metadata.get("source_timestamp_ns"),
            age_since_receive_ms=age_ms,
            payload_bytes=len(payload), endpoint=self.endpoint)
        self.previous_sequence = frame.sequence

    def close(self):
        self.socket.close(linger=0)
        self.context.term()


def load_npz(path):
    with np.load(path, allow_pickle=False) as data:
        if "data" not in data.files:
            raise ValueError(f"{path}: expected dataset XYZ array named 'data'")
        points = np.array(data["data"], copy=True)
        metadata = dict(source=str(path), frame_id="lidar", header_timestamp_ns=None,
                        source_timestamp_ns=None, timestamp_source="absent")
        if "timestamp" in data.files and data["timestamp"].size:
            stamps = data["timestamp"]
            if not np.issubdtype(stamps.dtype, np.integer):
                raise ValueError(f"{path}: per-point timestamps must be integer nanoseconds")
            if stamps.shape != (len(points),):
                raise ValueError(f"{path}: timestamp count differs from XYZ count")
            metadata.update(source_timestamp_ns=int(stamps.min()),
                            point_timestamp_max_ns=int(stamps.max()),
                            timestamp_source="point_timestamp_min_ns")
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"{path}: expected XYZ shape [N,3]")
    return points, metadata


def run_offline(args, adapter, publisher):
    source = Path(args.input_npz)
    paths = sorted(source.glob("*.npz")) if source.is_dir() else [source]
    if args.max_frames:
        paths = paths[:args.max_frames]
    if not paths or any(not path.is_file() for path in paths):
        raise ValueError(f"No NPZ input frames found: {source}")
    if publisher is None:
        for path in paths:
            adapter.accept(*load_npz(path))
        return
    # Source replay and publication are separate clocks, so held frames are explicit.
    start = time.monotonic()
    next_source = start
    next_publish = start + .2  # Allow a local subscriber to complete its handshake.
    index = 0
    last_input = start
    while True:
        now = time.monotonic()
        if args.run_seconds and now-start >= args.run_seconds:
            break
        if index < len(paths) and now >= next_source:
            adapter.accept(*load_npz(paths[index]))
            index += 1
            last_input = time.monotonic()
            next_source = start + index/args.source_hz
        now = time.monotonic()
        if now >= next_publish:
            publisher.publish(adapter.latest)
            next_publish = now + 1/args.publish_hz
        if index == len(paths) and not args.run_seconds and now-last_input >= .3:
            break
        time.sleep(.001)


def run_ros2(args, adapter, publisher):
    # No ROS module is imported by offline conversion or golden tests.
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import PointCloud2
    from sensor_msgs_py import point_cloud2

    class OdinDepthNode(Node):
        def __init__(self):
            super().__init__("odin1_depth_pub")
            self.subscription = self.create_subscription(
                PointCloud2, args.topic, self.on_cloud, qos_profile_sensor_data)
            self.timer = self.create_timer(1/args.publish_hz, self.on_timer) if publisher else None

        def on_cloud(self, message):
            try:
                frame_id = message.header.frame_id
                points = ros_points_to_xyz(message, point_cloud2.read_points, args.expected_frame_id)
                stamp = message.header.stamp
                adapter.accept(points, dict(
                    source="ros_frame", frame_id=frame_id,
                    header_timestamp_ns=int(stamp.sec)*1_000_000_000+int(stamp.nanosec),
                    source_timestamp_ns=None, timestamp_source="ros_header",
                    available_fields=[field.name for field in message.fields]))
            except (ValueError, TypeError, KeyError) as error:
                adapter.diagnostics.record("input_error", message=str(error))
                self.get_logger().error(str(error))

        def on_timer(self):
            publisher.publish(adapter.latest)

    rclpy.init(args=[])
    node = OdinDepthNode()
    start = time.monotonic()
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=.05)
            if args.max_frames and adapter.sequence >= args.max_frames:
                break
            if args.run_seconds and time.monotonic()-start >= args.run_seconds:
                break
    finally:
        node.destroy_node()
        rclpy.shutdown()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--input-npz", help="One Elevator-VIGS frame or a directory of frames")
    mode.add_argument("--ros2", action="store_true", help="Subscribe to a real PointCloud2 topic")
    parser.add_argument("--output-dir", type=Path, help="Write range/mask/count/normalized NPZ files")
    parser.add_argument("--diagnostics-jsonl", type=Path)
    parser.add_argument("--publish", action="store_true", help="Enable optional loopback-only ZMQ PUB")
    parser.add_argument("--port", type=int, default=5560)
    parser.add_argument("--publish-hz", type=float, default=10.0)
    parser.add_argument("--max-age-ms", type=float, default=250.0,
                        help="Publish missing input after this local receive age; engineering default, not measured latency")
    parser.add_argument("--source-hz", type=float, default=10.0, help="Offline replay input rate when publishing")
    parser.add_argument("--max-frames", type=int, default=0, help="0 means all offline frames / unlimited ROS frames")
    parser.add_argument("--run-seconds", type=float, default=0.0, help="Bound ROS or publishing duration; 0 uses mode defaults")
    parser.add_argument("--topic", default="/odin1/cloud_raw")
    parser.add_argument("--expected-frame-id", help="Reject a ROS message in an unexpected coordinate frame")
    args = parser.parse_args(argv)
    if (args.publish_hz <= 0 or args.source_hz <= 0 or not np.isfinite(args.publish_hz)
            or not np.isfinite(args.source_hz) or args.max_frames < 0
            or args.run_seconds < 0 or not np.isfinite(args.run_seconds)
            or args.max_age_ms < 0 or not np.isfinite(args.max_age_ms)
            or not 1 <= args.port <= 65535):
        parser.error("Rates must be finite and positive; limits nonnegative; port in 1..65535")
    if args.input_npz and args.output_dir is None:
        args.output_dir = Path.cwd() / "odin1_depth_output"
    diagnostics = Diagnostics(args.diagnostics_jsonl)
    publisher = None
    try:
        adapter = ProjectionAdapter(diagnostics, args.output_dir)
        publisher = LocalPublisher(args.port, diagnostics, args.max_age_ms) if args.publish else None
        diagnostics.record("start", mode="ros2" if args.ros2 else "offline",
                           spec=adapter.spec.to_dict(), publish_hz=args.publish_hz,
                           source_hz=args.source_hz if args.input_npz else None,
                           max_age_ms=args.max_age_ms,
                           endpoint=publisher.endpoint if publisher else None)
        if args.ros2:
            run_ros2(args, adapter, publisher)
        else:
            run_offline(args, adapter, publisher)
        print(f"ODIN1 frames={adapter.sequence}; output={args.output_dir}; "
              f"ZMQ={publisher.endpoint if publisher else 'disabled'}")
    except KeyboardInterrupt:
        print("ODIN1 adapter stopped")
    finally:
        if publisher:
            publisher.close()
        diagnostics.close()


if __name__ == "__main__":
    main()
