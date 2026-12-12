"""Offline decoder for rc_dog2027 J60 classic CAN recordings.

Use decode(bus, can_id, payload[:dlc], layout) with the recorded hardware map.
Both control kinds report joint-side q [rad], dq [rad/s] and tau [N m],
plus the original motor-side values with a motor_ prefix. For kind='cmd',
tau is feedforward only. kp and kd are joint-side proportional and damping
gains. For kind='fb', byte7 is intentionally opaque. A feedback sample
does not identify its corresponding command or establish motor health.

Sources: dog_real_control/j60_protocol.{hpp,cpp}, j60_can_bus.cpp,
j60_system.hpp, description/hardware_common.hpp and the real branch of
description/urdf/robot.urdf.xacro. The real-robot snapshot has zero position offsets.
Changing the wiring, transmission or zeroing requires rechecking this map.
Run python3 -B j60_decode.py for offline tests.
"""

import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path
from typing import Optional


# Before the leg mapping fix the driver hard-coded these channel identities.
_LEGACY = {
    "can_lf": ("fl", 0, (-1, 1, -1)),
    "can_rf": ("fr", 3, (-1, -1, 1)),
    "can_lh": ("rl", 6, (1, 1, -1)),
    "can_rh": ("rr", 9, (1, -1, 1)),
}
_AXIS = ("hip", "thigh", "calf")
_REDUCTION = (1, 1, 2)


def load_layout(path):
    """Read only literal leg attributes. Never execute a recording's Xacro."""
    root = ET.parse(path).getroot()
    system = next(s for s in root.iter("ros2_control")
                  if s.findtext("hardware/plugin") == "dog_real_control/J60System")
    legs = system.findall("{http://www.ros.org/wiki/xacro}dog_leg")
    order = ("fl", "fr", "rl", "rr")
    if len(legs) != 4 or {leg.get("prefix") for leg in legs} != set(order):
        raise ValueError("Invalid physical leg map")
    if not any("can_interface" in leg.attrib for leg in legs):
        return _LEGACY
    result = {}
    for leg in legs:
        prefix = leg.attrib["prefix"]
        bus = leg.attrib["can_interface"]
        signs = tuple(float(leg.attrib[axis + "_dir"]) for axis in _AXIS)
        if not bus or bus in result or not all(v in (-1, 1) for v in signs):
            raise ValueError(f"Invalid transmission for {prefix} on {bus}")
        result[bus] = (prefix, order.index(prefix) * 3, signs)
    return result


# Operation -> (name, request DLC, response DLC).
_OPS = {
    1: ("disable", 0, 1),
    2: ("enable", 0, 1),
    4: ("control", 8, 8),
    6: ("set_zero", 0, 1),
    9: ("set_can_timeout", 1, 1),
    17: ("error_reset", 0, 1),
    22: ("get_version", 0, 4),
    23: ("get_status", 0, 2),
    24: ("get_config", 0, 8),
}


def _scaled(word: int, shift: int, bits: int) -> float:
    """Unsigned code spanning [-40, 40] including both endpoints."""
    mask = (1 << bits) - 1
    return ((word >> shift) & mask) * 80.0 / mask - 40.0


@lru_cache(maxsize=1)
def source_layout():
    return load_layout(Path(__file__).resolve().parents[2] / "description/urdf/robot.urdf.xacro")


def decode(bus: str, can_id: int, data: bytes, layout=None) -> Optional[dict]:
    """Return a decoded frame or None for unsupported IDs, buses or DLCs."""
    if layout is None:
        layout = source_layout()
    if (not isinstance(bus, str) or bus not in layout
            or not isinstance(can_id, int) or not 0 <= can_id <= 0x7ff
            or not isinstance(data, (bytes, bytearray, memoryview))):
        return None
    motor = can_id & 0x0f
    code = can_id >> 5
    reply = bool(can_id & 0x10)
    if motor >= 3 or code not in _OPS:
        return None
    op, req_len, reply_len = _OPS[code]
    if len(data) != (reply_len if reply else req_len):
        return None
    leg, base, signs = layout[bus]
    sign, ratio = signs[motor], _REDUCTION[motor]
    result = dict(bus=bus, can_id=can_id, motor_id=motor, index=base + motor,
                  leg=leg, joint=f"{leg}_{_AXIS[motor]}_joint", direction=sign,
                  reduction=ratio, op=op)

    if code == 4:
        word = int.from_bytes(data, "little")
        if reply:
            # Position 20, velocity 20, torque 16, unparsed final byte.
            q = _scaled(word, 0, 20)
            dq = _scaled(word, 20, 20)
            tau = _scaled(word, 40, 16)
            result.update(kind="fb", byte7=data[7])
        else:
            # Position 16, velocity 14, Kp 10, Kd 8, feedforward 16.
            q = _scaled(word, 0, 16)
            dq = _scaled(word, 16, 14)
            kp = (word >> 30) & 0x3ff
            kd = ((word >> 40) & 0xff) / 5.0
            tau = _scaled(word, 48, 16)
            result.update(kind="cmd", kp=kp * ratio**2, kd=kd * ratio**2,
                          motor_kp=kp, motor_kd=kd)
        result.update(motor_q=q, motor_dq=dq, motor_tau=tau,
                      q=sign * q / ratio, dq=sign * dq / ratio,
                      tau=sign * ratio * tau)
        return result

    if not reply:
        result.update(kind="req")
        if code == 9:
            result.update(timeout_raw=data[0])
    elif reply_len == 1:
        result.update(kind="ack", ack_raw=data[0], ok=data[0] == 0)
    else:
        # The local readback only establishes raw version and status bytes.
        result.update(kind="reply", raw_hex=data.hex())
        if code == 24:
            if data[2] != motor:
                return None
            limit = int.from_bytes(data[6:8], "big")
            result.update(timeout_raw=data[3],
                          bandwidth_hz=int.from_bytes(data[4:6], "big"),
                          current_limit_raw=limit, current_limit_a=40.0 * limit / 65535)
    return result


if __name__ == "__main__":
    import unittest
    from functools import partial
    legacy = partial(decode, layout=_LEGACY)

    class DecodeTests(unittest.TestCase):
        def test_real_map(self):
            for i, bus in enumerate(("can_rh", "can_lh", "can_rf", "can_lf")):
                for m in range(3):
                    d = decode(bus, 0x90 + m, bytes(8))
                    self.assertEqual(d["index"], 3*i + m)
                    self.assertEqual(d["direction"], ((-1, -1, 1), (-1, 1, -1),
                                                      (1, -1, 1), (1, 1, -1))[i][m])

        def test_cmd_cross_byte_fields(self):
            d = legacy("can_rf", 0x081, bytes.fromhex("341267e50806cdab"))
            self.assertEqual((d["kind"], d["joint"], d["index"]), ("cmd", "fr_thigh_joint", 4))
            self.assertEqual((d["kp"], d["kd"]), (35, 1.2))
            self.assertAlmostEqual(d["q"], 34.31143663691157)
            self.assertAlmostEqual(d["dq"], -6.755783434047487)
            self.assertAlmostEqual(d["tau"], -13.688563363088427)

        def test_calf_gains_and_zero_quantization(self):
            d = legacy("can_lf", 0x082, bytes.fromhex("0080002003020080"))
            self.assertEqual((d["motor_kp"], d["motor_kd"]), (12, 0.4))
            self.assertEqual((d["kp"], d["kd"]), (48, 1.6))
            self.assertAlmostEqual(d["q"], -20 / 65535)
            self.assertAlmostEqual(d["dq"], -20 / 16383)
            self.assertAlmostEqual(d["tau"], -80 / 65535)

        def test_feedback_and_opaque_byte(self):
            d = legacy("can_lh", 0x092, bytes.fromhex("4523e1cdab8967e7"))
            self.assertEqual((d["kind"], d["index"], d["byte7"]), ("fb", 8, 0xe7))
            self.assertAlmostEqual(d["q"], 34.31113654245047 / 2)
            self.assertAlmostEqual(d["dq"], -13.68886345754953 / 2)
            self.assertAlmostEqual(d["tau"], 7.644769970244909 * 2)

        def test_endpoints(self):
            d = legacy("can_rh", 0x080, b"\xff" * 8)
            self.assertEqual((d["q"], d["dq"], d["tau"], d["kp"], d["kd"]),
                             (40, 40, 40, 1023, 51))
            f = legacy("can_rh", 0x090, bytes(8))
            self.assertEqual((f["q"], f["dq"], f["tau"]), (-40, -40, -40))

        def test_maintenance_and_readback(self):
            bus = "can_lf"
            self.assertEqual(legacy(bus, 0x040, b"")["op"], "enable")
            self.assertFalse(legacy(bus, 0x050, b"\x01")["ok"])
            self.assertEqual(legacy(bus, 0x120, b"\x03")["timeout_raw"], 3)
            self.assertEqual(legacy(bus, 0x2f1, bytes(2))["raw_hex"], "0000")
            cfg = legacy(bus, 0x312, bytes.fromhex("5e0002000064b332"))
            self.assertEqual(cfg["bandwidth_hz"], 100)
            self.assertAlmostEqual(cfg["current_limit_a"], 28, places=3)

        def test_unknown_or_malformed(self):
            for cid in (0x83, 0x93, 0x10, 0x80000080, 0x40000080, -1):
                self.assertIsNone(legacy("can_lf", cid, bytes(8)))
            self.assertIsNone(legacy("can_lf", 0x90, bytes(7)))
            self.assertIsNone(legacy("can_lf", 0x312, bytes(8)))
            self.assertIsNone(legacy("unknown", 0x80, bytes(8)))

    unittest.main()
