"""
vf_serial.py — VitalFlow console serial data stream (RJ45 / RS232)
====================================================================
Implements the protocol described in the VitalFlow console Instructions for
Use, Appendix B "Information for data transmission" (MAPS ID 531131-021):

    Physical : RS232, 115200 baud, 8 data bits, no parity, 1 stop bit, no flow ctrl
    Link     : STX (0x02) | data packet | CRC32 (4 bytes) | ETX (0x03)
               DLE (0x10) escapes any STX/ETX/DLE value inside data or CRC
    Packet   : 12-byte header + payload (padded with zeros to a multiple of 4)
               byte 0 source node  (console = 0x04)
               byte 1 destination  (hospital equipment = 0x05)
               byte 2 message type (Report = 0x06, no reply expected)
               byte 3 message ID   (A..E = 0x70..0x74)
               bytes 4-5 sequence, 6-7 response sequence, 8-9 payload length,
               byte 10 retry count, byte 11 unused
    Payloads : Message A (every reading), B (device info), C and D (alarm
               limits, bubble, faults), E (system issue, batteries, case no.)

The console only TRANSMITS (all messages are Report type). This receiver is
therefore strictly passive: it never writes a single byte to the port.

WHAT THE DOCUMENT DOES NOT SPECIFY (handled by auto-detection, see below)
  * which CRC32 variant is used        -> 8 candidates are tried, the one that
                                          matches consecutive frames is locked in
  * byte order of floats / integers    -> decided on plausibility of Message A
  * text of "Overall alarm status"     -> any non-empty value other than
                                          none/normal/ok/off is treated as alarm;
                                          all distinct values seen are reported
  * format of the 32-byte dateTime     -> parsed with the formats used by the
                                          USB case-log export; falls back to
                                          the receiver clock
  * unit of so2In/so2Out               -> the document says "mmHg" in the field
                                          table; the USB export and the app use
                                          percent, so they are treated as %

Everything the receiver learns is exposed through SerialReceiver.status() so the
dashboard can show it and so problems are visible during the first test.

Author: VF Analyst project
"""

from __future__ import annotations

import logging
import math
import os
import struct
import threading
import time
import zlib
from collections import Counter, deque
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Optional

logger = logging.getLogger(__name__)

# ── Protocol constants (IFU Appendix B) ──────────────────────────────────────
STX, ETX, DLE = 0x02, 0x03, 0x10
NODE_CONSOLE, NODE_HOSPITAL = 0x04, 0x05
MSG_REPORT = 0x06
MSG_IDS = {0x70: "A", 0x71: "B", 0x72: "C", 0x73: "D", 0x74: "E"}
HEADER_LEN = 12
MAX_PAYLOAD = 512
MAX_BODY = HEADER_LEN + MAX_PAYLOAD + 4 + 8          # header + payload + CRC + slack

SERIAL_SETTINGS = dict(baudrate=115200, bytesize=8, parity="N", stopbits=1)

# Payload layouts: (field name, struct code). Sizes follow the IFU tables.
LAYOUTS: dict[str, list[tuple[str, str]]] = {
    "A": [("dateTime", "32s"), ("overallAlarmState", "20s"),
          ("pressureIn", "f"), ("pressureOut", "f"), ("pressureDelta", "f"),
          ("so2In", "f"), ("so2Out", "f"), ("temperatureOut", "f"), ("flow", "f"),
          ("measuredRpm", "i"), ("pumpSpeedSetpoint", "i"),
          ("flowProbZeroed", "?"), ("so2CalData", "32s"),
          ("powerAttached", "?"), ("muteActive", "?"),
          ("overrideActive", "?"), ("screenLocked", "?")],
    "B": [("dateTime", "32s"), ("deviceId", "20s"), ("guiSwVersion", "20s"),
          ("scSwVersion", "20s"), ("mcSwVersion", "20s"), ("oxyConnected", "?"),
          ("oxyId", "20s"), ("oxySwVersion", "20s"),
          ("flowLimitLow", "20s"), ("flowLimitHigh", "20s")],
    "C": [("dateTime", "32s"),
          ("pressureInLimitLow", "20s"), ("pressureInLimitHigh", "20s"),
          ("pressureOutLimitLow", "20s"), ("pressureOutLimitHigh", "20s"),
          ("pressureDeltaLimitLow", "20s"), ("pressureDeltaLimitHigh", "20s"),
          ("so2InLimitLow", "20s"), ("so2InLimitHigh", "20s"),
          ("so2OutLimitLow", "20s")],
    "D": [("dateTime", "32s"), ("temperatureOutLimitLow", "20s"),
          ("temperatureOutLimitHigh", "20s"), ("bubbleAlarmActive", "20s"),
          ("technicalFault", "148s")],
    "E": [("dateTime", "32s"), ("systemIssue", "148s"),
          ("batteryHealth1", "20s"), ("batteryHealth2", "20s"),
          ("caseNumber", "i")],
}


def _struct_for(msg: str, endian: str) -> struct.Struct:
    fmt = endian + "".join(code for _, code in LAYOUTS[msg])
    return struct.Struct(fmt)


# Packed layouts (no padding: strings and bools have alignment 1, floats and ints
# fall on 4-byte offsets, so this is identical to the C struct layout).
_STRUCTS = {(m, e): _struct_for(m, e) for m in LAYOUTS for e in ("<", ">")}
PAYLOAD_SIZE = {m: _STRUCTS[(m, "<")].size for m in LAYOUTS}   # A=125 B=193 C=212 D=240 E=224


# ─────────────────────────────────────────────────────────────────────────────
# CRC32 candidates
# ─────────────────────────────────────────────────────────────────────────────
# The IFU says "CRC32" and mentions an on-chip hardware CRC generator that works
# on 32-bit words, but does not give polynomial/initial value/bit order. These
# are the usual candidates; the receiver locks onto whichever one matches.

def _make_table() -> list[int]:
    t = []
    for i in range(256):
        c = i << 24
        for _ in range(8):
            c = ((c << 1) ^ 0x04C11DB7) if c & 0x80000000 else (c << 1)
            c &= 0xFFFFFFFF
        t.append(c)
    return t


_TABLE = _make_table()


def crc_mpeg2(data: bytes, init: int = 0xFFFFFFFF) -> int:
    """CRC-32/MPEG-2 (poly 0x04C11DB7, no reflection, no final xor)."""
    c = init
    for b in data:
        c = ((c << 8) & 0xFFFFFFFF) ^ _TABLE[((c >> 24) ^ b) & 0xFF]
    return c


def _words_reversed(data: bytes) -> bytes:
    """Feed little-endian 32-bit words MSB-first (STM32-style hardware CRC)."""
    n = len(data) - len(data) % 4
    return b"".join(data[i:i + 4][::-1] for i in range(0, n, 4)) + data[n:]


CRC_ALGOS: dict[str, Callable[[bytes], int]] = {
    "zlib":       lambda d: zlib.crc32(d) & 0xFFFFFFFF,
    "jamcrc":     lambda d: (zlib.crc32(d) ^ 0xFFFFFFFF) & 0xFFFFFFFF,
    "mpeg2":      crc_mpeg2,
    "stm32-word": lambda d: crc_mpeg2(_words_reversed(d)),
}


def crc_variants(data: bytes, payload_end: int) -> dict[str, bytes]:
    """All candidate CRC byte strings for this packet (name -> 4 bytes)."""
    out: dict[str, bytes] = {}
    scopes = {"padded": data}
    if payload_end != len(data):
        scopes["unpadded"] = data[:payload_end]
    for scope, buf in scopes.items():
        for name, fn in CRC_ALGOS.items():
            value = fn(buf)
            for order in ("le", "be"):
                key = f"{name}/{order}" + ("" if scope == "padded" else "/unpadded")
                out[key] = value.to_bytes(4, "little" if order == "le" else "big")
    return out


class CrcVerifier:
    """
    Learns which CRC variant the console uses.

    learning   : frames that pass every structural check are accepted while the
                 variants are compared (a wrong CRC guess must not lose data)
    locked     : one variant matched >= LOCK_AFTER frames; from now on frames
                 failing it are discarded
    unverified : no variant ever matched after GIVE_UP structurally valid frames.
                 Frames are still accepted (the structure check is strict) but
                 the dashboard shows "CRC not verified".
    """
    LOCK_AFTER = 5
    GIVE_UP = 20
    RELEARN_AFTER = 20          # consecutive failures after lock -> start over

    def __init__(self) -> None:
        self.mode = "learning"
        self.locked: Optional[str] = None
        self.counts: Counter = Counter()
        self.unmatched = 0
        self.failed = 0
        self._consec_fail = 0

    def check(self, data: bytes, payload_end: int, crc_bytes: bytes) -> bool:
        variants = crc_variants(data, payload_end)
        if self.locked:
            expect = variants.get(self.locked) or variants.get(self.locked.replace("/unpadded", ""))
            if expect == crc_bytes:
                self._consec_fail = 0
                return True
            self.failed += 1
            self._consec_fail += 1
            if self._consec_fail >= self.RELEARN_AFTER:
                logger.warning("CRC variant %s stopped matching — relearning", self.locked)
                self.locked, self.mode = None, "learning"
                self.counts.clear()
                self.unmatched = 0
                self._consec_fail = 0
            return False

        matched = [k for k, v in variants.items() if v == crc_bytes]
        if matched:
            for k in matched:
                self.counts[k] += 1
            best, n = self.counts.most_common(1)[0]
            if n >= self.LOCK_AFTER:
                self.locked, self.mode = best, "locked"
                logger.info("CRC variant locked: %s", best)
        else:
            self.unmatched += 1
            if self.unmatched >= self.GIVE_UP and not self.counts:
                if self.mode != "unverified":
                    logger.warning("No CRC32 variant matches — running UNVERIFIED")
                self.mode = "unverified"
        return True


# ─────────────────────────────────────────────────────────────────────────────
# Link layer: STX / ETX / DLE framing
# ─────────────────────────────────────────────────────────────────────────────

class FrameDecoder:
    """
    Incremental de-framer. feed(bytes) returns the list of complete frame bodies
    (data packet + 4 CRC bytes, DLE stuffing removed). No checks are done here.
    Per the IFU an unexpected STX inside a frame flushes the buffer (resync).
    """

    def __init__(self) -> None:
        self._buf = bytearray()
        self._in_frame = False
        self._escape = False
        self.frames = 0
        self.resyncs = 0
        self.oversize = 0
        self.garbage_bytes = 0

    def feed(self, chunk: bytes) -> list[bytes]:
        out: list[bytes] = []
        for b in chunk:
            if not self._in_frame:
                if b == STX:
                    self._in_frame, self._escape = True, False
                    self._buf.clear()
                else:
                    self.garbage_bytes += 1
                continue
            if self._escape:
                self._buf.append(b)
                self._escape = False
            elif b == DLE:
                self._escape = True
            elif b == STX:                      # unexpected start -> resync
                self.resyncs += 1
                self._buf.clear()
            elif b == ETX:
                self.frames += 1
                out.append(bytes(self._buf))
                self._buf.clear()
                self._in_frame = False
            else:
                self._buf.append(b)
            if len(self._buf) > MAX_BODY:
                self.oversize += 1
                self._buf.clear()
                self._in_frame = False
        return out


# ─────────────────────────────────────────────────────────────────────────────
# Frame builder (used by the test simulator and the unit tests)
# ─────────────────────────────────────────────────────────────────────────────

def stuff(raw: bytes) -> bytes:
    out = bytearray()
    for b in raw:
        if b in (STX, ETX, DLE):
            out.append(DLE)
        out.append(b)
    return bytes(out)


def build_frame(msg_id: int, payload: bytes, seq: int = 0, endian: str = "<",
                crc: str = "zlib/le", src: int = NODE_CONSOLE,
                dst: int = NODE_HOSPITAL, mtype: int = MSG_REPORT) -> bytes:
    """Build one on-the-wire frame exactly as described in Appendix B."""
    bo = "little" if endian == "<" else "big"
    plen = len(payload)
    padded = payload + b"\x00" * (-plen % 4)
    header = (bytes([src, dst, mtype, msg_id]) + (seq & 0xFFFF).to_bytes(2, bo)
              + (0).to_bytes(2, bo) + plen.to_bytes(2, bo) + bytes([0, 0]))
    data = header + padded
    variants = crc_variants(data, HEADER_LEN + plen)
    crc_bytes = variants.get(crc) or variants[crc.replace("/unpadded", "")]
    return bytes([STX]) + stuff(data + crc_bytes) + bytes([ETX])


def pack_message(msg: str, values: dict, endian: str = "<") -> bytes:
    """Serialise a message payload (strings are NUL-padded)."""
    st = _STRUCTS[(msg, endian)]
    args = []
    for name, code in LAYOUTS[msg]:
        v = values.get(name)
        if code.endswith("s"):
            size = int(code[:-1])
            args.append(str(v if v is not None else "").encode("latin-1")[:size])
        elif code == "?":
            args.append(bool(v))
        elif code == "i":
            args.append(int(v or 0))
        else:
            args.append(float(v if v is not None else float("nan")))
    return st.pack(*args)


# ─────────────────────────────────────────────────────────────────────────────
# Application layer: header + payload decoding
# ─────────────────────────────────────────────────────────────────────────────

def _text(raw: bytes) -> str:
    return raw.split(b"\x00", 1)[0].decode("latin-1", errors="replace").strip()


def _plausible_a(v: dict) -> int:
    """How many Message A fields look physically sensible (decides byte order)."""
    def ok(x, lo, hi):
        return isinstance(x, float) and not math.isnan(x) and lo <= x <= hi
    score = 0
    score += ok(v["flow"], -3, 12)
    for k in ("pressureIn", "pressureOut", "pressureDelta"):
        score += ok(v[k], -400, 1500)
    for k in ("so2In", "so2Out"):
        score += ok(v[k], 0, 100)
    score += ok(v["temperatureOut"], 0, 45)
    score += 0 <= v["measuredRpm"] <= 4500
    score += 0 <= v["pumpSpeedSetpoint"] <= 4500
    return score


MIN_PLAUSIBLE_A = 6   # of 9 numeric fields of Message A must be in a physical range


class ParsedMessage:
    __slots__ = ("msg", "seq", "fields", "rx_time", "endian")

    def __init__(self, msg, seq, fields, rx_time, endian):
        self.msg, self.seq, self.fields = msg, seq, fields
        self.rx_time, self.endian = rx_time, endian


class MessageParser:
    """De-framed bodies -> ParsedMessage, with all structural checks and counters."""

    def __init__(self, byte_order: Optional[str] = None) -> None:
        # byte_order: "<" / ">" to force, None to auto-detect
        self.forced = byte_order
        self.endian: Optional[str] = byte_order        # locked value
        self.crc = CrcVerifier()
        self.stats = Counter()
        self.msg_counts: Counter = Counter()

    def parse(self, body: bytes, rx_time: float) -> Optional[ParsedMessage]:
        s = self.stats
        if len(body) < HEADER_LEN + 4:
            s["reject_short"] += 1
            return None
        data, crc_bytes = body[:-4], body[-4:]
        src, dst, mtype, mid = data[0], data[1], data[2], data[3]
        if (src, dst, mtype) != (NODE_CONSOLE, NODE_HOSPITAL, MSG_REPORT) or mid not in MSG_IDS:
            s["reject_header"] += 1
            return None

        # 16-bit fields: little-endian is expected (ARM); fall back to big-endian
        # only if the length matches the frame size that way and not the other.
        plen = hint = None
        for bo, name in (("little", "<"), ("big", ">")):
            p = int.from_bytes(data[8:10], bo)
            if p <= MAX_PAYLOAD and HEADER_LEN + p + (-p % 4) == len(data):
                plen, hint = p, name
                seq = int.from_bytes(data[4:6], bo)
                break
        if plen is None:
            s["reject_length"] += 1
            return None

        msg = MSG_IDS[mid]
        if plen < PAYLOAD_SIZE[msg]:
            s["reject_payload_size"] += 1
            return None

        if not self.crc.check(data, HEADER_LEN + plen, crc_bytes):
            s["reject_crc"] += 1
            return None

        payload = data[HEADER_LEN:HEADER_LEN + plen]
        endian = self.endian
        if endian is None:                               # still deciding
            order = [hint, ">" if hint == "<" else "<"]
            if msg == "A":
                scores = {e: _plausible_a(self._unpack("A", payload, e)) for e in order}
                endian = max(order, key=lambda e: (scores[e], e == order[0]))
                if scores[endian] >= scores[order[1 - order.index(endian)]] + 2:
                    self.endian = endian
                    logger.info("Byte order locked: %s", "little" if endian == "<" else "big")
            else:
                endian = hint
        fields = self._unpack(msg, payload, endian)
        if msg == "A" and _plausible_a(fields) < MIN_PLAUSIBLE_A:
            # structurally valid frame but the numbers are not physical values:
            # never show them (wrong byte order / layout / noise).
            s["reject_implausible"] += 1
            return None
        s["ok"] += 1
        self.msg_counts[msg] += 1
        return ParsedMessage(msg, seq, fields, rx_time, endian)

    @staticmethod
    def _unpack(msg: str, payload: bytes, endian: str) -> dict:
        st = _STRUCTS[(msg, endian)]
        vals = st.unpack_from(payload, 0)
        out = {}
        for (name, code), v in zip(LAYOUTS[msg], vals):
            out[name] = _text(v) if code.endswith("s") else v
        return out


# ─────────────────────────────────────────────────────────────────────────────
# Mapping to the dashboard's measurement row
# ─────────────────────────────────────────────────────────────────────────────

_NO_ALARM = {"", "none", "no alarm", "no_alarm", "noalarm", "normal", "ok", "off",
             "clear", "inactive", "--", "0", "false", "idle"}


def alarm_is_active(text: str) -> bool:
    """'Alarm' (as in the USB export) is active; empty/none/normal/ok are not."""
    return text.strip().lower() not in _NO_ALARM


def parse_console_time(text: str) -> Optional[datetime]:
    """Console date/time string -> naive datetime, using the USB-export formats."""
    text = (text or "").strip()
    if not text:
        return None
    formats = ["%Y.%m.%d %H:%M:%S.%f", "%Y.%m.%d %H:%M:%S", "%Y-%m-%d %H:%M:%S.%f",
               "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S",
               "%d/%m/%Y %H:%M:%S", "%d.%m.%Y %H:%M:%S"]
    for f in formats:
        try:
            return datetime.strptime(text, f)
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def _f(x) -> float:
    """Float field -> value, NaN for NaN/inf (sensor not connected)."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return x if math.isfinite(x) else float("nan")


def message_a_to_row(fields: dict, rx_dt: datetime, case_id: str = "LIVE",
                     ts: Optional[datetime] = None) -> dict:
    ts = ts or parse_console_time(fields["dateTime"]) or rx_dt
    state = fields["overallAlarmState"]
    return {
        "timestamp":           ts.isoformat(sep=" ", timespec="milliseconds"),
        "case_id":             case_id,
        "flow_rate_lpm":       _f(fields["flow"]),
        "pressure_pre_mmhg":   _f(fields["pressureIn"]),
        "pressure_post_mmhg":  _f(fields["pressureOut"]),
        "pressure_delta_mmhg": _f(fields["pressureDelta"]),
        "sat_pre_pct":         _f(fields["so2In"]),
        "sat_post_pct":        _f(fields["so2Out"]),
        "temp_post_c":         _f(fields["temperatureOut"]),
        "pump_speed_rpm":      float(fields["measuredRpm"]),
        "pump_setpoint_rpm":   float(fields["pumpSpeedSetpoint"]),
        "alarm_active":        int(alarm_is_active(state)),
        "alarm_overall":       state,
        "power_attached":      int(bool(fields["powerAttached"])),
        "mute_active":         int(bool(fields["muteActive"])),
        "override_active":     int(bool(fields["overrideActive"])),
        "_rx_dt":              rx_dt,
    }


class RowAggregator:
    """
    The console may send Message A faster than once a second (the USB export
    holds ~8 readings/s at the start of a case). The dashboard's 4-hour buffer is
    sized for 1 row/s, so readings are reduced to one row per interval: the last
    reading of the interval, with alarm_active = 1 if any reading had it.
    """

    def __init__(self, interval_s: float = 1.0) -> None:
        self.interval = interval_s
        self._row: Optional[dict] = None
        self._alarm = 0
        self._bucket: Optional[int] = None

    def add(self, row: dict, mono: float) -> Optional[dict]:
        bucket = int(mono // self.interval)
        done = None
        if self._bucket is not None and bucket != self._bucket:
            done = self._take()
        self._bucket = bucket
        self._alarm = max(self._alarm, row["alarm_active"])
        self._row = row
        return done

    def flush_if_due(self, mono: float) -> Optional[dict]:
        if self._row is not None and int(mono // self.interval) != self._bucket:
            return self._take()
        return None

    def _take(self) -> Optional[dict]:
        row, self._row = self._row, None
        if row is None:
            return None
        row = dict(row)
        row["alarm_active"] = self._alarm
        self._alarm, self._bucket = 0, None
        row.pop("_rx_dt", None)
        return row


# ─────────────────────────────────────────────────────────────────────────────
# Serial helpers
# ─────────────────────────────────────────────────────────────────────────────

def serial_available() -> bool:
    try:
        import serial  # noqa: F401
        return True
    except ImportError:
        return False


def list_serial_ports() -> list[tuple[str, str]]:
    """[(device, description)] with USB-serial adapters first."""
    try:
        from serial.tools import list_ports
    except ImportError:
        return []
    ports = [(p.device, p.description or "") for p in list_ports.comports()]
    usb_first = lambda d: (0 if ("USB" in d[0] or "ACM" in d[0] or "usb" in d[0]) else 1, d[0])
    return sorted(ports, key=usb_first)


# ─────────────────────────────────────────────────────────────────────────────
# Receiver thread
# ─────────────────────────────────────────────────────────────────────────────

class SerialReceiver(threading.Thread):
    """
    Reads the console stream, decodes it and pushes one row per interval into the
    LiveBuffer. The thread reconnects with back-off if the adapter is unplugged.
    It never transmits.
    """

    RECONNECT_DELAY_SEC = 3
    MAX_RECONNECT_DELAY = 30
    READ_TIMEOUT_SEC = 0.5
    RAWLOG_MAX_BYTES = 200 * 1024 * 1024

    def __init__(self, buffer, port: str, stop_event: threading.Event,
                 baudrate: int = 115200, rawlog_path: Optional[str] = None,
                 row_interval_s: float = 1.0, byte_order: Optional[str] = None):
        super().__init__(daemon=True, name="SerialReceiver")
        self.buffer = buffer
        self.port = port
        self.baudrate = baudrate
        self._stop_evt = stop_event
        self.rawlog_path = rawlog_path
        self.parser = MessageParser(byte_order)
        self.decoder = FrameDecoder()
        self.agg = RowAggregator(row_interval_s)

        self.connected = False
        self.error_msg = ""
        self.packets_received = 0          # rows pushed (same name as TCPReceiver)
        self.bytes_rx = 0
        self.last_rx_time: Optional[float] = None
        self.last_frame_time: Optional[float] = None
        self.started_at = time.time()
        self.case_id = "LIVE"
        self.alarm_texts: Counter = Counter()
        self.clock_offset_s: Optional[float] = None
        self.meta: dict[str, dict] = {}
        self.events: deque = deque(maxlen=200)
        self._lock = threading.Lock()
        self._prev_flags: dict = {}
        self._rawlog_bytes = 0
        self._last_ts: Optional[datetime] = None
        self.ts_fallbacks = 0

    # ── thread body ──────────────────────────────────────────────────────────
    def run(self) -> None:
        try:
            import serial
        except ImportError:
            self.error_msg = "pyserial is not installed (pip install pyserial)"
            return

        delay = self.RECONNECT_DELAY_SEC
        raw = None
        if self.rawlog_path:
            try:
                Path(self.rawlog_path).parent.mkdir(parents=True, exist_ok=True)
                raw = open(self.rawlog_path, "ab")
            except OSError as exc:
                logger.warning("Raw log disabled: %s", exc)

        while not self._stop_evt.is_set():
            try:
                with serial.Serial(
                    self.port, baudrate=self.baudrate, bytesize=serial.EIGHTBITS,
                    parity=serial.PARITY_NONE, stopbits=serial.STOPBITS_ONE,
                    timeout=self.READ_TIMEOUT_SEC, xonxoff=False, rtscts=False,
                    dsrdtr=False, write_timeout=0,
                ) as ser:
                    self.connected = True
                    self.error_msg = ""
                    delay = self.RECONNECT_DELAY_SEC
                    logger.info("Serial port %s open at %d baud (read-only use)",
                                self.port, self.baudrate)
                    while not self._stop_evt.is_set():
                        chunk = ser.read(max(1, ser.in_waiting))
                        now_m = time.monotonic()
                        if chunk:
                            self.bytes_rx += len(chunk)
                            self.last_rx_time = time.time()
                            if raw and self._rawlog_bytes < self.RAWLOG_MAX_BYTES:
                                raw.write(chunk)
                                raw.flush()
                                self._rawlog_bytes += len(chunk)
                            self._process(chunk, now_m)
                        self._emit(self.agg.flush_if_due(now_m))
            except (OSError, serial.SerialException) as exc:
                self.connected = False
                self.error_msg = str(exc)
                logger.warning("Serial error: %s — retry in %ds", exc, delay)
                self._stop_evt.wait(delay)
                delay = min(delay * 2, self.MAX_RECONNECT_DELAY)

        self.connected = False
        self._emit(self.agg._take())
        self.buffer.flush_to_db()
        if raw:
            raw.close()
        logger.info("SerialReceiver stopped")

    # ── decoding ─────────────────────────────────────────────────────────────
    def _process(self, chunk: bytes, mono: float) -> None:
        for body in self.decoder.feed(chunk):
            msg = self.parser.parse(body, time.time())
            if msg is None:
                continue
            self.last_frame_time = time.time()
            if msg.msg == "A":
                self._on_message_a(msg, mono)
            else:
                self._on_meta(msg)

    def _on_message_a(self, msg: ParsedMessage, mono: float) -> None:
        f = msg.fields
        rx_dt = datetime.fromtimestamp(msg.rx_time)
        # Console clock is preferred; if it is missing, unparsable or not increasing
        # the receiver clock is used so the time axis is always strictly increasing.
        ct = parse_console_time(f["dateTime"])
        if ct is not None and (self._last_ts is None or ct > self._last_ts):
            ts = ct
        else:
            self.ts_fallbacks += 1
            ts = rx_dt if (self._last_ts is None or rx_dt > self._last_ts) \
                else self._last_ts + timedelta(milliseconds=1)
        self._last_ts = ts
        row = message_a_to_row(f, rx_dt, self.case_id, ts=ts)
        with self._lock:
            self.alarm_texts[f["overallAlarmState"]] += 1
            ct = parse_console_time(f["dateTime"])
            if ct is not None:
                self.clock_offset_s = (ct - rx_dt).total_seconds()
            self.meta["A"] = dict(f, rx_time=msg.rx_time)
            self._track_changes(f, msg.rx_time,
                                ("overallAlarmState", "muteActive", "overrideActive",
                                 "powerAttached"))
        self._emit(self.agg.add(row, mono))

    def _on_meta(self, msg: ParsedMessage) -> None:
        with self._lock:
            self.meta[msg.msg] = dict(msg.fields, rx_time=msg.rx_time)
            if msg.msg == "E" and msg.fields.get("caseNumber") is not None:
                self.case_id = str(msg.fields["caseNumber"])
            self._track_changes(msg.fields, msg.rx_time,
                                ("bubbleAlarmActive", "technicalFault", "systemIssue",
                                 "oxyConnected"))

    def _track_changes(self, fields: dict, t: float, names: tuple) -> None:
        for n in names:
            if n in fields:
                new = fields[n]
                old = self._prev_flags.get(n, None)
                if n in self._prev_flags and new != old:
                    self.events.append((t, n, old, new))
                self._prev_flags[n] = new

    def _emit(self, row: Optional[dict]) -> None:
        if row:
            self.buffer.push(row)
            self.packets_received += 1

    # ── status for the dashboard ─────────────────────────────────────────────
    def status(self) -> dict:
        p, now = self.parser, time.time()
        with self._lock:
            meta = {k: dict(v) for k, v in self.meta.items()}
            events = list(self.events)
            alarms = dict(self.alarm_texts)
            offset = self.clock_offset_s
        return {
            "port": self.port, "baudrate": self.baudrate,
            "connected": self.connected, "error": self.error_msg,
            "bytes_rx": self.bytes_rx,
            "seconds_since_bytes": None if self.last_rx_time is None else now - self.last_rx_time,
            "seconds_since_frame": None if self.last_frame_time is None else now - self.last_frame_time,
            "frames_framed": self.decoder.frames,
            "frames_ok": p.stats["ok"],
            "rejected": {k: v for k, v in p.stats.items() if k.startswith("reject")},
            "resyncs": self.decoder.resyncs,
            "garbage_bytes": self.decoder.garbage_bytes,
            "msg_counts": dict(p.msg_counts),
            "crc_mode": p.crc.mode, "crc_variant": p.crc.locked,
            "byte_order": {"<": "little-endian", ">": "big-endian", None: "detecting…"}[p.endian],
            "alarm_texts": alarms, "clock_offset_s": offset,
            "rows_pushed": self.packets_received, "ts_fallbacks": self.ts_fallbacks,
            "rawlog": self.rawlog_path, "meta": meta, "events": events,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Offline analysis of a raw capture (used by serial_capture.py)
# ─────────────────────────────────────────────────────────────────────────────

def analyze_capture(data: bytes, byte_order: Optional[str] = None) -> dict:
    """Decode a raw byte capture and report what the stream looks like."""
    dec, par = FrameDecoder(), MessageParser(byte_order)
    first: dict[str, dict] = {}
    alarm_texts: Counter = Counter()
    rows = 0
    for body in dec.feed(data):
        m = par.parse(body, time.time())
        if m is None:
            continue
        first.setdefault(m.msg, m.fields)
        if m.msg == "A":
            rows += 1
            alarm_texts[m.fields["overallAlarmState"]] += 1
    # which CRC variants match overall (re-scan, independent of locking)
    votes: Counter = Counter()
    n_struct = 0
    d2 = FrameDecoder()
    for body in d2.feed(data):
        if len(body) < HEADER_LEN + 4:
            continue
        d, c = body[:-4], body[-4:]
        p = int.from_bytes(d[8:10], "little")
        if HEADER_LEN + p + (-p % 4) != len(d):
            p = int.from_bytes(d[8:10], "big")
            if HEADER_LEN + p + (-p % 4) != len(d):
                continue
        n_struct += 1
        for k, v in crc_variants(d, HEADER_LEN + p).items():
            if v == c:
                votes[k] += 1
    return {
        "bytes": len(data), "frames_framed": dec.frames, "resyncs": dec.resyncs,
        "garbage_bytes": dec.garbage_bytes, "frames_ok": par.stats["ok"],
        "rejected": {k: v for k, v in par.stats.items() if k.startswith("reject")},
        "msg_counts": dict(par.msg_counts), "message_a_rows": rows,
        "byte_order": par.endian, "crc_mode": par.crc.mode, "crc_variant": par.crc.locked,
        "structurally_valid_frames": n_struct, "crc_votes": dict(votes),
        "alarm_texts": dict(alarm_texts), "first_messages": first,
    }
