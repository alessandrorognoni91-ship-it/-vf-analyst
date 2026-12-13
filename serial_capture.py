#!/usr/bin/env python3
"""
serial_capture.py — diagnostic tool for the VitalFlow console serial stream.

Use it BEFORE the dashboard, the first time the console is connected, to check
that the cable/adapter/settings work and to save a raw recording that can be
analysed later (or sent to the developer if something does not decode).

  python serial_capture.py --list                      list serial ports
  python serial_capture.py --port /dev/ttyUSB0         capture 120 s and report
  python serial_capture.py --port /dev/ttyUSB0 --seconds 600 --out prova.bin
  python serial_capture.py --decode prova.bin          analyse a saved capture

The tool is read-only: it never writes to the port.
Console side: Menu -> Advanced settings (service passcode) -> Data Export -> "Data streaming" ON.
Serial settings (fixed by the console): 115200 baud, 8 data bits, no parity, 1 stop bit.
"""
import argparse
import json
import sys
import time
from datetime import datetime

import vf_serial as vs


def _print_report(rep: dict) -> None:
    print("\n=== REPORT ===")
    print(f"bytes received        : {rep['bytes']}")
    print(f"frames (STX..ETX)     : {rep['frames_framed']}   resyncs: {rep['resyncs']}   "
          f"bytes outside frames: {rep['garbage_bytes']}")
    print(f"frames accepted       : {rep['frames_ok']}   rejected: {rep['rejected'] or 'none'}")
    print(f"messages              : {rep['msg_counts'] or 'none'}")
    print(f"byte order of numbers : {({'<': 'little-endian', '>': 'big-endian'}).get(rep['byte_order'], 'not decided')}")
    print(f"CRC mode              : {rep['crc_mode']}  variant: {rep['crc_variant']}")
    if rep["crc_votes"]:
        top = sorted(rep["crc_votes"].items(), key=lambda kv: -kv[1])[:4]
        print(f"CRC variants matching : {top}  (of {rep['structurally_valid_frames']} frames)")
    elif rep["structurally_valid_frames"]:
        print("CRC variants matching : NONE — CRC algorithm is not one of the candidates")
    print(f"'Overall alarm' texts : {rep['alarm_texts'] or 'n/a'}")
    for name, fields in rep["first_messages"].items():
        print(f"\n-- first Message {name} --")
        for k, v in fields.items():
            print(f"   {k:24s} {v!r}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="list serial ports and exit")
    ap.add_argument("--port", help="serial device, e.g. /dev/ttyUSB0 or COM3")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--seconds", type=int, default=120, help="capture length (default 120)")
    ap.add_argument("--out", help="raw capture file (default capture_<time>.bin)")
    ap.add_argument("--decode", help="analyse a saved raw capture instead of reading a port")
    ap.add_argument("--json", action="store_true", help="print the report as JSON")
    a = ap.parse_args()

    if a.list:
        ports = vs.list_serial_ports()
        if not ports:
            print("No serial ports found (adapter not plugged in, or pyserial missing).")
        for dev, desc in ports:
            print(f"{dev:20s} {desc}")
        return 0

    if a.decode:
        data = open(a.decode, "rb").read()
    else:
        if not a.port:
            ap.error("--port is required (use --list to see the ports)")
        try:
            import serial
        except ImportError:
            print("pyserial is missing: pip install pyserial")
            return 2
        out = a.out or f"capture_{datetime.now():%Y%m%d_%H%M%S}.bin"
        dec, par = vs.FrameDecoder(), vs.MessageParser()
        buf = bytearray()
        t0 = time.time()
        last = 0
        print(f"Reading {a.port} at {a.baud} baud for {a.seconds}s (read-only). Ctrl+C to stop early.")
        try:
            with serial.Serial(a.port, baudrate=a.baud, bytesize=8, parity="N", stopbits=1,
                               timeout=0.5, xonxoff=False, rtscts=False, dsrdtr=False) as ser, \
                 open(out, "wb") as fh:
                while time.time() - t0 < a.seconds:
                    chunk = ser.read(max(1, ser.in_waiting))
                    if chunk:
                        buf += chunk
                        fh.write(chunk)
                        fh.flush()
                        for body in dec.feed(chunk):
                            par.parse(body, time.time())
                    if time.time() - last >= 5:
                        last = time.time()
                        print(f"  {int(last - t0):4d}s  bytes={len(buf):7d}  frames={dec.frames:5d}  "
                              f"ok={par.stats['ok']:5d}  crc={par.crc.mode}")
        except KeyboardInterrupt:
            pass
        except (OSError, serial.SerialException) as exc:
            print(f"Cannot read {a.port}: {exc}")
            return 1
        data = bytes(buf)
        print(f"Raw capture saved to {out}")
        if not data:
            print("\nNO BYTES RECEIVED. Check: Data streaming ON (Menu > Advanced settings > Data Export); "
                  "RJ45-to-RS232 cable in the console RJ45 socket; null-modem adapter in the chain; "
                  "correct port; adapter driver.")
            return 1

    rep = vs.analyze_capture(data)
    if a.json:
        print(json.dumps(rep, indent=2, default=str))
    else:
        _print_report(rep)
    return 0


if __name__ == "__main__":
    sys.exit(main())
