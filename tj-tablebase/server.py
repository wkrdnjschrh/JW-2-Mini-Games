#!/usr/bin/env python3
"""
Zero-dependency HTTP API server for the Twelve Janggi & Dobutsu Shogi Exact Tablebases.
Loads libtj_tb.so + mmap'd tj_tb.bin (~487 MB) for Twelve Janggi (mode=tj, default)
and optionally libdobutsu_tb.so + mmap'd dobutsu_tb.bin (~487 MB) for original
Dobutsu Shogi (mode=dobutsu, back-row drops allowed).

    GET /tj-tb?pos=<tjPosKey>[&mode=tj|dobutsu]
    GET /health

Usage:
    python3 server.py --tb ./tj_tb.bin --lib ./libtj_tb.so --host 127.0.0.1 --port 8787
"""

import argparse
import ctypes
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse


class TablebaseLib:
    def __init__(self, lib_path: str, tb_path: str):
        if not os.path.exists(lib_path):
            raise FileNotFoundError(f"Shared library not found: {lib_path}")
        if not os.path.exists(tb_path):
            raise FileNotFoundError(f"Tablebase binary not found: {tb_path}")

        self.lib = ctypes.CDLL(os.path.abspath(lib_path))
        self.lib.tj_tb_init.argtypes = [ctypes.c_char_p]
        self.lib.tj_tb_init.restype = ctypes.c_int
        self.lib.tj_tb_query.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
        self.lib.tj_tb_query.restype = ctypes.c_int

        ok = self.lib.tj_tb_init(os.path.abspath(tb_path).encode("utf-8"))
        if ok != 1:
            raise RuntimeError(f"Failed to mmap/validate tablebase file: {tb_path}")

    def query(self, pos_key: str) -> bytes:
        buf = ctypes.create_string_buffer(16384)
        n = self.lib.tj_tb_query(pos_key.encode("utf-8"), buf, len(buf))
        if n < 0:
            needed = -n + 64
            buf = ctypes.create_string_buffer(needed)
            n = self.lib.tj_tb_query(pos_key.encode("utf-8"), buf, len(buf))
        return buf.raw[: max(0, n)]


def make_handler(tbs: dict):
    health_payload = json.dumps({
        "ok": True,
        "engine": "twelve-janggi-exact-tb",
        "modes": sorted(tbs.keys()),
    }).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, body: bytes):
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Cache-Control", "public, max-age=86400")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self):
            self._send_json(204, b"")

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path == "/health":
                self._send_json(200, health_payload)
                return
            if parsed.path in ("/tj-tb", "/"):
                qs = parse_qs(parsed.query)
                pos = (qs.get("pos") or [""])[0].strip()
                if not pos:
                    self._send_json(400, b'{"error":"missing pos parameter"}')
                    return
                mode = (qs.get("mode") or ["tj"])[0].strip().lower()
                if mode not in tbs:
                    self._send_json(400, f'{{"error":"unsupported mode: {mode}"}}'.encode("utf-8"))
                    return
                raw = tbs[mode].query(pos)
                status = 400 if raw.startswith(b'{"error"') else 200
                self._send_json(status, raw)
                return
            self._send_json(404, b'{"error":"not found"}')

        def log_message(self, fmt, *args):
            pass  # quiet under normal operation

    return Handler


def main():
    p = argparse.ArgumentParser(description="Twelve Janggi & Dobutsu Shogi Exact Tablebase HTTP Server")
    p.add_argument("--tb", default="./tj_tb.bin", help="Path to Twelve Janggi tj_tb.bin")
    p.add_argument("--lib", default="./libtj_tb.so", help="Path to Twelve Janggi libtj_tb.so")
    p.add_argument("--dobutsu-tb", default="./dobutsu_tb.bin", help="Path to Dobutsu Shogi dobutsu_tb.bin (optional)")
    p.add_argument("--dobutsu-lib", default="./libdobutsu_tb.so", help="Path to Dobutsu Shogi libdobutsu_tb.so (optional)")
    p.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=8787, help="Bind port (default: 8787)")
    args = p.parse_args()

    tbs = {"tj": TablebaseLib(args.lib, args.tb)}
    if os.path.exists(args.dobutsu_lib) and os.path.exists(args.dobutsu_tb):
        tbs["dobutsu"] = TablebaseLib(args.dobutsu_lib, args.dobutsu_tb)
        print(f"Loaded Dobutsu Shogi tablebase: {args.dobutsu_tb}", flush=True)
    else:
        print("Dobutsu Shogi tablebase not found; serving Twelve Janggi (mode=tj) only.", flush=True)

    srv = ThreadingHTTPServer((args.host, args.port), make_handler(tbs))
    print(f"Exact Tablebase API listening on {args.host}:{args.port}/tj-tb (modes={sorted(tbs.keys())})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
