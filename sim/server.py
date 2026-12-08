"""Run a single Bevy session over a local Unix socket.

Handshake: little-endian uint32 JSON length, then UTF-8 mesh topology.
Request: enabled byte, reset byte, float32 intensity.
Frame: t, center x/z, strength and sim milliseconds as five float32 values,
followed by one status byte per object and packed float32 xyz positions.
"""
import argparse
import json
import math
import os
import socket
import struct
import time
from pathlib import Path

from physics import BACKENDS
from tornado import Tornado

REQUEST = struct.Struct("<BBf")
FRAME = struct.Struct("<5f")


def serve(sock_path, backend):
    sim = Tornado(backend)
    sim.warm_up()
    topology = json.dumps(sim.topology(), separators=(",", ":")).encode()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
        server.bind(str(sock_path))
        try:
            server.listen(1)
            conn, _ = server.accept()
            with conn, conn.makefile("rb") as incoming:
                conn.sendall(struct.pack("<I", len(topology)) + topology)
                while len(request := incoming.read(REQUEST.size)) == REQUEST.size:
                    enabled, reset, intensity = REQUEST.unpack(request)
                    if reset:
                        sim.reset()
                    if not math.isfinite(intensity):
                        intensity = 1.0
                    start = time.perf_counter()
                    t, center, strength = sim.step(bool(enabled), min(1.5, max(0.5, intensity)))
                    cloth = sim.positions().astype("<f4", copy=False).tobytes()
                    ms = (time.perf_counter() - start) * 1000
                    conn.sendall(FRAME.pack(t, center[0], center[2], strength, ms)
                                 + sim.status.tobytes() + cloth)
        except (BrokenPipeError, ConnectionResetError):
            # The window can close while a frame is being sent.
            pass
        finally:
            sock_path.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", required=True, type=Path)
    parser.add_argument("--backend", choices=BACKENDS, default=os.environ.get("TORNEDO_BACKEND", "nedo"))
    args = parser.parse_args()
    serve(args.socket, args.backend)
