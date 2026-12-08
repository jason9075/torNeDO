"""Run a single Bevy session over a local Unix socket.

Handshake: little-endian uint32 JSON length, then UTF-8 mesh topology.
Request: enabled, reset, backend selector, and wind debug flags as bytes,
followed by five byte percentages for strength, circulation, inflow, updraft, and gusts.
A zero selector keeps the current backend. Other values index BACKENDS from one.
Frame: t, center x/z, strength and sim milliseconds as five float32 values,
backend selector, CUDA flag, uint16 switch error length, packed float32 cloth
xyz positions, and optional packed float32 xyz velocities
at the topology's wind sample points. UTF-8 switch error text follows the frame.
"""
import argparse
import json
import os
import socket
import struct
import time
from pathlib import Path

from physics import BACKENDS
from tornado import WIND_SAMPLES, Tornado, WindSettings, air_velocity

REQUEST = struct.Struct("<9B")
FRAME = struct.Struct("<5fBBH")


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
                    enabled, reset, switch, show_wind, *percentages = REQUEST.unpack(request)
                    wind = WindSettings(*(min(value, 150) / 100 for value in percentages))
                    if reset:
                        sim.reset()
                    start = time.perf_counter()
                    error = b""
                    if switch:
                        if switch > len(BACKENDS):
                            error = b"Unknown cloth backend."
                        else:
                            try:
                                sim.switch_backend(BACKENDS[switch - 1], wind)
                            except (ImportError, OSError, RuntimeError, ValueError, FloatingPointError) as exc:
                                message = str(exc).partition("\n")[0]
                                error = (message or type(exc).__name__).encode()[:512]
                    # The reply to a switch shows the exact pose at the handoff.
                    t, center, strength = sim.step(bool(enabled and not switch), wind)
                    cloth = sim.positions().astype("<f4", copy=False).tobytes()
                    ms = (time.perf_counter() - start) * 1000 if enabled and not switch else 0.0
                    selected = BACKENDS.index(sim.backend_name) + 1
                    samples = b""
                    if show_wind:
                        samples = air_velocity(WIND_SAMPLES, t, center, strength, wind)
                        samples = samples.numpy().astype("<f4", copy=False).tobytes()
                    conn.sendall(FRAME.pack(t, center[0], center[2], strength, ms,
                                             selected, sim.device.type == "cuda", len(error))
                                 + cloth + samples + error)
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
