# AGENTS.md

This file provides guidance to coding agents (Claude Code, Codex, Gemini CLI) when working with code in this repository. It is the canonical source: `AGENTS.md`, `CLAUDE.md`, `.codex/AGENTS.md`, and `.gemini/GEMINI.md` are symlinks to it, so edit only `.agents/AGENTS.md`.

## Commands

All workflows go through `just` (run `just` to list them).

```sh
just run [nedo|xpbd]                       # launch the windowed app (default: $TORNEDO_BACKEND or nedo)
just record BACKEND OUT.mp4 [SECS] [WIND_OFF_AT]   # headless 960x540 H.264 render via FFmpeg
just check                                 # cargo fmt --check + clippy --release --locked -D warnings
just test [nedo|xpbd|switch]               # Python smoke test (sim/smoke_test.py) for one solver, or live handoff
cargo test --release --locked <name>       # Rust unit tests (only a few, e.g. in src/main.rs)
```

The Python side runs in the **`nedo-physics` virtualenv**, not a project-local one. Resolution order (shared by `src/link.rs::launch` and the `test` recipe): `$NEDO_ROOT`, else `./nedo`, else `../nedo-physics/nedo`; interpreter is `$NEDO_PYTHON` or `$NEDO_ROOT/.venv/bin/python`. NeDO needs CUDA and the `2026-12-05.pt` checkpoint; XPBD runs on CUDA or CPU (needs NumPy, SciPy, PyTorch, trimesh, Warp).

## Architecture

Two processes: a **Bevy 0.20 / bevy_egui** renderer in Rust (`src/`) and a **Python physics server** (`sim/`) that owns all simulation state. Rust never simulates cloth; it only renders frames it receives.

### Rust ↔ Python link
- `src/link.rs` spawns `sim/server.py --socket /tmp/tornedo-<pid>.sock` and connects on a background thread (90 s connect timeout). Only complete frames are handed to Bevy through `Link(Arc<Mutex<Shared>>)`; `Server`'s `Drop` kills the child and removes the socket.
- Wire protocol is documented in the `sim/server.py` docstring and must be kept in sync by hand on both sides (`REQUEST = "<9B"`, `FRAME = "<5fBBH"` in Python; `HEADER` and the `Backend::code` values in `link.rs`):
  - Handshake: `u32` length + JSON topology (all debris meshes, colors, wind sample points).
  - Each request: enabled, reset, backend selector (0 = keep, else 1-based index into `physics.BACKENDS`), show-wind flag, then five wind percentages (0–150).
  - Each reply: time, storm center x/z, strength, sim ms, backend, CUDA flag, error length, packed f32 positions, optional wind-sample velocities, then error text.
- One request produces exactly one 60 Hz simulation tick (`SIM_HZ` / `FRAME_DT`). A backend switch reply returns the handoff pose without stepping.

### Python simulation (`sim/`)
- `tornado.py` (`Tornado`): the scene. Builds debris from `debris.py`, computes the wind field (`air_velocity`, `WindSettings`, a 2 s smoothstep ramp in `storm_at`), turns it into per-vertex acceleration, and drives the active backend. It also handles reset and `switch_backend`, which carries positions, velocities, and storm clock across solvers.
- `physics.py`: the `ClothBackend` protocol (`positions`, `velocity`, `mass`, `step(accel)`, `restore_motion`, `reset`), `BACKENDS = ("nedo", "xpbd")`, the `ARENA` (14×14 m, ceiling 7.7 m), and `create_backend`. Adapters are `nedo_backend.py` (learned NeDO solver imported from the reference checkout) and `xpbd_backend.py` (Warp-based XPBD). Both must handle ground, wall, ceiling, and tree contact.
- `debris.py`: `CLOTH_TYPES` (name → loader returning vertices/faces/colors), `FABRICS` (name → `Fabric`: areal density kg/m², bending rigidity N·m, relative stretch, wind coupling, stuffing firmness for closed shells), and `PLACEMENTS`. A loader may set `Cloth.rigid`, a per-vertex mask of a part that must not bend (the umbrella shaft); `Tornado._make_rigid` snaps it to a momentum-preserving shape-matched rigid motion after every frame, for both solvers. To add debris, add a loader, a fabric, and placements here. `tornado.py` expands fabrics into per-vertex `physics.Materials` for both solvers; NeDO clamps hinge weights at `NEDO_MAX_HINGE` (stiffer hinges diverge) and has only a global stretch stiffness. The topology flows through the protocol automatically, so no Rust changes are needed.
- `tree.py`: collision mesh derived from `assets/models/dead_tree.glb`, the same GLB that Bevy renders.

### Rust app (`src/`)
- `main.rs`: with no CLI args it runs the windowed app (systems chained: `watch_server → load_topology → ui::input → apply_frame → camera → storm::animate → ui::refresh → debug layers`). Any args dispatch to `recording::run` (`--record OUT SECS [--wind-off-at N]`), which renders offscreen and pipes frames to FFmpeg, advancing two sim ticks per 30 fps video frame.
- `SceneState` is the central resource (running/reset/wind/backend/switching). `ui.rs` holds the HUD and keybindings, `debug_panel.rs` the F1 egui tuning panel and gizmo layers, `perf_panel.rs` the F2 performance panel (frame time, solver step, server tick rate, socket round trip, process CPU/memory), `storm.rs` the spiraling wind-curve visual (driven by server time and center), and `environment.rs` the terrain and sky.
- Bevy asset root is `assets/` via `CARGO_MANIFEST_DIR`.

### Assets
- Debris meshes are authored as `sim/assets/*.forma`, then baked to `*.npz` (vertices, faces, vertex colors) by `sim/assets/bake_*.py`, which shell out to `forma eval`. The runtime loads only the `.npz` files, so re-run the relevant bake script after editing a `.forma` file.
- The dead tree: `forma eval sim/assets/dead_tree.forma --out assets/models/dead_tree.glb`. It feeds both rendering and physics collision.

## Verification expectations
After changing physics or the protocol, run `just check` and `just test` for each affected backend (`switch` too if handoff or state transfer changed). The smoke test checks ground placement, wind controls including zero wind, lift, calm-air motion, pause, reset replay, and wall/ceiling containment.
