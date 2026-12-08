# torNeDO

A tornado simulator built with Bevy 0.20.1 and selectable NeDO and XPBD cloth solvers. A stationary vortex forms at the center of a dead tree and lifts three red-and-white plastic bags, a yellow raincoat, blue pants, a white tank top, heart-print underwear, two striped socks, a towel, a leather belt, a necktie, a hat, a scarf, a skirt, an umbrella, a bedsheet, and a teddy bear from the ground. Debris deforms and moves freely as it collides with the tree.

## Run

On Linux, use the Python environment from the existing `nedo-physics` project. The included scene assets load locally.

From the project root, run `just` to list available commands.

```sh
just run       # NeDO
just run xpbd  # XPBD
```

The lower-right readout displays the active solver. Press `B` or click **Use XPBD** / **Use NeDO** to switch in the window. The simulation holds its current frame while the replacement solver loads, then continues with the same cloth positions, velocities, and storm clock. With Cargo, set `TORNEDO_BACKEND=xpbd` before `cargo run --release --locked` to start with XPBD.

By default the app looks for NeDO at `torNeDO/nedo` first, then at the sibling `nedo-physics/nedo`. Set `NEDO_ROOT` to the absolute path of another compatible checkout. Set `NEDO_PYTHON` to override the default interpreter at `$NEDO_ROOT/.venv/bin/python`. NeDO requires CUDA and its `2026-12-05.pt` checkpoint. XPBD uses CUDA when available and can also run on the CPU. An independent XPBD Python environment needs NumPy, SciPy, PyTorch, trimesh, and Warp.

| Control | Action |
| --- | --- |
| Space or Pause / Resume simulation | Pause or resume the storm and cloth together |
| Q / E or - / + | Adjust wind strength from 0% to 150% in ten-point steps |
| F1 or Tuning | Open the storm tuning and debug panel |
| B or Use XPBD / Use NeDO | Switch cloth solvers while the scene is running or paused |
| C or Switch view | Switch between the wide view and a close view of the branches |
| Right drag | Look around from the current camera position |
| Scroll | Zoom along the current view direction |
| R or Reset | Return the debris to the ground and restart the storm |

The debris is already on the ground when the scene loads. The tornado starts automatically and reaches the selected wind strength after two simulated seconds. The vortex stays centered on the trunk throughout the simulation.

## Offline recording

Use `just record BACKEND OUTPUT.mp4 [SECONDS] [WIND_OFF_AT]` with FFmpeg installed. The recorder runs without a window and produces a 960 × 540 H.264 video at 30 fps. It starts with the cloth on the ground and advances the 60 Hz simulation by two ticks per video frame. The default duration is 12 seconds. Pass `WIND_OFF_AT` as a whole number of simulated seconds to cut the wind to 0% while the solver keeps running.

```sh
just record xpbd xpbd.mp4 12 4
just record nedo nedo.mp4 12 4
```

The comparison shows XPBD on the left and NeDO on the right. Both runs use the same camera and switch off the wind at 4 seconds, then show 8 seconds of cloth falling and settling under gravity and contact.

https://github.com/user-attachments/assets/8fa86c97-923e-46c1-9cc5-c396e48f0859

[Open the comparison video (MP4)](assets/media/xpbd-vs-nedo.mp4)

## Storm tuning

Press **F1** to open the tuning panel. Wind strength scales the whole field. **Circulation** controls flow around the trunk, **Inflow** controls flow toward it, **Updraft** controls vertical air speed, and **Gusts** controls variation in the updraft. Each slider ranges from 0% to 150%. **Restore defaults** sets all five to 100%.

**No wind** sets wind strength to exactly 0% and hides the dust funnel. Cloth continues moving under gravity, still-air drag, and contact. Use **Reset** with wind set to 0% to start with the debris on the ground in calm air. Tuning applies while running or paused and carries across resets and solver switches.

Each debug layer can be toggled independently and stays visible when the panel is closed.

| Layer | Shows |
| --- | --- |
| Wind vectors | Airflow direction and speed sampled by physics at three heights. Arrow length represents speed. |
| Arena bounds | The floor, four invisible side walls, and ceiling. |
| Tree collider | The collision mesh used by NeDO and XPBD. |

## Simulation

- `sim/tornado.py` converts tangential circulation, inward flow, updraft, and gusts into per-vertex acceleration. The solver interface in `sim/physics.py` exposes positions, velocities, masses, stepping, reset, and motion restoration. The scene and socket protocol are shared by both solver adapters.
- NeDO uses the learned solver from the reference project. XPBD uses compliant stretch and bend constraints, ground and tree contact, and approximate particle contact between separate cloth meshes.
- The invisible arena spans 14 × 14 m with a ceiling at 7.7 m. Both solvers apply ground, side-wall, and ceiling contact. Gentle slopes and a shallow swale surround the level physics arena.
- `sim/tree.py` derives collision geometry from the same GLB that Bevy displays. It welds the vertices of the closed tree mesh for collision queries. Tree contact and friction let the cloth slide over or fall away from a branch as it moves.
- The Python server sends one set of positions per simulation tick through a Unix socket. Bevy updates the cloth meshes and visualizes the vortex with dust particles driven by the server's storm position and elapsed time.

To add a debris type, register a loader in `sim/debris.py` that returns triangle mesh vertices, faces, per-vertex colors, and a wind coupling factor. Add entries in `PLACEMENTS` with ground-plane coordinates and an orientation. The placement code aligns each mesh's lowest vertex with the ground contact margin. The socket protocol and renderer consume the resulting topology without requiring Rust mesh code for each debris type.

## Verification

Run `just check` for Rust formatting and linting. Run `just test nedo` or `just test xpbd` for the selected solver. Run `just test switch` to verify a two-way live handoff. The smoke tests use the same Python environment as the app.

The test verifies initial ground placement, the wind controls and zero airflow, debris lift, free motion in calm air, pause, replay after reset, and containment under a sustained gust.

## Asset credits

- **Fouriesburg Mountain Cloudy** by Dimitrios Savva and Jarod Guest. It was converted to a floating-point cubemap for the background and environment lighting. [Poly Haven asset](https://polyhaven.com/a/fouriesburg_mountain_cloudy) · [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)
- **Forest Ground 01** and **Tree Bark 03** by Rob Tuytel. Their color, normal, and packed surface maps were converted to mipmapped KTX2 textures. [Forest Ground 01](https://polyhaven.com/a/forrest_ground_01) · [Tree Bark 03](https://polyhaven.com/a/tree_bark_03) · [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)
- **Dead tree** is an original Forma model with exposed roots, crooked forks, and a split leader. Rebuild it with `forma eval sim/assets/dead_tree.forma --out assets/models/dead_tree.glb`.
- **T-shirt plastic bag** and **hooded raincoat** from the local `nedo-physics` reference project. This project reuses its procedural bag geometry and baked raincoat mesh, with per-vertex colors for this scene.
- **Heart-print underwear** is a Forma briefs model with an open waist, two leg openings, and a repeating red heart print baked into the fabric’s vertex colors.
- **Teddy bear** is a closed Forma plush shell with rounded ears, a pale muzzle, and contrasting paw pads.
- **Towel, leather belt, necktie, bucket hat, scarf, skirt, umbrella, and bedsheet** are Forma models with baked vertex colors.
- **White tank top** is a Forma model baked with an open hem, scoop neckline, and two armholes.
- **Pants and socks** are original Forma models. Their baked cloth meshes have open cuffs and an open waistband on the pants. Each sock moves independently.
- **NeDO** by its upstream authors, [project repository](https://github.com/zhojyu/nedo). The reference checkout used for verification is `df8f8945dabcc45cb35e5b664cddb71f00b40c61`.
- **Noto Sans** by Google, [SIL Open Font License 1.1](assets/fonts/OFL.txt).
