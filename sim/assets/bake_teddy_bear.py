"""Bake the closed Forma plush shell with a face and contrasting paw pads."""
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import trimesh

source = Path(__file__).with_name("teddy_bear.forma")
with tempfile.TemporaryDirectory() as directory:
    export = Path(directory) / "bear.glb"
    subprocess.run(["forma", "eval", "--out", export, source], check=True)
    mesh = trimesh.load(export, force="mesh")

mesh.merge_vertices(merge_norm=True, merge_tex=True)
assert mesh.body_count == 1 and mesh.is_watertight and mesh.euler_number == 2
x, height, front = mesh.vertices.T
colors = np.tile([0.60, 0.34, 0.17], (len(x), 1))
muzzle = (front > 0.075) & ((x / 0.069)**2 + ((height - 0.345) / 0.045)**2 < 1)
pads = (height < 0.095) & (front > 0.106)
inner_ears = (front > 0.014) & (((abs(x) - 0.102) / 0.032)**2 + ((height - 0.454) / 0.033)**2 < 1)
colors[muzzle | pads | inner_ears] = [0.90, 0.68, 0.46]
eyes = (front > 0.060) & ((abs(x) - 0.046)**2 + (height - 0.392)**2 < 0.016**2)
nose = (front > 0.108) & ((x / 0.025)**2 + ((height - 0.355) / 0.018)**2 < 1)
assert np.any(eyes & (x < 0)) and np.any(eyes & (x > 0)) and np.any(nose)
colors[eyes | nose] = [0.12, 0.075, 0.055]
np.savez_compressed(source.with_suffix(".npz"), vertices=mesh.vertices.astype(np.float32),
                    faces=mesh.faces.astype(np.int32), colors=colors.astype(np.float32))
