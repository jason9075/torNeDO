"""Bake the Forma torso into a single fabric surface with four openings."""
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import trimesh

source = Path(__file__).with_name("tank_top.forma")
with tempfile.TemporaryDirectory() as directory:
    export = Path(directory) / "torso.glb"
    subprocess.run(["forma", "eval", "--out", export, source], check=True)
    mesh = trimesh.load(export, force="mesh")

mesh.merge_vertices(merge_norm=True, merge_tex=True)
x, height, z = mesh.triangles_center.T
neck_depth = np.where(z > 0, 0.173, 0.096)
neck = (x / 0.114)**2 + ((height - 0.65) / neck_depth)**2 < 1
armholes = ((abs(x) - 0.225) / 0.085)**2 + ((height - 0.65) / 0.23)**2 < 1
mesh.update_faces((height > 0.009) & ~neck & ~armholes)
mesh.remove_unreferenced_vertices()
assert mesh.body_count == 1 and mesh.euler_number == -2
np.savez_compressed(source.with_suffix(".npz"), vertices=mesh.vertices.astype(np.float32),
                    faces=mesh.faces.astype(np.int32))
