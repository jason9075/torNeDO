"""Open the waist and leg holes and bake the print onto the Forma briefs."""
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import trimesh

source = Path(__file__).with_name("underwear.forma")
with tempfile.TemporaryDirectory() as directory:
    export = Path(directory) / "briefs.glb"
    subprocess.run(["forma", "eval", "--out", export, source], check=True)
    mesh = trimesh.load(export, force="mesh")

mesh.merge_vertices(merge_norm=True, merge_tex=True)
x, height, z = mesh.triangles_center.T
# Inclined cuts leave a narrow crotch joining the front and back panels.
mesh.update_faces((height < 0.259) & (abs(x) < 0.032 + height * 0.98))
mesh.remove_unreferenced_vertices()
assert mesh.body_count == 1 and mesh.euler_number == -1

x, height, z = mesh.vertices.T
colors = np.tile([1.0, 0.86, 0.88], (len(x), 1))
# Wrap staggered rows around the hips so the repeat meets at the side seam.
u = np.arctan2(z / 0.10, x / 0.20) / (2 * np.pi)
row = np.floor(height / 0.106)
hx = ((u * 6 + row * 0.5) % 1 - 0.5) * 3.2
hy = ((height / 0.106) % 1 - 0.5) * 3.1
hearts = (hx**2 + hy**2 - 1)**3 < hx**2 * hy**3
colors[hearts] = [0.81, 0.035, 0.16]
colors[height > 0.235] = [0.93, 0.36, 0.49]
np.savez_compressed(source.with_suffix(".npz"), vertices=mesh.vertices.astype(np.float32),
                    faces=mesh.faces.astype(np.int32), colors=colors.astype(np.float32))
