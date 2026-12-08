"""Export the Forma accessories as single-sided, vertex-colored NeDO meshes."""
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import trimesh


def bake(name, directory):
    source = Path(__file__).with_name(f"{name}.forma")
    export = directory / f"{name}.glb"
    subprocess.run(["forma", "eval", "--out", export, source], check=True)
    mesh = trimesh.load(export, force="mesh")
    mesh.merge_vertices(merge_norm=True, merge_tex=True)
    # Keep the upper fabric surface, including the sloped sides of the hat.
    keep = mesh.face_normals[:, 1] > (0.01 if name == "hat" else 0.8)
    if name == "belt":
        x, _, z = mesh.triangles_center.T
        offset = z + 0.075 * np.sin(0.085 * x / 0.015)
        buckle_opening = (x > 0.015) & (x < 0.060) & (np.abs(offset) < 0.016)
        keep &= ~buckle_opening
    if name == "skirt":
        keep = np.abs(mesh.face_normals[:, 1]) < 0.98
    if name == "umbrella":
        keep = (mesh.face_normals[:, 1] > 0.1) & (mesh.triangles_center[:, 1] < 0.1849)
    mesh.update_faces(keep)
    mesh.remove_unreferenced_vertices()
    if name == "umbrella":
        # Continue the canopy's inner rim downward into a connected hollow shaft.
        rim = np.flatnonzero(mesh.vertices[:, 1] > 0.1849)
        angles = np.arctan2(mesh.vertices[rim, 2], mesh.vertices[rim, 0])
        rim = rim[np.argsort(angles)]
        vertices, faces = mesh.vertices.tolist(), mesh.faces.tolist()
        top = mesh.vertices[rim].copy()
        for height in np.linspace(0.145, -0.40, 7):
            ring = top.copy()
            ring[:, 1] = height
            lower = np.arange(len(vertices), len(vertices) + len(ring))
            vertices.extend(ring.tolist())
            for i in range(len(rim)):
                j = (i + 1) % len(rim)
                faces.extend([[rim[i], lower[i], lower[j]], [rim[i], lower[j], rim[j]]])
            rim = lower
        mesh = trimesh.Trimesh(vertices, faces, process=False)
        mesh.fix_normals()
    assert mesh.body_count == 1 and mesh.euler_number == (0 if name in ("belt", "skirt", "umbrella") else 1)
    x, y, z = mesh.vertices.T
    if name == "towel":
        colors = np.tile([0.10, 0.66, 0.70], (len(x), 1))
        hem_distance = np.minimum(x, x.max() - x)
        colors[(hem_distance < 0.016) | (np.abs(hem_distance - 0.09) < 0.016)] = [0.94, 0.98, 0.90]
    elif name == "belt":
        colors = np.tile([0.35, 0.16, 0.075], (len(x), 1))
        colors[x < 0.068] = [0.78, 0.64, 0.35]
    elif name == "necktie":
        colors = np.tile([0.50, 0.055, 0.12], (len(x), 1))
        colors[(x + z) % 0.13 < 0.026] = [0.95, 0.73, 0.40]
    elif name == "scarf":
        colors = np.tile([0.76, 0.24, 0.09], (len(x), 1))
        colors[(x + 0.022) % 0.276 < 0.05] = [0.99, 0.79, 0.41]
    elif name == "bedsheet":
        colors = np.tile([0.87, 0.94, 1.0], (len(x), 1))
        colors[(x < 0.05) | (x > x.max() - 0.05)] = [0.54, 0.72, 0.90]
    elif name == "skirt":
        colors = np.tile([0.46, 0.26, 0.66], (len(x), 1))
        colors[y > 0.40] = [0.30, 0.15, 0.45]
    elif name == "umbrella":
        panels = np.floor(np.arctan2(z, x) * 4 / np.pi + 0.001)
        colors = np.tile([0.09, 0.37, 0.72], (len(x), 1))
        colors[panels % 2 == 0] = [0.30, 0.69, 0.95]
        colors[np.hypot(x, z) < 0.014] = [0.27, 0.27, 0.30]
    else:
        colors = np.tile([0.78, 0.65, 0.45], (len(x), 1))
        colors[(y > 0.040) & (y < 0.080)] = [0.26, 0.20, 0.15]
    np.savez_compressed(source.with_suffix(".npz"), vertices=mesh.vertices.astype(np.float32),
                        faces=mesh.faces.astype(np.int32), colors=colors.astype(np.float32))


with tempfile.TemporaryDirectory() as temporary:
    for accessory in ("towel", "belt", "hat", "necktie", "scarf", "bedsheet", "skirt", "umbrella"):
        bake(accessory, Path(temporary))
