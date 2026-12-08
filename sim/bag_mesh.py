"""Procedural Taiwanese T-shirt plastic bag: a gusseted tube with a sealed bottom and two handles.

Coordinates are metres, Y up, bag centred on the Y axis with its bottom at y = 0.
The cross-section is an ellipse: x spans the bag width, z its depth; the gussets sit at x = ±a.
Bottom and handle tops are heat-sealed seams, modelled by merging each vertex at angle θ with its
mirror at -θ, so the mesh stays a single manifold surface open only at the mouth.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BagShape:
    half_width: float = 0.13      # a: half of the flat bag width (x)
    half_depth: float = 0.06      # b: half of the opened depth (z)
    body_height: float = 0.28     # height of the closed body below the mouth
    handle_height: float = 0.12   # extra height of the two handles above the mouth
    bottom_taper: float = 0.05    # height over which the bottom seam opens to full depth
    handle_half_angle_deg: float = 50.0  # angular half-width of each handle around its gusset
    columns: int = 72             # vertices around the circumference (must be even)
    row_spacing: float = 0.012


def build_bag(shape: BagShape = BagShape()):
    """Return (vertices[N,3] float32, faces[F,3] int64, uv[N,2] float32). uv.x is the circumferential
    fraction (for the stripe pattern), uv.y the normalised height."""
    nc = shape.columns
    assert nc % 2 == 0
    body_rows = int(round(shape.body_height / shape.row_spacing))
    handle_rows = int(round(shape.handle_height / shape.row_spacing))
    total_rows = body_rows + handle_rows
    total_height = shape.body_height + shape.handle_height

    theta = 2 * np.pi * np.arange(nc) / nc
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    # Handles are the columns within ±half-angle of either gusset (θ = 0 or π).
    handle_cos = np.cos(np.radians(shape.handle_half_angle_deg))
    in_handle = np.abs(cos_t) >= handle_cos - 1e-9

    def mirror(j):
        return (nc - j) % nc

    def depth_scale(y):
        # 0 at the bottom seam and at the handle tops, 1 in the open body.
        s = 1.0
        if y < shape.bottom_taper:
            s = np.sin(0.5 * np.pi * y / shape.bottom_taper)
        if y > shape.body_height:
            u = (y - shape.body_height) / shape.handle_height
            s = np.cos(0.5 * np.pi * u)
        return max(s, 0.0)

    index = -np.ones((total_rows + 1, nc), dtype=np.int64)
    verts, uvs = [], []
    for r in range(total_rows + 1):
        y = total_height * r / total_rows
        seam = r == 0 or r == total_rows
        s = depth_scale(y)
        for j in range(nc):
            if r > body_rows and not in_handle[j]:
                continue
            if seam and index[r, mirror(j)] >= 0:
                index[r, j] = index[r, mirror(j)]
                continue
            index[r, j] = len(verts)
            z = 0.0 if seam else shape.half_depth * s * sin_t[j]
            # Blend x from the ellipse (open bag) to evenly spaced (flat seam) so seam edges
            # do not shrink to sub-millimetre length near the gussets.
            folded = theta[j] if theta[j] <= np.pi else 2 * np.pi - theta[j]
            x_flat = 1.0 - 2.0 * folded / np.pi
            x = shape.half_width * (s * cos_t[j] + (1.0 - s) * x_flat)
            verts.append((x, y, z))
            uvs.append((j / nc, y / total_height))

    faces = []
    for r in range(total_rows):
        for j in range(nc):
            k = (j + 1) % nc
            quad = (index[r, j], index[r, k], index[r + 1, j], index[r + 1, k])
            if min(quad) < 0:
                continue
            a, b, c, d = quad
            for tri in ((a, b, d), (a, d, c)):
                if len(set(tri)) == 3:
                    faces.append(tri)

    return (np.asarray(verts, dtype=np.float32), np.asarray(faces, dtype=np.int64),
            np.asarray(uvs, dtype=np.float32))


if __name__ == "__main__":
    import trimesh

    v, f, _ = build_bag()
    mesh = trimesh.Trimesh(v, f, process=False)
    edges = mesh.edges_sorted
    _, counts = np.unique(edges, axis=0, return_counts=True)
    lengths = np.linalg.norm(v[f[:, 1]] - v[f[:, 0]], axis=1)
    print(f"verts={len(v)} faces={len(f)} edge-uses: {np.bincount(counts)} "
          f"edge len min/mean/max = {lengths.min()*1000:.1f}/{lengths.mean()*1000:.1f}/{lengths.max()*1000:.1f} mm "
          f"min tri area = {mesh.area_faces.min()*1e6:.2f} mm^2")
