"""Deformable mesh types and the debris placed on the ground."""
from dataclasses import dataclass
from pathlib import Path
from functools import partial

import numpy as np
from scipy.spatial.transform import Rotation

from bag_mesh import BagShape, build_bag

ASSETS = Path(__file__).with_name("assets")


@dataclass(frozen=True)
class Cloth:
    vertices: np.ndarray
    faces: np.ndarray
    colors: np.ndarray
    wind_coupling: float


@dataclass(frozen=True)
class Placement:
    kind: str
    xz: tuple[float, float]
    rotation: tuple[float, float, float]


def plastic_bag():
    vertices, faces, uv = build_bag(BagShape(columns=36, row_spacing=0.024))
    colors = np.where(((uv[:, 0] * 20).astype(int) % 2 == 0)[:, None],
                      [0.93, 0.09, 0.16], [0.93, 0.88, 0.77])
    return Cloth(vertices, faces, colors, 1.0)


def raincoat():
    with np.load(ASSETS / "raincoat.npz") as mesh:
        vertices, faces = mesh["vertices"], mesh["faces"]
    colors = np.broadcast_to([1.0, 0.66, 0.035], vertices.shape).copy()
    # Dark snaps down the front, following the cloth vertices.
    snaps = np.array([0.69, 0.81, 0.93, 1.05, 1.17, 1.29])
    distance = np.abs(vertices[:, 1, None] - snaps).min(axis=1)
    colors[(vertices[:, 2] > 0.10) & (np.abs(vertices[:, 0]) < 0.025) & (distance < 0.016)] = [0.18, 0.12, 0.05]
    return Cloth(vertices, faces, colors, 0.76)


def garment(name, fabric, trim, bands, coupling):
    with np.load(ASSETS / f"{name}.npz") as mesh:
        vertices, faces = mesh["vertices"], mesh["faces"]
    colors = np.broadcast_to(fabric, vertices.shape).copy()
    height = vertices[:, 1]
    for low, high in bands:
        colors[(height >= low) & (height <= high)] = trim
    return Cloth(vertices, faces, colors, coupling)


def pants():
    return garment("pants", [0.17, 0.39, 0.70], [0.08, 0.20, 0.43],
                   [(0, 0.05), (0.95, 1.02)], 0.64)


def sock():
    return garment("sock", [0.96, 0.94, 0.85], [0.81, 0.18, 0.12],
                   [(0.21, 0.23), (0.25, 0.27)], 0.90)


def tank_top():
    return garment("tank_top", [0.98, 0.98, 0.97], [0.91, 0.91, 0.90],
                   [(0, 0.035)], 0.85)


def baked_cloth(name, coupling):
    with np.load(ASSETS / f"{name}.npz") as mesh:
        return Cloth(mesh["vertices"], mesh["faces"], mesh["colors"], coupling)


CLOTH_TYPES = {"Plastic bag": plastic_bag, "Raincoat": raincoat, "Pants": pants, "Sock": sock,
               "White tank top": tank_top, "Heart-print underwear": partial(baked_cloth, "underwear", 0.86),
               "Towel": partial(baked_cloth, "towel", 0.90),
               "Leather belt": partial(baked_cloth, "belt", 0.60),
               "Necktie": partial(baked_cloth, "necktie", 0.84),
               "Scarf": partial(baked_cloth, "scarf", 0.9),
               "Skirt": partial(baked_cloth, "skirt", 0.77),
               "Umbrella": partial(baked_cloth, "umbrella", 0.94),
               "Teddy bear": partial(baked_cloth, "teddy_bear", 0.79),
               "Bedsheet": partial(baked_cloth, "bedsheet", 0.93),
               "Hat": partial(baked_cloth, "hat", 0.78)}
PLACEMENTS = (
    Placement("Plastic bag", (1.38, 0.18), (76, 12, 25)),
    Placement("Raincoat", (0.25, 1.25), (0, 0, 90)),
    Placement("Plastic bag", (-1.32, 0.28), (79, 55, -25)),
    Placement("Plastic bag", (0.75, -1.52), (82, 20, 68)),
    Placement("White tank top", (1.35, -0.90), (85, 8, 16)),
    Placement("Heart-print underwear", (-0.46, -1.72), (83, 10, -12)),
    Placement("Towel", (-1.50, -0.52), (4, 12, 0)),
    Placement("Leather belt", (0.42, 2.18), (1, -10, 3)),
    Placement("Hat", (1.65, -1.63), (8, 22, 5)),
    Placement("Necktie", (-1.98, 0.70), (2, 68, 1)),
    Placement("Scarf", (-2.04, -1.66), (3, 63, 0)),
    Placement("Skirt", (-0.80, 1.94), (77, 12, 8)),
    Placement("Umbrella", (2.10, -0.40), (98, 16, 6)),
    Placement("Teddy bear", (1.15, 1.73), (6, 28, -4)),
    Placement("Bedsheet", (0.0, -2.76), (2, 5, 0)),
    Placement("Pants", (-1.18, -1.32), (86, -18, 20)),
    Placement("Sock", (1.84, 1.22), (82, 30, -35)),
    Placement("Sock", (-1.48, 1.58), (86, 50, 25)),
)


def ground_vertices(cloth, placement):
    centered = cloth.vertices - cloth.vertices.mean(axis=0)
    positions = Rotation.from_euler("xyz", placement.rotation, degrees=True).apply(centered)
    positions[:, [0, 2]] += placement.xz
    positions[:, 1] += 0.006 - positions[:, 1].min()
    return positions.astype(np.float32)
