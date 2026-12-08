"""Deformable mesh types and the debris placed on the ground."""
from dataclasses import dataclass, replace
from pathlib import Path
from functools import partial

import numpy as np
from scipy.spatial.transform import Rotation

from bag_mesh import BagShape, build_bag

ASSETS = Path(__file__).with_name("assets")


@dataclass(frozen=True)
class Fabric:
    """Physical parameters of one debris type.

    density: areal density in kg/m² of the modeled surface.
    bending: bending rigidity in N·m (polyethylene film ≈ 1.5e-7, shirting
        ≈ 1e-5, denim ≈ 6e-5, 2 mm leather ≈ 1e-2).
    stretch: in-plane stiffness relative to woven cloth; knits are lower.
    wind: fraction of the air speed the surface catches. Porous fabrics and
        layered tubes or closed shells, whose back layer is shielded, are below 1.
    stuffing: firmness in [0, 1] of the stuffing that holds a closed shell's
        volume: the fraction of lost volume restored each frame. 0 for open garments.
    """

    density: float
    bending: float
    stretch: float = 1.0
    wind: float = 1.0
    stuffing: float = 0.0


@dataclass(frozen=True)
class Cloth:
    vertices: np.ndarray
    faces: np.ndarray
    colors: np.ndarray
    # Optional per-vertex mask of a part that moves as one rigid body, such as
    # an umbrella shaft; the cloth solvers alone would let it bend.
    rigid: np.ndarray | None = None


@dataclass(frozen=True)
class Placement:
    kind: str
    xz: tuple[float, float]
    rotation: tuple[float, float, float]


def plastic_bag():
    vertices, faces, uv = build_bag(BagShape(columns=36, row_spacing=0.024))
    colors = np.where(((uv[:, 0] * 20).astype(int) % 2 == 0)[:, None],
                      [0.93, 0.09, 0.16], [0.93, 0.88, 0.77])
    return Cloth(vertices, faces, colors)


def raincoat():
    with np.load(ASSETS / "raincoat.npz") as mesh:
        vertices, faces = mesh["vertices"], mesh["faces"]
    colors = np.broadcast_to([1.0, 0.66, 0.035], vertices.shape).copy()
    # Dark snaps down the front, following the cloth vertices.
    snaps = np.array([0.69, 0.81, 0.93, 1.05, 1.17, 1.29])
    distance = np.abs(vertices[:, 1, None] - snaps).min(axis=1)
    colors[(vertices[:, 2] > 0.10) & (np.abs(vertices[:, 0]) < 0.025) & (distance < 0.016)] = [0.18, 0.12, 0.05]
    return Cloth(vertices, faces, colors)


def garment(name, fabric, trim, bands):
    with np.load(ASSETS / f"{name}.npz") as mesh:
        vertices, faces = mesh["vertices"], mesh["faces"]
    colors = np.broadcast_to(fabric, vertices.shape).copy()
    height = vertices[:, 1]
    for low, high in bands:
        colors[(height >= low) & (height <= high)] = trim
    return Cloth(vertices, faces, colors)


def pants():
    return garment("pants", [0.17, 0.39, 0.70], [0.08, 0.20, 0.43],
                   [(0, 0.05), (0.95, 1.02)])


def sock():
    return garment("sock", [0.96, 0.94, 0.85], [0.81, 0.18, 0.12],
                   [(0.21, 0.23), (0.25, 0.27)])


def tank_top():
    return garment("tank_top", [0.98, 0.98, 0.97], [0.91, 0.91, 0.90],
                   [(0, 0.035)])


def baked_cloth(name):
    with np.load(ASSETS / f"{name}.npz") as mesh:
        return Cloth(mesh["vertices"], mesh["faces"], mesh["colors"])


def umbrella():
    cloth = baked_cloth("umbrella")
    x, _, z = cloth.vertices.T
    # The hollow shaft and the canopy rim it continues from.
    return replace(cloth, rigid=np.hypot(x, z) < 0.02)


CLOTH_TYPES = {"Plastic bag": plastic_bag, "Raincoat": raincoat, "Pants": pants, "Sock": sock,
               "White tank top": tank_top, "Heart-print underwear": partial(baked_cloth, "underwear"),
               "Towel": partial(baked_cloth, "towel"),
               "Leather belt": partial(baked_cloth, "belt"),
               "Necktie": partial(baked_cloth, "necktie"),
               "Scarf": partial(baked_cloth, "scarf"),
               "Skirt": partial(baked_cloth, "skirt"),
               "Umbrella": umbrella,
               "Teddy bear": partial(baked_cloth, "teddy_bear"),
               "Bedsheet": partial(baked_cloth, "bedsheet"),
               "Hat": partial(baked_cloth, "hat")}
FABRICS = {
    # ~20 µm LDPE film: very light and limp, catches all the wind.
    "Plastic bag": Fabric(density=0.02, bending=1.5e-7, stretch=1.0, wind=1.0),
    # PU-coated nylon shell: non-porous, noticeably stiffer than shirting.
    "Raincoat": Fabric(density=0.22, bending=2e-5, stretch=1.0, wind=0.85),
    # 12 oz denim: heavy, stiff, two shielding layers per leg.
    "Pants": Fabric(density=0.40, bending=6e-5, stretch=1.0, wind=0.75),
    # Cotton knit tube: stretchy and fairly limp.
    "Sock": Fabric(density=0.28, bending=4e-6, stretch=0.3, wind=0.75),
    # Single jersey: light, soft, stretchy.
    "White tank top": Fabric(density=0.15, bending=3e-6, stretch=0.4, wind=0.8),
    # Cotton-elastane: soft and very stretchy.
    "Heart-print underwear": Fabric(density=0.18, bending=3e-6, stretch=0.3, wind=0.8),
    # Terry cloth: heavy, porous loops, moderately stiff.
    "Towel": Fabric(density=0.45, bending=2e-5, stretch=0.8, wind=0.85),
    # ~2 mm leather dress strap (~70 g): heavy and stiff, barely stretches.
    "Leather belt": Fabric(density=1.8, bending=1e-2, stretch=4.0, wind=1.0),
    # Silk shell over a wool interlining: holds its shape.
    "Necktie": Fabric(density=0.25, bending=4e-5, stretch=1.0, wind=0.95),
    # Light wool: soft drape.
    "Scarf": Fabric(density=0.20, bending=5e-6, stretch=0.6, wind=0.85),
    # Cotton twill.
    "Skirt": Fabric(density=0.22, bending=1.5e-5, stretch=1.0, wind=0.85),
    # Nylon canopy with ribs smeared into the surface: stiff, non-porous.
    "Umbrella": Fabric(density=0.35, bending=5e-4, stretch=2.0, wind=1.0),
    # Plush shell with the stuffing mass spread over it (~0.3 kg). Firm
    # stuffing keeps it round; as a closed shell only its front half really
    # faces the wind.
    "Teddy bear": Fabric(density=0.75, bending=3e-5, stretch=1.5, wind=0.7, stuffing=0.8),
    # Cotton percale: light, soft drape.
    "Bedsheet": Fabric(density=0.12, bending=8e-6, stretch=1.0, wind=0.9),
    # Cotton canvas bucket hat with a stitched brim.
    "Hat": Fabric(density=0.35, bending=2e-4, stretch=1.5, wind=0.85),
}
PLACEMENTS = (
    Placement("Plastic bag", (1.38, 0.18), (76, 12, 25)),
    Placement("Raincoat", (0.25, 1.25), (0, 0, 90)),
    Placement("Plastic bag", (-1.32, 0.28), (79, 55, -25)),
    Placement("Plastic bag", (0.75, -1.52), (82, 20, 68)),
    Placement("White tank top", (1.35, -0.90), (85, 8, 16)),
    Placement("Heart-print underwear", (-0.46, -1.72), (83, 10, -12)),
    Placement("Towel", (-1.50, -0.52), (4, 12, 0)),
    Placement("Leather belt", (0.0, -1.30), (1, 0, 3)),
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
