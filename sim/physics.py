"""Cloth solver interface used by the tornado scene.

Adapters own the mutable positions and velocities. The scene
reads these tensors without modifying them and submits one acceleration field
per 60 Hz tick. Motion can be restored when changing solvers.
"""
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch
import warp as wp


class ClothBackend(Protocol):
    positions: torch.Tensor
    velocity: torch.Tensor
    mass: torch.Tensor

    def step(self, acceleration: torch.Tensor) -> None: ...
    def restore_motion(self, positions: torch.Tensor, velocity: torch.Tensor) -> None: ...
    def reset(self) -> None: ...


BACKENDS = ("nedo", "xpbd")
FRAME_DT = 1 / 60
SUBSTEPS = 5
CLOTH_DENSITY = 0.1
CONTACT_MARGIN = 0.006
# Bending rigidity (N·m) of ~20 µm polyethylene film. Both solvers were
# originally tuned with this as the single, shared cloth stiffness.
FILM_BENDING = 1.5e-7


@dataclass(frozen=True)
class Materials:
    """Per-vertex material properties; every vertex of one object shares them.

    density: areal density in kg/m².
    bending: bending rigidity in N·m.
    stretch: in-plane stiffness relative to woven cloth (1.0).
    """

    density: np.ndarray
    bending: np.ndarray
    stretch: np.ndarray

    @classmethod
    def uniform(cls, count):
        return cls(np.full(count, CLOTH_DENSITY, np.float32), np.full(count, FILM_BENDING, np.float32),
                   np.ones(count, np.float32))

    def face_mass(self, positions, faces):
        """Lumped vertex masses from triangle areas and the per-vertex density."""
        triangles = positions[faces]
        area = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                       triangles[:, 2] - triangles[:, 0]), axis=1) * 0.5
        mass = np.zeros(len(positions), dtype=np.float64)
        np.add.at(mass, faces.ravel(), np.repeat(area * self.density[faces[:, 0]] / 3, 3))
        return mass.clip(min=1e-9).astype(np.float32)

    def hinge_weight(self, positions, opposite, shared):
        """Discrete-shell bending weight 3·B·|e|²/(A₁+A₂) per interior edge."""
        e0, e1 = positions[shared[:, 0]], positions[shared[:, 1]]
        edge = e1 - e0
        area = (np.linalg.norm(np.cross(edge, positions[opposite[:, 0]] - e0), axis=1)
                + np.linalg.norm(np.cross(edge, positions[opposite[:, 1]] - e0), axis=1)) * 0.5
        length_sq = (edge * edge).sum(axis=1)
        return (3 * self.bending[shared[:, 0]] * length_sq / area.clip(min=1e-12)).astype(np.float32)


@dataclass(frozen=True)
class Arena:
    half_width: float = 7.0
    ceiling: float = 7.7


ARENA = Arena()


def create_backend(name, positions, faces, tree, iterations, materials=None) -> ClothBackend:
    materials = materials or Materials.uniform(len(positions))
    if name == "nedo":
        from nedo_backend import NedoBackend
        return NedoBackend(positions, faces, tree, ARENA, iterations, materials)
    if name == "xpbd":
        from xpbd_backend import XpbdBackend
        return XpbdBackend(positions, faces, tree, ARENA, iterations, materials)
    raise ValueError(f"Unknown cloth backend: {name}")


def warp_stream(device):
    if device.type == "cuda":
        return wp.stream_from_torch(torch.cuda.current_stream(device))
    return None
