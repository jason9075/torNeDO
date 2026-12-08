"""Cloth solver interface used by the tornado scene.

Adapters own the mutable positions, velocities, and pin constraints. The scene
reads these tensors without modifying them and submits one acceleration field
per 60 Hz tick. Motion can be restored independently of the world-space pin targets.
"""
from dataclasses import dataclass
from typing import Protocol

import torch
import warp as wp


class ClothBackend(Protocol):
    positions: torch.Tensor
    velocity: torch.Tensor
    mass: torch.Tensor

    def step(self, acceleration: torch.Tensor) -> None: ...
    def restore_motion(self, positions: torch.Tensor, velocity: torch.Tensor) -> None: ...
    def set_pins(self, anchors: dict[int, torch.Tensor]) -> None: ...
    def reset(self) -> None: ...


BACKENDS = ("nedo", "xpbd")
FRAME_DT = 1 / 60
SUBSTEPS = 5
CLOTH_DENSITY = 0.1
CONTACT_MARGIN = 0.006


@dataclass(frozen=True)
class Arena:
    half_width: float = 7.0
    ceiling: float = 7.7


ARENA = Arena()


def create_backend(name, positions, faces, tree, iterations) -> ClothBackend:
    if name == "nedo":
        from nedo_backend import NedoBackend
        return NedoBackend(positions, faces, tree, ARENA, iterations)
    if name == "xpbd":
        from xpbd_backend import XpbdBackend
        return XpbdBackend(positions, faces, tree, ARENA, iterations)
    raise ValueError(f"Unknown cloth backend: {name}")


def warp_stream(device):
    if device.type == "cuda":
        return wp.stream_from_torch(torch.cuda.current_stream(device))
    return None
