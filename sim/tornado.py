"""Spatial vortex and cloth aerodynamics."""
import gc
from dataclasses import dataclass

import numpy as np
import torch

from debris import CLOTH_TYPES, PLACEMENTS, ground_vertices
from physics import ARENA, FRAME_DT, ClothBackend, create_backend
from tree import TREE_SCALE, collision_mesh

STORM_CENTER = np.zeros(3, dtype=np.float32)
WIND_SAMPLES = torch.tensor([
    (x, y, z)
    for y in (0.6, 2.5, 5.0)
    for z in (-4, -2, 0, 2, 4)
    for x in (-4, -2, 0, 2, 4)
], dtype=torch.float32, device="cpu")


@dataclass(frozen=True)
class WindSettings:
    strength: float = 1.0
    circulation: float = 1.0
    inflow: float = 1.0
    updraft: float = 1.0
    gusts: float = 1.0

    def effective_strength(self, ramp):
        return ramp * self.strength if self.circulation or self.inflow or self.updraft else 0.0


def storm_at(t):
    ramp = min(t / 2.0, 1.0)
    return STORM_CENTER, ramp * ramp * (3.0 - 2.0 * ramp)


def air_velocity(points, t, center, strength, wind):
    if strength == 0.0:
        return torch.zeros_like(points)
    x, y, z = points.unbind(dim=1)
    dx, dz = x - center[0], z - center[2]
    core = 1.25 + 0.14 * y.clamp(0, 10)
    radius_sq = dx.square() + dz.square()
    circulation = (12.0 * wind.circulation) * core / (radius_sq + core.square())
    inflow = (8.0 * wind.inflow) / (radius_sq + core.square()).sqrt()
    radial_lift = torch.exp(-radius_sq / (2.6 * core.square()))
    height = y.clamp_min(0)
    lift = wind.updraft * radial_lift * (17.0 * torch.exp(-0.27 * height) + 0.6)
    gust = torch.sin(2.8 * t + 0.8 * x + 0.6 * z)
    return strength * torch.stack((
        circulation * dz - inflow * dx,
        lift * (1.0 + (0.12 * wind.gusts) * gust),
        -circulation * dx - inflow * dz,
    ), dim=1)


@dataclass(frozen=True)
class DeviceGeometry:
    faces: torch.Tensor
    coupling: torch.Tensor


class Tornado:
    def __init__(self, backend="nedo", iterations=4):
        self.backend_name = backend
        types = {name: load() for name, load in CLOTH_TYPES.items()}
        parts, faces, coupling = [], [], []
        self.objects = []
        offset = 0
        for placement in PLACEMENTS:
            cloth = types[placement.kind]
            vertices = ground_vertices(cloth, placement)
            self.objects.append((slice(offset, offset + len(vertices)), placement, cloth))
            parts.append(vertices)
            faces.append(cloth.faces + offset)
            coupling.extend([cloth.wind_coupling] * len(cloth.faces))
            offset += len(vertices)

        self.tree = collision_mesh()
        self.rest_positions = np.ascontiguousarray(np.concatenate(parts), dtype=np.float32)
        self.triangles = np.ascontiguousarray(np.concatenate(faces), dtype=np.int64)
        self.face_coupling = np.array(coupling, dtype=np.float32)[:, None]
        self.iterations = iterations
        self.backend = self._create_backend(backend)
        self.geometry = self._geometry_on(self.device)
        self.reset()

    @property
    def device(self):
        return self.backend.positions.device

    def _create_backend(self, name):
        return create_backend(name, self.rest_positions, self.triangles, self.tree, self.iterations)

    def _geometry_on(self, device):
        return DeviceGeometry(
            torch.as_tensor(self.triangles, device=device),
            torch.as_tensor(self.face_coupling, device=device),
        )

    @torch.no_grad()
    def switch_backend(self, name, wind):
        if name == self.backend_name:
            return

        candidate = self._create_backend(name)
        device = candidate.positions.device
        geometry = self.geometry if device == self.device else self._geometry_on(device)
        positions, velocity = self.backend.positions, self.backend.velocity
        candidate.restore_motion(positions, velocity)

        # Probe the incoming pose before publishing it. This also warms the
        # solver without advancing the scene or discarding the running backend
        # if the replacement cannot step this pose.
        t = self.frames * FRAME_DT
        center, ramp = storm_at(t)
        acceleration = self._wind_acceleration(candidate, geometry, t, center,
                                               wind.effective_strength(ramp), wind)
        candidate.step(acceleration)
        if not bool(torch.isfinite(candidate.positions).all() & torch.isfinite(candidate.velocity).all()):
            raise FloatingPointError(f"{name} could not advance the current cloth pose")
        candidate.restore_motion(positions, velocity)

        self.backend = candidate
        self.geometry = geometry
        self.backend_name = name
        # Captured solver graphs can keep the outgoing solver alive in cycles.
        gc.collect()

    def reset(self):
        self.backend.reset()
        self.frames = 0

    def _wind_acceleration(self, backend: ClothBackend, geometry, t, center, strength, wind):
        faces = geometry.faces
        x = backend.positions[faces]
        v = backend.velocity[faces].mean(dim=1)
        normal = torch.linalg.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
        area2 = normal.norm(dim=1, keepdim=True).clamp_min(1e-10)
        normal = normal / area2
        air = air_velocity(x.mean(dim=1), t, center, strength, wind)
        relative = air * geometry.coupling - v
        un = (relative * normal).sum(dim=1, keepdim=True)
        tangent = relative - un * normal
        force = 0.3 * area2 * (1.2 * un.abs() * un * normal
                                + 0.065 * tangent.norm(dim=1, keepdim=True) * tangent)
        accel = torch.zeros_like(backend.positions)
        accel.index_add_(0, faces.reshape(-1), (force / 3).repeat_interleave(3, dim=0))
        accel.div_(backend.mass)
        accel.mul_(85 / accel.norm(dim=1, keepdim=True).clamp_min(85))
        return accel

    @torch.no_grad()
    def step(self, enabled, wind=WindSettings()):
        if enabled:
            self.frames += 1
        t = self.frames * FRAME_DT
        center, ramp = storm_at(t)
        strength = wind.effective_strength(ramp)
        if not enabled:
            return t, center, strength
        self.backend.step(self._wind_acceleration(self.backend, self.geometry, t, center, strength, wind))
        if not bool(torch.isfinite(self.backend.positions).all()):
            self.reset()
            raise FloatingPointError(f"{self.backend_name} produced non-finite cloth positions")
        return t, center, strength

    @torch.no_grad()
    def warm_up(self):
        center, strength = storm_at(FRAME_DT)
        self.backend.step(self._wind_acceleration(self.backend, self.geometry, FRAME_DT, center,
                                                  strength, WindSettings()))
        self.reset()

    def positions(self):
        return self.backend.positions.cpu().numpy()

    def topology(self):
        return {
            "tree_scale": TREE_SCALE,
            "backend": self.backend_name,
            "device": self.device.type,
            "debug": {
                "arena_half_width": ARENA.half_width,
                "arena_ceiling": ARENA.ceiling,
                "tree_vertices": self.tree.vertices.tolist(),
                "tree_edges": self.tree.edges_unique.tolist(),
                "wind_samples": WIND_SAMPLES.tolist(),
            },
            "objects": [
                {"vertices": span.stop - span.start,
                 "indices": cloth.faces.ravel().tolist(), "colors": cloth.colors.tolist()}
                for span, _, cloth in self.objects
            ],
        }
