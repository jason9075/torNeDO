"""Spatial vortex, cloth aerodynamics, and contact-triggered branch snags."""
import gc
from dataclasses import dataclass

import numpy as np
import torch
import warp as wp

from debris import CLOTH_TYPES, PLACEMENTS, ground_vertices
from physics import FRAME_DT, ClothBackend, create_backend, warp_stream
from tree import TREE_SCALE, collision_meshes

STORM_CENTER = np.zeros(3, dtype=np.float32)
CATCH_DISTANCE = 0.055


@wp.kernel(enable_backward=False)
def _branch_contact(
    mesh: wp.uint64,
    positions: wp.array[wp.vec3],
    distances: wp.array[float],
    radius: float,
):
    i = wp.tid()
    hit = wp.mesh_query_point_no_sign(mesh, positions[i], radius)
    distances[i] = 1.0
    if hit.result:
        closest = wp.mesh_eval_position(mesh, hit.face, hit.u, hit.v)
        distances[i] = wp.length(positions[i] - closest)


def storm_at(t):
    ramp = min(t / 2.0, 1.0)
    return STORM_CENTER, ramp * ramp * (3.0 - 2.0 * ramp)


def air_velocity(points, t, center, strength):
    x, y, z = points.unbind(dim=1)
    dx, dz = x - center[0], z - center[2]
    core = 1.25 + 0.14 * y.clamp(0, 10)
    radius_sq = dx.square() + dz.square()
    circulation = 12.0 * core / (radius_sq + core.square())
    inflow = 8.0 / (radius_sq + core.square()).sqrt()
    radial_lift = torch.exp(-radius_sq / (2.6 * core.square()))
    height = y.clamp_min(0)
    lift = radial_lift * (17.0 * torch.exp(-0.27 * height) + 0.6)
    gust = torch.sin(2.8 * t + 0.8 * x + 0.6 * z)
    return strength * torch.stack((
        circulation * dz - inflow * dx,
        lift * (1.0 + 0.12 * gust),
        -circulation * dx - inflow * dz,
    ), dim=1)


@dataclass(frozen=True)
class DeviceGeometry:
    faces: torch.Tensor
    coupling: torch.Tensor
    branches: wp.Mesh
    distances: torch.Tensor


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

        self.tree, self.branches = collision_meshes()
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
        wp_device = wp.get_device(str(device))
        branch_points = wp.array(np.array(self.branches.vertices, dtype=np.float32),
                                 dtype=wp.vec3, device=wp_device)
        branch_indices = wp.array(np.array(self.branches.faces, dtype=np.int32).ravel(),
                                  dtype=wp.int32, device=wp_device)
        return DeviceGeometry(
            torch.as_tensor(self.triangles, device=device),
            torch.as_tensor(self.face_coupling, device=device),
            wp.Mesh(branch_points, branch_indices),
            torch.empty(len(self.rest_positions), device=device),
        )

    @torch.no_grad()
    def switch_backend(self, name, intensity):
        if name == self.backend_name:
            return

        candidate = self._create_backend(name)
        device = candidate.positions.device
        geometry = self.geometry if device == self.device else self._geometry_on(device)
        anchors = {item: (vertex, point.to(device)) for item, (vertex, point) in self.anchors.items()}
        positions, velocity = self.backend.positions, self.backend.velocity
        candidate.restore_motion(positions, velocity)
        candidate.set_pins(dict(anchors.values()))

        # Probe the incoming pose before publishing it. This also warms the
        # solver without advancing the scene or discarding the running backend
        # if the replacement cannot step this pose.
        t = self.frames * FRAME_DT
        center, strength = storm_at(t)
        candidate.step(self._wind_acceleration(candidate, geometry, t, center, strength * intensity))
        if not bool(torch.isfinite(candidate.positions).all() & torch.isfinite(candidate.velocity).all()):
            raise FloatingPointError(f"{name} could not advance the current cloth pose")
        candidate.restore_motion(positions, velocity)

        self.backend = candidate
        self.geometry = geometry
        self.anchors = anchors
        self.backend_name = name
        # Captured solver graphs can keep the outgoing solver alive in cycles.
        gc.collect()

    def reset(self):
        self.backend.reset()
        self.frames = 0
        self.status = np.ones(len(self.objects), dtype=np.uint8)
        self.anchors = {}

    def _wind_acceleration(self, backend: ClothBackend, geometry, t, center, strength):
        faces = geometry.faces
        x = backend.positions[faces]
        v = backend.velocity[faces].mean(dim=1)
        normal = torch.linalg.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
        area2 = normal.norm(dim=1, keepdim=True).clamp_min(1e-10)
        normal = normal / area2
        relative = air_velocity(x.mean(dim=1), t, center, strength) * geometry.coupling - v
        un = (relative * normal).sum(dim=1, keepdim=True)
        tangent = relative - un * normal
        force = 0.3 * area2 * (1.2 * un.abs() * un * normal
                                + 0.065 * tangent.norm(dim=1, keepdim=True) * tangent)
        accel = torch.zeros_like(backend.positions)
        accel.index_add_(0, faces.reshape(-1), (force / 3).repeat_interleave(3, dim=0))
        accel.div_(backend.mass)
        accel.mul_(85 / accel.norm(dim=1, keepdim=True).clamp_min(85))
        return accel

    def _catch(self):
        if not np.any(self.status == 1):
            return
        geometry = self.geometry
        with wp.ScopedStream(warp_stream(self.device), sync_enter=False, sync_exit=False):
            wp.launch(_branch_contact, len(self.backend.positions),
                      [geometry.branches.id, wp.from_torch(self.backend.positions, dtype=wp.vec3),
                       wp.from_torch(geometry.distances), CATCH_DISTANCE], device=geometry.branches.device)
        closest = torch.stack([
            torch.min(geometry.distances[span], dim=0).indices for span, _, _ in self.objects
        ]).cpu().tolist()
        vertex_ids = [obj[0].start + local for obj, local in zip(self.objects, closest)]
        distances = geometry.distances[vertex_ids].cpu().tolist()
        changed = False
        for index, (vertex, distance) in enumerate(zip(vertex_ids, distances)):
            if self.status[index] == 1 and distance < CATCH_DISTANCE:
                self.anchors[index] = (vertex, self.backend.positions[vertex].clone())
                self.status[index] = 2
                changed = True
        if changed:
            self.backend.set_pins(dict(self.anchors.values()))

    @torch.no_grad()
    def step(self, enabled, intensity):
        if enabled:
            self.frames += 1
        t = self.frames * FRAME_DT
        center, strength = storm_at(t)
        strength *= intensity
        if not enabled:
            return t, center, strength
        self.backend.step(self._wind_acceleration(self.backend, self.geometry, t, center, strength))
        if not bool(torch.isfinite(self.backend.positions).all()):
            self.reset()
            raise FloatingPointError(f"{self.backend_name} produced non-finite cloth positions")
        self._catch()
        return t, center, strength

    @torch.no_grad()
    def warm_up(self):
        center, strength = storm_at(FRAME_DT)
        self.backend.step(self._wind_acceleration(self.backend, self.geometry, FRAME_DT, center, strength))
        self.reset()

    def positions(self):
        return self.backend.positions.cpu().numpy()

    def topology(self):
        return {
            "tree_scale": TREE_SCALE,
            "backend": self.backend_name,
            "device": self.device.type,
            "objects": [
                {"name": placement.kind, "vertices": span.stop - span.start,
                 "indices": cloth.faces.ravel().tolist(), "colors": cloth.colors.tolist()}
                for span, placement, cloth in self.objects
            ],
        }
