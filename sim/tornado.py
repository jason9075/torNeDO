"""Spatial vortex, cloth aerodynamics, and contact-triggered branch snags."""
import numpy as np
import torch
import warp as wp

from debris import CLOTH_TYPES, PLACEMENTS, ground_vertices
from physics import FRAME_DT, create_backend, warp_stream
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

        tree, branches = collision_meshes()
        positions = np.ascontiguousarray(np.concatenate(parts), dtype=np.float32)
        faces = np.ascontiguousarray(np.concatenate(faces), dtype=np.int64)
        self.backend = create_backend(backend, positions, faces, tree, iterations)
        self.device = self.backend.positions.device
        self.faces = torch.as_tensor(faces, device=self.device)
        self.coupling = self.tensor(coupling)[:, None]
        self.branch_points = self.tensor(branches.vertices)
        self.branch_indices = torch.as_tensor(np.asarray(branches.faces).ravel().copy(),
                                              dtype=torch.int32, device=self.device)
        self.branch_mesh = wp.Mesh(wp.from_torch(self.branch_points, dtype=wp.vec3),
                                   wp.from_torch(self.branch_indices, dtype=wp.int32))
        self.distances = torch.empty(len(positions), device=self.device)
        self.reset()

    def tensor(self, data):
        return torch.as_tensor(np.array(data, dtype=np.float32, order="C", copy=True), device=self.device)

    def reset(self):
        self.backend.reset()
        self.frames = 0
        self.status = np.ones(len(self.objects), dtype=np.uint8)
        self.anchors = {}

    def _wind_acceleration(self, t, center, strength):
        x = self.backend.positions[self.faces]
        v = self.backend.velocity[self.faces].mean(dim=1)
        normal = torch.linalg.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
        area2 = normal.norm(dim=1, keepdim=True).clamp_min(1e-10)
        normal = normal / area2
        relative = air_velocity(x.mean(dim=1), t, center, strength) * self.coupling - v
        un = (relative * normal).sum(dim=1, keepdim=True)
        tangent = relative - un * normal
        force = 0.3 * area2 * (1.2 * un.abs() * un * normal
                                + 0.065 * tangent.norm(dim=1, keepdim=True) * tangent)
        accel = torch.zeros_like(self.backend.positions)
        accel.index_add_(0, self.faces.reshape(-1), (force / 3).repeat_interleave(3, dim=0))
        accel.div_(self.backend.mass)
        accel.mul_(85 / accel.norm(dim=1, keepdim=True).clamp_min(85))
        return accel

    def _catch(self):
        if not np.any(self.status == 1):
            return
        with wp.ScopedStream(warp_stream(self.device), sync_enter=False, sync_exit=False):
            wp.launch(_branch_contact, len(self.backend.positions),
                      [self.branch_mesh.id, wp.from_torch(self.backend.positions, dtype=wp.vec3),
                       wp.from_torch(self.distances), CATCH_DISTANCE], device=self.branch_mesh.device)
        closest = torch.stack([
            torch.min(self.distances[span], dim=0).indices for span, _, _ in self.objects
        ]).cpu().tolist()
        vertex_ids = [obj[0].start + local for obj, local in zip(self.objects, closest)]
        distances = self.distances[vertex_ids].cpu().tolist()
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
        self.backend.step(self._wind_acceleration(t, center, strength))
        if not bool(torch.isfinite(self.backend.positions).all()):
            self.reset()
            raise FloatingPointError(f"{self.backend_name} produced non-finite cloth positions")
        self._catch()
        return t, center, strength

    @torch.no_grad()
    def warm_up(self):
        center, strength = storm_at(FRAME_DT)
        self.backend.step(self._wind_acceleration(FRAME_DT, center, strength))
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
