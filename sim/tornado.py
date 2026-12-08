"""Spatial vortex and cloth aerodynamics."""
import gc
from dataclasses import dataclass

import numpy as np
import torch

from debris import CLOTH_TYPES, FABRICS, PLACEMENTS, ground_vertices
from physics import ARENA, FRAME_DT, SUBSTEPS, ClothBackend, Materials, create_backend
from tree import TREE_SCALE, collision_mesh

STORM_CENTER = np.zeros(3, dtype=np.float32)
# Fraction of a stuffed shell's volume rate cancelled each frame, and a safety
# cap on the stuffing acceleration (m/s²).
STUFFING_DAMPING = 0.5
STUFFING_MAX_ACCEL = 300.0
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
    # Closed, stuffed shells: their faces, owning shell index, rest volume, and
    # stuffing firmness per shell.
    shell_faces: torch.Tensor
    shell_owner: torch.Tensor
    shell_volume: torch.Tensor
    shell_firmness: torch.Tensor
    # Rigid parts: their vertex indices, owning part index, and rest positions.
    rigid_index: torch.Tensor
    rigid_owner: torch.Tensor
    rigid_rest: torch.Tensor
    rigid_parts: int


def signed_volumes(x, faces, owner, count):
    """Enclosed volume of each closed shell by the divergence theorem."""
    tri = x[faces]
    per_face = (tri[:, 0] * torch.linalg.cross(tri[:, 1], tri[:, 2])).sum(dim=1) / 6
    return torch.zeros(count, dtype=x.dtype, device=x.device).index_add_(0, owner, per_face)


class Tornado:
    def __init__(self, backend="nedo", iterations=4):
        self.backend_name = backend
        types = {name: load() for name, load in CLOTH_TYPES.items()}
        parts, faces, coupling = [], [], []
        density, bending, stretch = [], [], []
        shell_faces, shell_owner, shell_firmness = [], [], []
        rigid_index, rigid_owner = [], []
        self.objects = []
        offset = 0
        for placement in PLACEMENTS:
            cloth = types[placement.kind]
            fabric = FABRICS[placement.kind]
            vertices = ground_vertices(cloth, placement)
            self.objects.append((slice(offset, offset + len(vertices)), placement, cloth))
            parts.append(vertices)
            faces.append(cloth.faces + offset)
            coupling.extend([fabric.wind] * len(cloth.faces))
            for values, value in ((density, fabric.density), (bending, fabric.bending),
                                  (stretch, fabric.stretch)):
                values.extend([value] * len(vertices))
            if fabric.stuffing:
                shell_faces.append(cloth.faces + offset)
                shell_owner.extend([len(shell_firmness)] * len(cloth.faces))
                shell_firmness.append(fabric.stuffing)
            if cloth.rigid is not None:
                part = np.flatnonzero(cloth.rigid) + offset
                rigid_owner.extend([len(rigid_index)] * len(part))
                rigid_index.append(part)
            offset += len(vertices)
        self.materials = Materials(*(np.array(v, dtype=np.float32) for v in (density, bending, stretch)))
        self.shell_faces = (np.concatenate(shell_faces) if shell_faces else np.zeros((0, 3))).astype(np.int64)
        self.shell_owner = np.array(shell_owner, dtype=np.int64)
        self.shell_firmness = np.array(shell_firmness, dtype=np.float32)
        self.rigid_index = (np.concatenate(rigid_index) if rigid_index else np.zeros(0)).astype(np.int64)
        self.rigid_owner = np.array(rigid_owner, dtype=np.int64)
        self.rigid_parts = len(rigid_index)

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
        return create_backend(name, self.rest_positions, self.triangles, self.tree, self.iterations,
                              self.materials)

    def _geometry_on(self, device):
        shell_faces = torch.as_tensor(self.shell_faces, device=device)
        shell_owner = torch.as_tensor(self.shell_owner, device=device)
        rest = torch.as_tensor(self.rest_positions, device=device)
        return DeviceGeometry(
            torch.as_tensor(self.triangles, device=device),
            torch.as_tensor(self.face_coupling, device=device),
            shell_faces, shell_owner,
            signed_volumes(rest, shell_faces, shell_owner, len(self.shell_firmness)),
            torch.as_tensor(self.shell_firmness, device=device),
            torch.as_tensor(self.rigid_index, device=device),
            torch.as_tensor(self.rigid_owner, device=device),
            rest[torch.as_tensor(self.rigid_index, device=device)],
            self.rigid_parts,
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
        if len(geometry.shell_firmness):
            accel.add_(self._stuffing_acceleration(backend, geometry))
        return accel

    @staticmethod
    def _stuffing_acceleration(backend: ClothBackend, geometry):
        """Push stuffed shells back toward their rest volume.

        Position-based rather than a pressure spring: each frame asks for the
        normal displacement that restores `firmness` of the volume error and
        cancels part of the current volume rate. That keeps it stable at 60 Hz
        for any firmness in [0, 1] and independent of the shell's mass.
        """
        x, faces, owner = backend.positions, geometry.shell_faces, geometry.shell_owner
        rest, firmness = geometry.shell_volume, geometry.shell_firmness
        tri = x[faces]
        # Area-weighted outward normals (½ cross, oriented by the rest volume's sign).
        face_normal = 0.5 * torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        face_normal.mul_(rest.sign()[owner, None])
        volume = signed_volumes(x, faces, owner, len(rest)) * rest.sign()
        rate = torch.zeros_like(rest).index_add_(
            0, owner, (face_normal * backend.velocity[faces].mean(dim=1)).sum(dim=1))
        area = torch.zeros_like(rest).index_add_(0, owner, face_normal.norm(dim=1))
        # Normal displacement this frame, spread evenly over the shell surface.
        shift = (firmness * (rest.abs() - volume) - STUFFING_DAMPING * FRAME_DT * rate) / area
        vertex_normal = torch.zeros_like(x).index_add_(
            0, faces.reshape(-1), face_normal.repeat_interleave(3, dim=0))
        direction = vertex_normal / vertex_normal.norm(dim=1, keepdim=True).clamp_min(1e-12)
        vertex_shift = torch.zeros(len(x), dtype=x.dtype, device=x.device)
        vertex_shift[faces.reshape(-1)] = shift[owner].repeat_interleave(3)
        # A constant acceleration over the solver substeps moves a vertex by
        # (n+1)/(2n)·a·dt² within the frame.
        reach = (SUBSTEPS + 1) / (2 * SUBSTEPS) * FRAME_DT**2
        accel = direction * (vertex_shift / reach)[:, None]
        return accel.mul_(STUFFING_MAX_ACCEL / accel.norm(dim=1, keepdim=True).clamp_min(STUFFING_MAX_ACCEL))

    @staticmethod
    def _make_rigid(backend: ClothBackend, geometry):
        """Snap rigid parts to the best-fit rigid motion of their vertices.

        Shape matching after each frame: fit a rotation to the current pose and
        a rigid velocity that keeps the part's linear and angular momentum, and
        overwrite the part's positions and velocities with them. Projecting
        removes only deformation, so it is stable and slightly dissipative. An
        acceleration toward the fit is not enough: the solver's own constraints
        fight it and a thin shaft still bends visibly.
        """
        index, owner, rest = geometry.rigid_index, geometry.rigid_owner, geometry.rigid_rest
        parts = geometry.rigid_parts
        positions, velocity = backend.positions, backend.velocity
        x, v, m = positions[index], velocity[index], backend.mass[index]

        def total(values):
            return torch.zeros((parts, *values.shape[1:]), dtype=values.dtype,
                               device=values.device).index_add_(0, owner, values)

        mass = total(m)
        center = total(m * x) / mass
        rest_center = total(m * rest) / mass
        r, q = x - center[owner], rest - rest_center[owner]
        u, _, vh = torch.linalg.svd(total(m[:, :, None] * r[:, :, None] * q[:, None, :]))
        flip = torch.ones_like(center)
        flip[:, 2] = torch.sign(torch.linalg.det(u @ vh))
        rotation = u @ (flip[:, :, None] * vh)
        offset = (rotation[owner] @ q[:, :, None]).squeeze(2)
        target = center[owner] + offset

        linear = total(m * v) / mass
        angular = total(m * torch.linalg.cross(r, v - linear[owner]))
        eye = torch.eye(3, dtype=x.dtype, device=x.device)
        inertia = total(m[:, :, None] * ((offset * offset).sum(dim=1)[:, None, None] * eye
                                         - offset[:, :, None] * offset[:, None, :]))
        inertia = inertia + 1e-4 * inertia.diagonal(dim1=1, dim2=2).sum(dim=1)[:, None, None] * eye
        omega = torch.linalg.solve(inertia, angular)

        # Lift a part whose fitted pose dips below the ground, instead of
        # clamping single vertices and bending it again.
        floor = torch.full_like(mass[:, 0], np.inf).scatter_reduce_(0, owner, target[:, 1], "amin")
        target[:, 1] += (-floor).clamp_min(0)[owner]
        positions[index] = target
        velocity[index] = linear[owner] + torch.linalg.cross(omega[owner], offset)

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
        if self.rigid_parts:
            self._make_rigid(self.backend, self.geometry)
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
