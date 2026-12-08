"""NeDO external-acceleration adapter from nedo-physics."""
import math
import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import trimesh
import warp as wp

from physics import CLOTH_DENSITY, CONTACT_MARGIN, FRAME_DT, SUBSTEPS

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_NEDO = ROOT / "nedo" if (ROOT / "nedo").is_dir() else ROOT.parent / "nedo-physics" / "nedo"
NEDO = Path(os.environ.get("NEDO_ROOT", DEFAULT_NEDO)).expanduser().resolve()
sys.path.insert(0, str(NEDO))
CONFIG = NEDO / "config.yaml"
CHECKPOINT = NEDO / "checkpoints" / "2026-12-05.pt"

from nedo.config import inference_weights, load_checkpoint, load_config, resolve_device  # noqa: E402
from nedo.model import ModelBuilder  # noqa: E402
from nedo.nn.network import LearnedOptimizer  # noqa: E402
from nedo.state import Control, State  # noqa: E402
from nedo.solver import solver as solver_module  # noqa: E402
from nedo.solver.solver import Solver  # noqa: E402
from nedo.warp_utils import warp_stream  # noqa: E402


@wp.kernel(enable_backward=False)
def _predict_with_force(
    positions: wp.array[wp.vec3],
    velocity: wp.array[wp.vec3],
    previous_velocity: wp.array[wp.vec3],
    accel: wp.array[wp.vec3],
    vel_scale: float,
    dt: float,
    gravity_step: float,
    mode: int,
    inertial: wp.array[wp.vec3],
    target: wp.array[wp.vec3],
):
    i = wp.tid()
    v = velocity[i]
    inert = positions[i] + vel_scale * v + (dt * dt) * accel[i]
    inertial[i] = inert
    if mode == 0 or gravity_step == 0.0:
        target[i] = inert
    elif mode == 2:
        target[i] = wp.vec3(inert[0], inert[1] - gravity_step, inert[2])
    else:
        dy = wp.clamp((previous_velocity[i][1] - v[1]) * dt, 0.0, gravity_step)
        target[i] = wp.vec3(inert[0], inert[1] - dy, inert[2])


class WindSolver(Solver):
    """Solver whose inertial prediction includes a per-vertex external acceleration buffer."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.external_accel = torch.zeros_like(self.model.rest)

    def predict(self, state, control, *, inertial_out=None, target_out=None):
        dt = self.model.config.dt
        damping = math.exp(-self.model.config.damping_rate * dt) if self.model.config.damping_rate else 1.0
        mode = solver_module._INIT_MODES[self.config.initialization]
        gravity_step = self.model.config.gravity * (dt * dt)
        if inertial_out is None:
            inertial_out = torch.empty_like(state.positions)
        if target_out is None:
            target_out = inertial_out if (mode == 0 or gravity_step == 0.0) else torch.empty_like(state.positions)
        prev_vel = state.velocity if state.previous_velocity is None else state.previous_velocity
        with wp.ScopedStream(warp_stream(state.positions.device), sync_enter=False, sync_exit=False):
            self._launcher.launch(
                _predict_with_force,
                len(state.positions),
                [
                    (state.positions, wp.vec3),
                    (state.velocity, wp.vec3),
                    (prev_vel, wp.vec3),
                    (self.external_accel, wp.vec3),
                    float(dt * damping),
                    float(dt),
                    float(gravity_step),
                    int(mode),
                    (inertial_out, wp.vec3),
                    (target_out, wp.vec3),
                ],
            )
        if self.has_pins:
            inertial_out[self.pin_indices] = control.pin_targets
            if target_out is not inertial_out:
                target_out[self.pin_indices] = control.pin_targets
        return inertial_out, target_out



def _arena_bodies(arena):
    """Closed slabs whose inner surfaces are the floor, walls, and ceiling."""
    thickness = 0.6
    side = 2 * (arena.half_width + thickness)
    height = arena.ceiling
    walls = [
        ([side, thickness, side], [0, -thickness / 2, 0]),
        ([side, thickness, side], [0, height + thickness / 2, 0]),
    ]
    for sign in (-1, 1):
        offset = sign * (arena.half_width + thickness / 2)
        walls.append(([thickness, height, side], [offset, height / 2, 0]))
        walls.append(([side, height, thickness], [0, height / 2, offset]))
    for extents, center in walls:
        slab = trimesh.creation.box(extents=extents)
        slab.apply_translation(center)
        vertices, faces = trimesh.remesh.subdivide_to_size(slab.vertices, slab.faces, max_edge=2.0)
        yield trimesh.Trimesh(vertices, faces)


class NedoBackend:
    """Run NeDO's learned cloth solver with a mutable external acceleration field."""

    def __init__(self, positions, faces, tree, arena, iterations):
        self.device = resolve_device()
        config = load_config(CONFIG)
        material = replace(config.material, density=CLOTH_DENSITY, tri_ke=10, tri_ka=20,
                           edge_ke=5e-5, friction=0.55, cloth_friction=0.3)
        physics = replace(config.physics, dt=FRAME_DT / SUBSTEPS, body_contact_radius=CONTACT_MARGIN)
        solver_config = replace(config.solver, iterations=iterations,
                                graph_pair_reserve=(1 << 17, 1 << 17), query_radius=0.032)
        self.rest = torch.as_tensor(positions, device=self.device)
        width = arena.half_width
        self.lower = self.rest.new_tensor([-width, 0.0, -width])
        self.upper = self.rest.new_tensor([width, arena.ceiling, width])
        indices = torch.as_tensor(faces, device=self.device)
        model = ModelBuilder(self.rest, indices).build(material, physics,
                                                       filter_rings=solver_config.filter_rings)
        self.mass = model.vertex_mass.clamp_min(1e-9)[:, None]
        weights = inference_weights(load_checkpoint(CHECKPOINT))
        network = LearnedOptimizer(**weights["config"]["network"]).to(self.device).eval()
        network.load_state_dict(weights["network"])

        body = trimesh.util.concatenate([tree, *_arena_bodies(arena)])
        self.body_points = torch.as_tensor(np.array(body.vertices, dtype=np.float32), device=self.device)
        body_faces = torch.as_tensor(np.array(body.faces), device=self.device)
        self.solver = WindSolver(model, network, body_faces, config=solver_config)
        self.controls = [Control(self.body_points, self.body_points)] * SUBSTEPS
        self.reset()

    @property
    def positions(self):
        return self.state.positions

    @property
    def velocity(self):
        return self.state.velocity

    def reset(self):
        self.state = State(self.rest.clone(), torch.zeros_like(self.rest))
        if self.solver.has_pins:
            self.set_pins({})
        else:
            self._invalidate_contacts()
        self.solver.external_accel.zero_()

    def restore_motion(self, positions, velocity):
        # Rebuild the learned history and contacts for the incoming pose.
        self.state = State(positions.to(self.device, copy=True), velocity.to(self.device, copy=True))
        self._invalidate_contacts()
        self.solver.external_accel.zero_()

    def _invalidate_contacts(self):
        self.state.collision_snapshot = None
        graph = self.solver.iteration_graph
        if graph is not None:
            graph.resident = None
            graph.snapshot_source = None

    def set_pins(self, anchors):
        indices = torch.tensor(list(anchors), device=self.device, dtype=torch.int64)
        self.solver.model.pinned.zero_()
        self.solver.model.pinned[indices] = True
        self.solver.pin_indices = indices
        self.solver.has_pins = bool(anchors)
        self.state.velocity[indices] = 0.0
        targets = torch.stack(list(anchors.values())) if anchors else None
        self.controls = [Control(self.body_points, self.body_points, pin_targets=targets)] * SUBSTEPS
        # The captured graph owns the pin index buffers.
        self.solver.iteration_graph = None
        self._invalidate_contacts()

    def step(self, acceleration):
        self.solver.external_accel.copy_(acceleration)
        self.solver.step_many(self.state, self.controls)

        # NeDO's soft body contact can permit small penetrations or tunneling
        # during gusts. Project escaped coordinates to the interior as a backstop.
        x = self.state.positions
        escaped = ((x < self.lower) | (x > self.upper)) & x.isfinite()
        if bool(escaped.any()):
            x.copy_(torch.where(escaped, x.clamp(self.lower, self.upper), x))
            self.state.velocity.masked_fill_(escaped, 0.0)
            self.state.previous_velocity.masked_fill_(escaped, 0.0)
            self.state.history.last_gradient.masked_fill_(escaped, 0.0)
            self.state.history.last_update.masked_fill_(escaped, 0.0)
            self._invalidate_contacts()
