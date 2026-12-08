"""XPBD cloth adapter with stretch, bend, and contact constraints."""
import numpy as np
import torch
import warp as wp
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from physics import CLOTH_DENSITY, CONTACT_MARGIN, FRAME_DT, SUBSTEPS, warp_stream


@wp.kernel(enable_backward=False)
def _predict(
    x: wp.array[wp.vec3], velocity: wp.array[wp.vec3], acceleration: wp.array[wp.vec3],
    inverse_mass: wp.array[float], predicted: wp.array[wp.vec3], h: float,
):
    i = wp.tid()
    predicted[i] = x[i]
    if inverse_mass[i] > 0.0:
        wind_gravity = acceleration[i] + wp.vec3(0.0, -9.81, 0.0)
        predicted[i] += h * (velocity[i] * 0.998 + h * wind_gravity)


@wp.kernel(enable_backward=False)
def _distances(
    x: wp.array[wp.vec3], edges: wp.array[wp.vec2i],
    rest: wp.array[float], alpha: wp.array[float], inv_mass: wp.array[float],
    multipliers: wp.array[float], inverse_degree: wp.array[float], delta: wp.array[wp.vec3],
):
    i = wp.tid()
    edge = edges[i]
    a, b = edge[0], edge[1]
    d = x[a] - x[b]
    length = wp.length(d)
    wa, wb = inv_mass[a], inv_mass[b]
    if length > 1.0e-7 and wa + wb > 0.0:
        change = (-length + rest[i] - alpha[i] * multipliers[i]) / (wa + wb + alpha[i])
        multipliers[i] += change
        correction = d * (change / length)
        wp.atomic_add(delta, a, (wa * inverse_degree[a]) * correction)
        wp.atomic_add(delta, b, (-wb * inverse_degree[b]) * correction)


@wp.func
def _clamp_point(p: wp.vec3, low: wp.vec3, high: wp.vec3):
    return wp.vec3(wp.clamp(p[0], low[0], high[0]),
                   wp.clamp(p[1], low[1], high[1]),
                   wp.clamp(p[2], low[2], high[2]))


@wp.kernel(enable_backward=False)
def _project_body(
    x: wp.array[wp.vec3], previous: wp.array[wp.vec3], delta: wp.array[wp.vec3],
    inverse_mass: wp.array[float], pins: wp.array[wp.vec3], tree: wp.uint64,
    margin: float, half_width: float, ceiling: float,
):
    i = wp.tid()
    if inverse_mass[i] == 0.0:
        x[i] = pins[i]
        return

    p = x[i] + delta[i]
    low = wp.vec3(-half_width + margin, margin, -half_width + margin)
    high = wp.vec3(half_width - margin, ceiling - margin, half_width - margin)
    inside = _clamp_point(p, low, high)
    offset = inside - p
    depth = wp.length(offset)
    if depth > 0.0:
        normal = offset / depth
        slip = p - previous[i]
        slip = slip - normal * wp.dot(slip, normal)
        friction = wp.min(wp.length(slip), 0.55 * depth)
        p = _clamp_point(inside - wp.normalize(slip) * friction, low, high)

    hit = wp.mesh_query_point_sign_normal(tree, p, 0.8)
    if hit.result:
        closest = wp.mesh_eval_position(tree, hit.face, hit.u, hit.v)
        offset = p - closest
        distance = wp.length(offset)
        depth = margin - distance * hit.sign
        if depth > 0.0:
            normal = wp.mesh_eval_face_normal(tree, hit.face)
            if distance > 1.0e-7:
                normal = offset * (hit.sign / distance)
            slip = p - previous[i]
            slip = slip - normal * wp.dot(slip, normal)
            friction = wp.min(wp.length(slip), 0.25 * depth)
            p = closest + margin * normal - wp.normalize(slip) * friction
    x[i] = p


@wp.kernel(enable_backward=False)
def _separate_objects(
    grid: wp.uint64, x: wp.array[wp.vec3], inverse_mass: wp.array[float],
    owner: wp.array[int], delta: wp.array[wp.vec3], radius: float,
):
    i = wp.tid()
    p = x[i]
    correction = wp.vec3(0.0)
    count = int(0)
    weight = inverse_mass[i]
    if weight > 0.0:
        for j in wp.hash_grid_query(grid, p, radius):
            if owner[j] != owner[i]:
                diff = p - x[j]
                distance = wp.length(diff)
                if 1.0e-7 < distance and distance < radius:
                    share = weight / (weight + inverse_mass[j])
                    correction += diff * ((radius - distance) * share / distance)
                    count += 1
    delta[i] = correction / float(wp.max(count, 1))


@wp.kernel(enable_backward=False)
def _finish(
    current: wp.array[wp.vec3], predicted: wp.array[wp.vec3],
    velocity: wp.array[wp.vec3], h: float,
):
    i = wp.tid()
    velocity[i] = (predicted[i] - current[i]) / h
    current[i] = predicted[i]


def _cloth_constraints(positions, faces, h):
    triangles = positions[faces]
    area = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                   triangles[:, 2] - triangles[:, 0]), axis=1) * 0.5
    mass = np.zeros(len(positions), dtype=np.float32)
    np.add.at(mass, faces.ravel(), np.repeat(area * CLOTH_DENSITY / 3, 3))
    mass = mass.clip(min=1e-9)
    # Group directed triangle edges by their endpoints. An interior edge has
    # two opposite vertices, whose distance acts as the bending constraint.
    ends = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    opposite = np.concatenate([faces[:, 2], faces[:, 0], faces[:, 1]])
    ends.sort(axis=1)
    order = np.lexsort((ends[:, 1], ends[:, 0]))
    stretch, first, counts = np.unique(ends[order], return_index=True, return_counts=True, axis=0)
    hinges = first[counts == 2]
    bend = np.column_stack((opposite[order[hinges]], opposite[order[hinges + 1]]))
    edges = np.concatenate((stretch, bend)).astype(np.int32)
    rest = np.linalg.norm(positions[edges[:, 0]] - positions[edges[:, 1]], axis=1)
    alpha = np.concatenate((np.full(len(stretch), 4e-6), np.full(len(bend), 0.07))) / h**2
    degree = np.bincount(edges.ravel(), minlength=len(positions)).clip(min=1)
    graph = coo_matrix((np.ones(len(stretch)), stretch.T), shape=(len(positions), len(positions)))
    _, owner = connected_components(graph, directed=False)
    return mass, edges, rest, alpha.astype(np.float32), (1.0 / degree).astype(np.float32), owner


class XpbdBackend:
    """Position-based solver with compliant cloth constraints and Warp contacts."""

    def __init__(self, positions, faces, tree, arena, iterations):
        wp.init()
        self.arena = arena
        self.device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
        self.warp_device = wp.device_from_torch(self.device)
        self.h = FRAME_DT / SUBSTEPS
        self.iterations = iterations
        self.count = len(positions)

        def tensor(data):
            return torch.as_tensor(data, device=self.device)

        mass, edges, rest, alpha, inv_degree, owners = _cloth_constraints(positions, faces, self.h)
        self.mass = tensor(mass)[:, None]
        self.inverse_mass = tensor(1.0 / mass)
        self.rest = tensor(positions)
        self.positions = self.rest.clone()
        self.velocity = torch.zeros_like(self.positions)
        self.pins = torch.zeros_like(self.positions)
        self.previous_pins = []
        self.predict_positions = wp.zeros(self.count, dtype=wp.vec3, device=self.warp_device)
        self.corrections = wp.zeros_like(self.predict_positions)
        self.edges = wp.array(edges, dtype=wp.vec2i, device=self.warp_device)
        self.rest_lengths = wp.array(rest, dtype=float, device=self.warp_device)
        self.alpha = wp.array(alpha, dtype=float, device=self.warp_device)
        self.inverse_degree = wp.array(inv_degree, dtype=float, device=self.warp_device)
        self.owners = wp.array(owners, dtype=int, device=self.warp_device)
        self.multipliers = wp.zeros(len(edges), dtype=float, device=self.warp_device)
        self.grid = wp.HashGrid(64, 64, 64, device=self.warp_device)
        self.grid.reserve(self.count)
        self.tree = wp.Mesh(
            wp.array(np.array(tree.vertices, dtype=np.float32), dtype=wp.vec3, device=self.warp_device),
            wp.array(np.array(tree.faces, dtype=np.int32).ravel(), dtype=wp.int32, device=self.warp_device),
        )
        self.x_wp = wp.from_torch(self.positions, dtype=wp.vec3)
        self.v_wp = wp.from_torch(self.velocity, dtype=wp.vec3)
        self.pins_wp = wp.from_torch(self.pins, dtype=wp.vec3)
        self.inverse_mass_wp = wp.from_torch(self.inverse_mass)

    def reset(self):
        self.positions.copy_(self.rest)
        self.velocity.zero_()
        self.set_pins({})

    def restore_motion(self, positions, velocity):
        self.positions.copy_(positions)
        self.velocity.copy_(velocity)

    def set_pins(self, anchors):
        if self.previous_pins:
            self.inverse_mass[self.previous_pins] = 1.0 / self.mass[self.previous_pins, 0]
        self.previous_pins = list(anchors)
        if anchors:
            self.inverse_mass[self.previous_pins] = 0.0
            self.velocity[self.previous_pins] = 0.0
            self.pins[self.previous_pins] = torch.stack(list(anchors.values()))

    def step(self, acceleration):
        accel = wp.from_torch(acceleration, dtype=wp.vec3)
        predicted = self.predict_positions
        body = [predicted, self.x_wp, self.corrections, self.inverse_mass_wp, self.pins_wp,
                self.tree.id, CONTACT_MARGIN, self.arena.half_width, self.arena.ceiling]
        with wp.ScopedStream(warp_stream(self.device), sync_enter=False, sync_exit=False):
            for _ in range(SUBSTEPS):
                wp.launch(_predict, self.count, [self.x_wp, self.v_wp, accel, self.inverse_mass_wp,
                          predicted, self.h], device=self.warp_device)
                self.multipliers.zero_()
                for _ in range(self.iterations):
                    self.corrections.zero_()
                    wp.launch(_distances, len(self.edges), [predicted, self.edges, self.rest_lengths,
                              self.alpha, self.inverse_mass_wp, self.multipliers, self.inverse_degree,
                              self.corrections],
                              device=self.warp_device)
                    wp.launch(_project_body, self.count, body, device=self.warp_device)
                self.grid.build(predicted, 0.015)
                wp.launch(_separate_objects, self.count, [self.grid.id, predicted, self.inverse_mass_wp,
                          self.owners, self.corrections, 0.015], device=self.warp_device)
                wp.launch(_project_body, self.count, body, device=self.warp_device)
                wp.launch(_finish, self.count, [self.x_wp, predicted, self.v_wp, self.h],
                          device=self.warp_device)
