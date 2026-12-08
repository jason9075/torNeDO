"""Verify ground placement, a fixed storm, branch snags, pause, and reset."""
import argparse

import numpy as np

from physics import ARENA, BACKENDS, FRAME_DT, create_backend
from tornado import Tornado
from tree import collision_meshes


def check_snags(sim):
    assert np.isfinite(sim.positions()).all()
    caught = {placement.kind for i, (_, placement, _) in enumerate(sim.objects) if sim.status[i] == 2}
    assert {"Plastic bag", "Raincoat"} <= caught, f"Missing expected catches: {caught}"
    for vertex, target in sim.anchors.values():
        np.testing.assert_array_equal(sim.positions()[vertex], target.cpu().numpy())


def check_arena(positions):
    assert np.isfinite(positions).all()
    assert np.abs(positions[:, [0, 2]]).max() <= ARENA.half_width + 0.02, "Cloth crossed a side wall"
    assert positions[:, 1].min() >= -0.02, "Cloth crossed the floor"
    assert positions[:, 1].max() <= ARENA.ceiling + 0.02, "Cloth crossed the ceiling"


def check_wall_contacts(backend):
    # A separate cloth patch pushes against each boundary without piling the
    # full scene into one corner and exercising unrelated cloth contacts.
    directions = np.array([[1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1], [0, 1, 0]], np.float32)
    positions = []
    faces = []
    for i, normal in enumerate(directions):
        height = ARENA.ceiling if normal[1] else ARENA.half_width
        origin = normal * (height - 0.12)
        if not normal[1]:
            origin[1] = 2
        tangent = np.cross(normal, [1, 0, 0] if normal[1] else [0, 1, 0]) * 0.06
        bitangent = np.cross(normal, tangent)
        positions.extend([origin - tangent - bitangent, origin + tangent - bitangent,
                          origin + tangent + bitangent, origin - tangent + bitangent])
        faces.extend(np.array([[0, 1, 2], [0, 2, 3]]) + i * 4)
    tree, _ = collision_meshes()
    solver = create_backend(backend, np.array(positions, dtype=np.float32), np.array(faces), tree, 4)
    acceleration = solver.positions.new_tensor(np.repeat(directions * 45, 4, axis=0))
    for _ in range(48):
        solver.step(acceleration)
        check_arena(solver.positions.cpu().numpy())
    closest = solver.positions.cpu().numpy().reshape(-1, 4, 3)
    outward = (closest * directions[:, None]).sum(axis=2).max(axis=1)
    assert np.all(outward > np.array([ARENA.half_width] * 4 + [ARENA.ceiling]) - 0.15)


def check_live_switch():
    sim = Tornado("xpbd")
    sim.warm_up()
    for _ in range(180):
        sim.step(True, 0.9)
    assert sim.anchors, "The handoff fixture must have a snagged item"
    for target in ("nedo", "xpbd"):
        positions = sim.positions().copy()
        velocity = sim.backend.velocity.cpu().numpy().copy()
        frames = sim.frames
        status = sim.status.copy()
        pins = {item: (vertex, point.cpu().numpy().copy()) for item, (vertex, point) in sim.anchors.items()}
        assert np.any(velocity), "The handoff fixture must include moving cloth"

        sim.switch_backend(target, 0.9)
        assert sim.backend_name == target
        assert sim.frames == frames
        np.testing.assert_array_equal(sim.positions(), positions)
        np.testing.assert_array_equal(sim.backend.velocity.cpu().numpy(), velocity)
        np.testing.assert_array_equal(sim.status, status)
        assert sim.anchors.keys() == pins.keys()
        for item, (vertex, point) in sim.anchors.items():
            assert vertex == pins[item][0]
            np.testing.assert_array_equal(point.cpu().numpy(), pins[item][1])

        t, _, _ = sim.step(False, 0.9)
        assert t == frames * FRAME_DT
        np.testing.assert_array_equal(sim.positions(), positions)
        sim.step(True, 0.9)
        assert sim.frames == frames + 1
        check_arena(sim.positions())
        for vertex, target_position in sim.anchors.values():
            np.testing.assert_array_equal(sim.positions()[vertex], target_position.cpu().numpy())
    print("Passed: two-way live solver switch preserved motion, pins, and the storm clock.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=(*BACKENDS, "switch"), default="nedo")
    args = parser.parse_args()
    if args.backend == "switch":
        check_live_switch()
        return
    sim = Tornado(args.backend)
    sim.warm_up()
    grounded = sim.positions().copy()
    assert np.all(sim.status == 1), "Every object should already be present"
    for span, _, _ in sim.objects:
        np.testing.assert_allclose(grounded[span, 1].min(), 0.006, atol=1e-6)

    for _ in range(600):
        _, center, _ = sim.step(True, 1.0)
        np.testing.assert_array_equal(center, [0.0, 0.0, 0.0])
        check_arena(sim.positions())
    for span, placement, _ in sim.objects:
        rise = sim.positions()[span, 1].mean() - grounded[span, 1].mean()
        assert rise > 0.7, f"{placement.kind} was not lifted: {rise:.2f} m"
    check_snags(sim)

    paused = sim.positions().copy()
    t, _, strength = sim.step(False, 1.0)
    assert t == 10.0
    assert strength == 1.0
    np.testing.assert_array_equal(sim.positions(), paused)

    sim.reset()
    assert np.all(sim.status == 1)
    assert not sim.anchors
    assert sim.step(False, 1.0)[0] == 0.0
    np.testing.assert_array_equal(sim.positions(), grounded)
    for _ in range(300):
        sim.step(True, 1.0)
    check_snags(sim)
    print(f"Scene passed ({args.backend}). Checking all four walls and the ceiling.", flush=True)
    del sim
    check_wall_contacts(args.backend)
    print(f"Passed ({args.backend}): fixed vortex, lift, snags, pause, reset, and arena containment.")


if __name__ == "__main__":
    main()
