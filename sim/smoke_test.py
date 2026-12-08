"""Verify ground placement, a fixed storm, free cloth motion, pause, and reset."""
import argparse

import numpy as np
import torch
from trimesh.proximity import closest_point_naive

from physics import ARENA, BACKENDS, CONTACT_MARGIN, FRAME_DT, create_backend
from tornado import STORM_CENTER, WIND_SAMPLES, Tornado, WindSettings, air_velocity
from tree import collision_mesh


def check_arena(positions):
    assert np.isfinite(positions).all()
    assert np.abs(positions[:, [0, 2]]).max() <= ARENA.half_width + 0.02, "Cloth crossed a side wall"
    assert positions[:, 1].min() >= -0.02, "Cloth crossed the floor"
    assert positions[:, 1].max() <= ARENA.ceiling + 0.02, "Cloth crossed the ceiling"


def check_wind_controls():
    t = 3.0
    for calm in (WindSettings(strength=0.0), WindSettings(circulation=0.0, inflow=0.0, updraft=0.0)):
        strength = calm.effective_strength(1.0)
        assert strength == 0.0
        assert torch.count_nonzero(air_velocity(WIND_SAMPLES, t, STORM_CENTER, strength, calm)) == 0

    probe = torch.tensor([[1.0, 1.0, 0.0]])
    circulation = WindSettings(inflow=0.0, updraft=0.0)
    inflow = WindSettings(circulation=0.0, updraft=0.0)
    updraft = WindSettings(circulation=0.0, inflow=0.0, gusts=0.0)
    x, y, z = air_velocity(probe, t, STORM_CENTER, 1.0, circulation)[0]
    assert x == y == 0.0 and z < 0.0
    x, y, z = air_velocity(probe, t, STORM_CENTER, 1.0, inflow)[0]
    assert y == z == 0.0 and x < 0.0
    steady = air_velocity(probe, t, STORM_CENTER, 1.0, updraft)
    x, y, z = steady[0]
    assert x == z == 0.0 and y > 0.0
    torch.testing.assert_close(air_velocity(probe, t + 0.5, STORM_CENTER, 1.0, updraft), steady)
    gusty = WindSettings(circulation=0.0, inflow=0.0)
    assert not torch.equal(air_velocity(probe, t, STORM_CENTER, 1.0, gusty), steady)


def check_storm_lift(sim, grounded, frames):
    ground_heights = np.array([grounded[span, 1].mean() for span, _, _ in sim.objects])
    peak_heights = ground_heights.copy()
    for _ in range(frames):
        _, center, _ = sim.step(True)
        np.testing.assert_array_equal(center, [0.0, 0.0, 0.0])
        positions = sim.positions()
        check_arena(positions)
        heights = [positions[span, 1].mean() for span, _, _ in sim.objects]
        np.maximum(peak_heights, heights, out=peak_heights)
    for (_, placement, _), rise in zip(sim.objects, peak_heights - ground_heights):
        assert rise > 0.7, f"{placement.kind} was not lifted: {rise:.2f} m"


def check_calm_motion(sim, airborne):
    calm = WindSettings(strength=0.0)
    frames = sim.frames
    assert sim.step(False, calm)[2] == 0.0
    np.testing.assert_array_equal(sim.positions(), airborne)

    # A vertex supported by the tree or arena can legitimately stay still.
    # Elevated vertices in open air should continue moving after the wind stops.
    interior = np.abs(airborne[:, [0, 2]]).max(axis=1) < ARENA.half_width - 0.03
    suspended = interior & (airborne[:, 1] > 1.75) & (airborne[:, 1] < ARENA.ceiling - 0.03)
    assert np.any(suspended), "The calm-motion fixture needs airborne cloth"
    for _ in range(60):
        _, _, strength = sim.step(True, calm)
        assert strength == 0.0
        positions = sim.positions()
        check_arena(positions)
        suspended &= np.all(positions == airborne, axis=1)
    assert sim.frames == frames + 60
    if np.any(suspended):
        _, distances, _ = closest_point_naive(sim.tree, airborne[suspended])
        assert np.all(distances <= 2 * CONTACT_MARGIN), "Cloth stayed fixed in open air"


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
    tree = collision_mesh()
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
        sim.step(True, WindSettings(strength=0.9))
    for target, wind in (("nedo", WindSettings(strength=0.0)),
                         ("xpbd", WindSettings(strength=0.9, inflow=0.7))):
        positions = sim.positions().copy()
        velocity = sim.backend.velocity.cpu().numpy().copy()
        frames = sim.frames
        assert np.any(velocity), "The handoff fixture must include moving cloth"

        sim.switch_backend(target, wind)
        assert sim.backend_name == target
        assert sim.frames == frames
        np.testing.assert_array_equal(sim.positions(), positions)
        np.testing.assert_array_equal(sim.backend.velocity.cpu().numpy(), velocity)

        t, _, strength = sim.step(False, wind)
        assert t == frames * FRAME_DT
        assert strength == wind.strength
        np.testing.assert_array_equal(sim.positions(), positions)
        sim.step(True, wind)
        assert sim.frames == frames + 1
        check_arena(sim.positions())
    print("Passed: two-way live solver switch preserved motion and the storm clock.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=(*BACKENDS, "switch"), default="nedo")
    args = parser.parse_args()
    if args.backend == "switch":
        check_live_switch()
        return
    check_wind_controls()
    sim = Tornado(args.backend)
    sim.warm_up()
    grounded = sim.positions().copy()
    for span, _, _ in sim.objects:
        np.testing.assert_allclose(grounded[span, 1].min(), 0.006, atol=1e-6)

    check_storm_lift(sim, grounded, 600)

    paused = sim.positions().copy()
    t, _, strength = sim.step(False)
    assert t == 10.0
    assert strength == 1.0
    np.testing.assert_array_equal(sim.positions(), paused)
    check_calm_motion(sim, paused)

    sim.reset()
    assert sim.step(False)[0] == 0.0
    np.testing.assert_array_equal(sim.positions(), grounded)
    check_storm_lift(sim, grounded, 300)
    print(f"Scene passed ({args.backend}). Checking all four walls and the ceiling.", flush=True)
    del sim
    check_wall_contacts(args.backend)
    print(f"Passed ({args.backend}): wind controls, lift, free motion, pause, reset, and arena containment.")


if __name__ == "__main__":
    main()
