"""The spline planner on a ball that moves in a plane among others."""

from __future__ import annotations

import json

import numpy as np
import pytest
from test_padding import ball, pose, slider

import cspace_cuts as cc

RADIUS = 0.05
LIMITS = dict(q_min=np.full(2, -2.0), q_max=np.full(2, 2.0), v_max=np.full(2, 2.0),
              a_max=np.full(2, 6.0))


def world(balls) -> cc.Scene:
    bodies = [slider("x", -1, (1, 0, 0), 0), slider("y", 0, (0, 1, 0), 1, ball(RADIUS))]
    objects = [dict(name=f"o{i}", X_WO=pose((*c, 0.0)), shapes=ball(r))
               for i, (c, r) in enumerate(balls)]
    return cc.Scene(json.dumps(dict(version=1, n=2, bodies=bodies, body_pairs=[],
                                    objects=objects)))


def stop_and_go(corners, inner: int = 5) -> tuple[np.ndarray, float]:
    """A spline that runs along the corners and stops at each, and its shortest timestep."""
    V = np.asarray(corners, float)
    B = [V[0]] * 3
    for a, b in zip(V[:-1], V[1:], strict=True):
        B += [a + i / (inner + 1) * (b - a) for i in range(1, inner + 1)] + [b] * 3
    B = np.array(B)
    speed = np.abs(np.diff(B[1:-1], axis=0)) / LIMITS["v_max"]
    bend = np.abs(np.diff(B, 2, axis=0)) / LIMITS["a_max"]
    return B, max(speed.max(), np.sqrt(bend.max()))


def sample(B, h, per_segment=100):
    """Position, velocity and acceleration."""
    M = np.array([[1, 4, 1, 0], [-3, 0, 3, 0], [3, -6, 3, 0], [-1, 3, -3, 1]]) / 6
    u = np.linspace(0, 1, per_segment)[:, None]
    P = [np.hstack([u**0, u, u**2, u**3]), np.hstack([0 * u, u**0, 2 * u, 3 * u**2]) / h,
         np.hstack([0 * u, 0 * u, 2 * u**0, 6 * u]) / h**2]
    return [np.vstack([p @ M @ B[k:k + 4] for k in range(len(B) - 3)]) for p in P]


def random_world(rng) -> tuple:
    balls = [(rng.uniform([-0.6, -0.3], [0.6, 0.5]), rng.uniform(0.05, 0.3)) for _ in range(3)]
    return world(balls), balls


def test_answers_are_free_and_within_the_limits():
    rng, exits, shorter = np.random.default_rng(0), [], 0
    B0, h0 = stop_and_go([[-1, 0], [-1, 1.2], [1, 1.2], [1, 0.1]])
    for _ in range(25):
        scene, balls = random_world(rng)
        scene.set_world_padding(0.02)
        if cc.certify_c2_bspline(scene, B0)["verdict"].any():
            continue
        r, again = (cc.solve_c2_bspline(scene, B0, h0, LIMITS, max_solves=100, threads=t, trace=t == 1)
                    for t in (1, 4))
        assert np.array_equal(r["B_final"], again["B_final"]) and r["solves"] == again["solves"]
        assert len(r["trace"]) == r["solves"] and r["J_rise_max"] <= 1e-6
        q, dq, ddq = sample(np.asarray(r["B_final"]), r["h"])
        clearance = min((np.linalg.norm(q - c, axis=1) - R).min() for c, R in balls) - RADIUS
        assert clearance > 0.02
        assert np.abs(dq / LIMITS["v_max"]).max() < 1 + 1e-7
        assert np.abs(ddq / LIMITS["a_max"]).max() < 1 + 1e-7
        assert np.abs(q[0] - [-1, 0]).max() < 1e-12 and np.abs(q[-1] - [1, 0.1]).max() < 1e-12
        assert np.abs(dq[[0, -1]]).max() < 1e-12
        exits.append(r["exit_reason"])
        shorter += r["T_final"] < 0.8 * (len(B0) - 3) * h0
    assert len(exits) >= 15 and sum(e.startswith("converged") for e in exits) >= len(exits) - 2
    assert shorter >= len(exits) - 2


def test_cuts_keep_the_incumbent():
    rng, hits = np.random.default_rng(1), 0
    B0, _ = stop_and_go([[-1, 0], [-1, 1.2], [1, 1.2], [1, 0.1]])
    line = np.linspace([-1.0, 0.0], [1.0, 0.1], len(B0))
    for _ in range(40):
        scene, _ = random_world(rng)
        cand = line + rng.uniform(0, 0.5) * (B0 - line)
        if cc.certify_c2_bspline(scene, B0)["verdict"].any():
            continue
        out = cc.build_c2_cuts(scene, B0, cand)
        k, C, d, eps = out["rows"]
        for i in range(len(k)):
            B = np.vstack([B0, np.zeros((4, 2))])[k[i]:k[i] + 4]
            assert np.sum(C[i] * B) + d[i] <= -eps[i] + 1e-7
        hits += len(out["hits"])
    assert hits > 20


def test_bad_input_is_refused():
    B0, h0 = stop_and_go([[-1, 0], [-1, 1.2], [1, 1.2], [1, 0.1]])
    blocked, empty = world([((0.0, 1.2), 0.1)]), world([((0.0, -5.0), 0.1)])
    with pytest.raises(ValueError, match="free"):
        cc.solve_c2_bspline(blocked, B0, h0, LIMITS)
    for args in ((B0[:5], h0, LIMITS), (B0, -1.0, LIMITS), (B0 * np.nan, h0, LIMITS),
                 (B0, h0, LIMITS | dict(v_max=np.zeros(2)))):
        with pytest.raises(ValueError):
            cc.solve_c2_bspline(empty, *args)
