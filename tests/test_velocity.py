"""Splines with given velocities at their ends, for a ball that moves in a plane among others."""

from __future__ import annotations

import numpy as np
import pytest
from test_spline import LIMITS, RADIUS, random_world, sample, stop_and_go, world

import cspace_cuts as cc

LINE = np.array([[-1.0, 0.0], [-1.0, 1.2], [1.0, 1.2], [1.0, 0.1]])
FREE = [((0.0, -5.0), 0.1)]


def ends(B, h) -> tuple:
    """Position, velocity and acceleration at the two ends."""
    A, Z = B[:3], B[-3:]
    return tuple(((X[0] + 4 * X[1] + X[2]) / 6, (X[2] - X[0]) / (2 * h),
                  (X[0] - 2 * X[1] + X[2]) / h**2) for X in (A, Z))


def test_seeds_have_the_velocities():
    rng, scene, short = np.random.default_rng(0), world(FREE), 0
    for _ in range(50):
        v = rng.uniform(-2, 2, (2, 2)) * (rng.random((2, 1)) < 0.8)
        s = cc.build_c2_velocity_seed(scene, LINE, v[0], v[1], LIMITS)
        B, h = s["B"], s["h"]
        assert len(B) == s["N"] + 3 and s["N"] == 32
        assert sum(s["segments"]) + 2 * sum(x is not None for x in s["stubs"]) == s["N"]
        for (q, dq, ddq), corner, given in zip(ends(B, h), LINE[[0, -1]], v, strict=True):
            assert np.abs(q - corner).max() < 1e-14 and np.abs(dq - given).max() < 1e-12
            assert np.abs(ddq).max() < 1e-10
        _, dq, ddq = sample(B, h)
        assert np.abs(dq / LIMITS["v_max"]).max() < 1 + 1e-9
        assert np.abs(ddq / LIMITS["a_max"]).max() < 1 + 1e-9
        for e, stop in enumerate(s["stubs"]):
            if stop is not None:
                assert np.abs(stop - (LINE[-e] + (1 - 2 * e) * h * v[e])).max() < 1e-14
        short += sum(s["shortcuts"])
    assert short > 50


def test_a_seed_at_rest_stops_and_goes():
    s = cc.build_c2_velocity_seed(world(FREE), LINE, None, None, LIMITS, N=24)
    assert s["stubs"] == (None, None) and s["N"] == 24 and len(s["vertices"]) == 4
    # Equal shares of the control points are what `stop_and_go` gives.
    B, h = stop_and_go(LINE)
    if s["segments"] == [8, 8, 8]:
        assert np.array_equal(s["B"], B) and s["h"] == pytest.approx(h, rel=1e-15)
    assert not cc.certify_c2_bspline(world(FREE), s["B"])["verdict"].any()


def test_blocked_stubs():
    up = np.array([0.0, -2.0])
    with pytest.raises(cc.SeedStubCollision, match="start"):
        cc.build_c2_velocity_seed(world([((-1.0, -0.5), 0.2)]), LINE, up, None, LIMITS)
    with pytest.raises(cc.SeedStubCollision, match="goal.*position limits"):
        cc.build_c2_velocity_seed(world(FREE), LINE, None, up * 0.9,
                                  LIMITS | dict(q_max=np.array([2.0, 1.25]), a_max=np.full(2, 1.5)))
    assert issubclass(cc.SeedStubCollision, ValueError)
    with pytest.raises(ValueError, match="leg 0"):
        cc.build_c2_velocity_seed(world([((-1.0, 0.6), 0.1)]), LINE, None, None, LIMITS)
    with pytest.raises(ValueError, match="v_max"):
        cc.build_c2_velocity_seed(world(FREE), LINE, 2 * up, None, LIMITS)


def test_answers_have_the_velocities():
    rng, exits, secants = np.random.default_rng(3), [], 0
    while len(exits) < 40:
        scene, balls = random_world(rng)
        scene.set_world_padding(0.02)
        v = rng.uniform(-1.9, 1.9, (2, 2)) * (rng.random((2, 1)) < 0.8)
        try:
            s = cc.build_c2_velocity_seed(scene, LINE, v[0], v[1], LIMITS, N=24)
        except ValueError:
            continue
        r, again = (cc.solve_c2_bspline(scene, s["B"], s["h"], LIMITS, max_solves=100, threads=t,
                                        trace=t == 1, v_start=v[0], v_goal=v[1]) for t in (1, 4))
        B, h = np.asarray(r["B_final"]), r["h"]
        assert np.array_equal(B, again["B_final"]) and r["solves"] == again["solves"]
        assert r["boundary"] == "prescribed"
        for (q, dq, ddq), corner, given in zip(ends(B, h), LINE[[0, -1]], v, strict=True):
            size = max(1.0, np.linalg.norm(given))
            assert np.abs(q - corner).max() < 1e-12 and np.abs(ddq).max() < 1e-9
            assert np.linalg.norm(dq - given) / size < 1.0001e-4
            assert np.linalg.norm(dq - given) / size <= r["boundary_velocity_error"] + 1e-12
        q, dq, ddq = sample(B, h)
        clearance = min((np.linalg.norm(q - c, axis=1) - R).min() for c, R in balls) - RADIUS
        assert clearance > 0.02
        assert np.abs(dq / LIMITS["v_max"]).max() < 1 + 1e-7
        assert np.abs(ddq / LIMITS["a_max"]).max() < 1 + 1e-7
        assert r["T_final"] <= s["N"] * s["h"] * (1 + 1e-12) and r["J_rise_max"] <= 1e-6
        assert sum(x["leomanni"] for x in r["trace"]) == r["leomanni_solves"]
        assert all(len(x["verdict"]) == 0 for x in r["trace"] if x["leomanni"])
        if not v.any():
            assert r["leomanni_solves"] == 0 and all(x["secant"] is None for x in r["trace"])
        secants += r["leomanni_solves"]
        exits.append(r["exit_reason"])
    assert sum(e.startswith("converged") for e in exits) >= 38 and secants > 20


def test_rest_without_acceleration_is_slower_than_with():
    s = cc.build_c2_velocity_seed(world(FREE), LINE, None, None, LIMITS)
    free = cc.solve_c2_bspline(world(FREE), s["B"], s["h"], LIMITS)
    rest = cc.solve_c2_bspline(world(FREE), s["B"], s["h"], LIMITS, v_start=np.zeros(2))
    assert (free["boundary"], rest["boundary"]) == ("free", "prescribed")
    assert rest["leomanni_solves"] == 0 and rest["boundary_velocity_error"] == 0
    assert free["T_final"] < rest["T_final"] < 1.2 * free["T_final"]


def test_bad_input_is_refused():
    scene = world(FREE)
    s = cc.build_c2_velocity_seed(scene, LINE, [0.5, 0.5], None, LIMITS)
    solve = cc.solve_c2_bspline
    for v in (None, [0.5, 0.4], [2.5, 0.0], [np.nan, 0.0], [0.5]):
        with pytest.raises(ValueError):
            solve(scene, s["B"], s["h"], LIMITS, v_start=v, v_goal=np.zeros(2))
    rows = (np.zeros(0, int), np.zeros((0, 4, 2)), np.zeros(0), np.zeros(0))
    problem = (LINE[0], LINE[-1], 8, LIMITS, 0.2, 1.0, rows)
    assert cc.solve_c2_socp(*problem, v_start=[1.0, 0.0], secant=(0.01, 0.04, 1.0))["status"] == "solved"
    for bad in ((0.04, 0.01, 1.0), (-1.0, 0.04, 1.0), (0.01, 0.04, np.nan)):
        with pytest.raises(ValueError, match="secant"):
            cc.solve_c2_socp(*problem, v_start=[1.0, 0.0], secant=bad)
