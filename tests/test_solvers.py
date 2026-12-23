"""The spline optimizer's solvers against each other: Clarabel with the time ladder as a cone, Clarabel
and the active set method with it held by tangents, and coarse solves."""

from __future__ import annotations

import numpy as np
import pytest
from test_spline import LIMITS, random_world, stop_and_go

import cspace_cuts as cc

SOLVERS = ("clarabel-socp", "clarabel-qp", "active-set")
CORNERS = [[-1, 0], [-1, 1.2], [1, 1.2], [1, 0.1]]
REST = np.zeros(2)


def path_energy(B) -> float:
    """The optimizer's own: without the steps that the ends fix."""
    return float((np.diff(B, axis=0)[2:-2] ** 2).sum())


def duration(r, N) -> float:
    return N * max(r["t1"], np.sqrt(r["t2"]))


def optimizers(B0, h0, solvers=SOLVERS) -> list:
    N = len(B0) - 3
    return [cc.C2Optimizer(CORNERS[0], CORNERS[-1], N, LIMITS, h0, path_energy(B0), REST, REST,
                           solver=s) for s in solvers]


def recorded(rng, count: int, inner: int = 5):
    """Row sets of whole runs, in order."""
    B0, h0 = stop_and_go(CORNERS, inner)
    runs = 0
    while runs < count:
        scene, _ = random_world(rng)
        if cc.certify_c2_bspline(scene, B0)["verdict"].any():
            continue
        r = cc.solve_c2_bspline(scene, B0, h0, LIMITS, max_solves=60, threads=1, trace=True,
                                v_start=REST, v_goal=REST)
        runs += 1
        yield B0, h0, r


def test_solvers_agree_on_every_solve_of_a_run():
    """Warm from one solve to the next, cold, and by Clarabel: the same duration and objective."""
    solves = work_warm = work_cold = 0
    for B0, h0, r in recorded(np.random.default_rng(0), 12):
        N = len(B0) - 3
        cone, tangents, warm = optimizers(B0, h0)
        for step in r["trace"]:
            (cold,) = optimizers(B0, h0, ["active-set"])
            a, b, c, d = (o.solve(step["rows"]) for o in (cone, tangents, warm, cold))
            assert {x["status"] for x in (a, b, c, d)} == {"solved"}
            for x in (b, c, d):
                assert abs(duration(x, N) / duration(a, N) - 1) < 1e-6
                assert abs(x["J"] - a["J"]) < 1e-6 and x["violation"] < 2e-8
                assert x["t1"] ** 2 <= x["t2"] * (1 + 1e-12)
            assert c["fallbacks"] == d["fallbacks"] == 0
            work_warm += c["iterations"]
            work_cold += d["iterations"]
            solves += 1
    assert solves > 40 and work_warm < 0.7 * work_cold


@pytest.mark.parametrize("ends", [None, (REST, REST), (np.array([0.4, 0.8]), np.array([0.0, -0.5]))])
def test_solvers_agree_whatever_the_ends(ends):
    """Free end acceleration, at rest, and moving."""
    v = (None, None) if ends is None else ends
    B0, h0 = stop_and_go(CORNERS)
    N, rng = len(B0) - 3, np.random.default_rng(1)
    for _ in range(20):
        # A wall across the way, on a few segments.
        a = rng.normal(size=2)
        a /= np.linalg.norm(a)
        k = np.sort(rng.integers(4, N - 7, 4))
        rows = (k, np.einsum("j,n->jn", [1 / 6, 4 / 6, 1 / 6, 0], a)[None].repeat(4, axis=0),
                np.full(4, -max(a @ CORNERS[0], a @ CORNERS[-1]) + rng.uniform(-0.3, 0.1)),
                np.full(4, 1e-4))
        out = [cc.solve_c2_socp(CORNERS[0], CORNERS[-1], N, LIMITS, h0, path_energy(B0), rows, *v,
                                solver=s) for s in SOLVERS]
        assert len({r["status"] for r in out}) == 1
        if out[0]["status"] == "solved":
            T = [duration(r, N) for r in out]
            assert max(T) / min(T) - 1 < 1e-6


def test_what_cannot_be_met_is_left_to_clarabel():
    B0, h0 = stop_and_go(CORNERS)
    a = np.array([0.0, 1.0])
    C = np.einsum("j,n->jn", [1 / 6, 4 / 6, 1 / 6, 0], a)
    rows = (np.array([6, 6]), np.array([C, -C]), np.array([0.5, 0.5]), np.zeros(2))
    r = cc.solve_c2_socp(CORNERS[0], CORNERS[-1], len(B0) - 3, LIMITS, h0, path_energy(B0), rows,
                         REST, REST, solver="active-set")
    assert r["status"] == "primal_infeasible" and r["fallbacks"] == 1 and r["B"] is None
    # And the next solve starts again.
    (o,) = optimizers(B0, h0, ["active-set"])
    none = tuple(x[:0] for x in rows)
    first, bad, last = o.solve(none), o.solve(rows), o.solve(none)
    assert bad["status"] == "primal_infeasible" and last["fallbacks"] == 0
    assert abs(first["J"] - last["J"]) < 1e-8


@pytest.mark.parametrize("options", [dict(solver="clarabel-qp"), dict(solver="active-set"),
                                     dict(coarse=True), dict(solver="clarabel-qp", coarse=True)],
                         ids=str)
def test_whole_runs(options):
    """Certified, never slower than the seed, converged as often as with the cone, the same again."""
    rng, B0h0 = np.random.default_rng(2), stop_and_go(CORNERS)
    B0, h0 = B0h0
    ratios, exits, plain_exits = [], [], []
    while len(exits) < 15:
        scene, _ = random_world(rng)
        if cc.certify_c2_bspline(scene, B0)["verdict"].any():
            continue
        kw = dict(max_solves=100, v_start=REST, v_goal=REST)
        plain = cc.solve_c2_bspline(scene, B0, h0, LIMITS, threads=1, **kw)
        r, again = (cc.solve_c2_bspline(scene, B0, h0, LIMITS, threads=t, trace=t == 1, **kw, **options)
                    for t in (1, 3))
        assert np.array_equal(r["B_final"], again["B_final"]) and r["solves"] == again["solves"]
        assert not cc.certify_c2_bspline(scene, r["B_final"])["verdict"].any()
        assert r["J_rise_max"] <= 1e-6 and r["T_final"] <= (len(B0) - 3) * h0
        assert r["tangent_violation_max"] <= 1e-6 or options.get("coarse")
        accepted = [s for s in r["trace"] if s["accepted"]]
        assert all(s["fine"] for s in accepted) and r["trace"][-1]["fine"]
        if options.get("coarse"):
            assert r["fine_solves"] <= r["solves"]
        exits.append(r["exit_reason"])
        plain_exits.append(plain["exit_reason"])
        ratios.append(r["T_final"] / plain["T_final"])
    good = [sum(e.startswith("converged") for e in x) for x in (exits, plain_exits)]
    assert good[0] >= good[1] - 1 and "solver_failure" not in exits
    assert abs(np.median(ratios) - 1) < 1e-3


def test_bad_options_are_refused():
    B0, h0 = stop_and_go(CORNERS)
    scene, _ = random_world(np.random.default_rng(3))
    for kw in (dict(solver="simplex"), dict(solver="active-set", coarse=True)):
        with pytest.raises(ValueError):
            cc.solve_c2_bspline(scene, B0, h0, LIMITS, **kw)
