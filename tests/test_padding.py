"""Collision padding, and the cuts of a held box, on snapshots written by hand."""

from __future__ import annotations

import json

import numpy as np
import pytest

import cspace_cuts

EYE = np.eye(4)
ARMS = ["TV_lerp-h3-ref", "TV_lerp-h3", "Grad-W_0.5", "Grad-W_inf"]


def pose(p=(0.0, 0.0, 0.0)) -> dict:
    return dict(R=np.eye(3).ravel().tolist(), p=list(p))


def ball(r: float) -> list[dict]:
    return [dict(type="sphere", p=[0.0, 0.0, 0.0], r=r)]


def box(half) -> list[dict]:
    return [dict(type="box", X=pose(), half=list(half))]


def slider(name: str, parent: int, axis, q: int, shapes=(), at=(0.0, 0.0, 0.0), kind="prismatic"):
    return dict(name=name, parent=parent, joint=dict(type=kind, axis=list(axis), q=q), X_PF=pose(at),
                X_MC=pose(), hop=float(np.linalg.norm(at)), shapes=list(shapes))


def two_arms() -> dict:
    """Two arms of two links each on their own bases, and a table."""
    bodies, objects = [], []
    for i, name in enumerate(("left", "right")):
        x = 2.0 * i
        bodies.append(slider(f"{name}1", -1, (0, 0, 1), 2 * i, ball(0.1), (x, 0, 0.5), "revolute"))
        bodies.append(slider(f"{name}2", 2 * i, (0, 1, 0), 2 * i + 1, ball(0.1), (0.5, 0, 0)))
        objects.append(dict(name=f"{name}0", X_WO=pose((x, 0, 0)), shapes=ball(0.1),
                            carries=[f"{name}1"]))
    objects.append(dict(name="table", X_WO=pose((0, 0, -1)), shapes=box((3, 3, 0.1))))
    pairs = [[a, b] for a in range(4) for b in range(a + 1, 4)]
    return dict(version=1, n=4, bodies=bodies, body_pairs=pairs, objects=objects)


def test_every_kind_of_pair_has_its_padding():
    scene = cspace_cuts.Scene(json.dumps(two_arms()))
    q = np.array([0.3, 0.1, -0.2, 0.4])
    plain = scene.pair_table(q)
    names = [[s.split("::")[0] for s in plain[k]] for k in ("label_a", "label_b")]
    kind = np.array(["world" if "table" in ab else "self" if ab[0][:-1] == ab[1][:-1] else "cross"
                     for ab in zip(*names, strict=True)])
    assert {k: int((kind == k).sum()) for k in ("self", "cross", "world")} \
        == dict(self=6, cross=8, world=4)

    def check(**want):
        t = scene.pair_table(q)
        for k, p in want.items():
            assert set(t["padding"][kind == k]) == {p}
        assert np.abs(t["distance"] + t["padding"] - plain["distance"]).max() < 1e-14
        for k in ("grad", "normal", "active_mask"):
            assert np.array_equal(t[k], plain[k])
        assert scene.signed_distance(q[None])[0][0] == t["distance"].min()

    check(self=0.0, cross=0.0, world=0.0)
    scene.set_world_padding(0.02)
    scene.set_self_padding(0.003)
    check(self=0.003, cross=0.02, world=0.02)    # across arms the world's, until it is set
    scene.set_cross_arm_padding(0.007)
    check(self=0.003, cross=0.007, world=0.02)
    scene.set_padding(scene.handles()["table"], 0.01)
    check(self=0.003, cross=0.007, world=0.03)
    scene.set_cross_arm_padding(None)
    check(cross=0.02)


def test_padding_is_a_larger_sphere():
    """Obstacles of spheres, padded, against the same with larger radii: verdicts, witnesses and work."""
    rng, seen = np.random.default_rng(0), set()
    for _ in range(40):
        snap = two_arms()
        snap["objects"] += [dict(name=f"o{i}", X_WO=pose(rng.uniform(-1.5, 1.5, 3).tolist()),
                                 shapes=ball(0.15)) for i in range(4)]
        padded = cspace_cuts.Scene(json.dumps(snap))
        for i, o in enumerate(snap["objects"][-4:]):
            padded.set_padding(padded.handles()[f"o{i}"], 0.01 * (i + 1))
            o["shapes"][0]["r"] += 0.01 * (i + 1)
        Q = np.cumsum(rng.uniform(-0.3, 0.3, (12, 4)), axis=0)
        a, b = (s.certify_path(Q) for s in (padded, cspace_cuts.Scene(json.dumps(snap))))
        assert np.array_equal(a[0], b[0]) and np.allclose(a[1], b[1], rtol=0, atol=1e-9, equal_nan=True)
        assert np.array_equal(a[3][a[0] != 1], b[3][b[0] != 1])
        seen |= set(a[0].tolist())
    assert {0, 1} <= seen


def held_box(paddings=(0.004, 0.003, 0.002)) -> tuple:
    """A gantry holding a box next to a fixed one: ``(scene, sum of their paddings)``."""
    bodies = [slider(f"link{i}", i - 1, np.eye(3)[i], i) for i in range(3)]
    scene = cspace_cuts.Scene(json.dumps(dict(version=1, n=3, bodies=bodies, body_pairs=[],
                                              objects=[])))
    world, held, shelf = paddings
    scene.attach(scene.add(box((0.05, 0.03, 0.04)), EYE, name="held", padding=held), "link2", EYE)
    scene.add(box((0.06, 0.2, 0.05)), EYE, name="shelf", padding=shelf)
    scene.set_world_padding(world)
    return scene, world + held + shelf


@pytest.mark.parametrize("arm", ARMS)
def test_cuts_of_a_held_box(arm):
    """Parallel faces throughout. The gap of the two boxes is known in closed form."""
    scene, padding = held_box()
    half = np.array([0.11, 0.23, 0.09])

    def gap(q):
        return np.linalg.norm(np.maximum(np.abs(q) - half, 0.0), axis=-1)

    s = np.linspace(0, 1, 9)[:, None]
    straight = np.array([-0.3, -0.02, 0.01]) + s * np.array([0.6, 0.05, 0.0])
    up = np.sin(np.pi * s) * np.array([0.0, 0.0, 1.0])
    inc = straight + 0.3 * up
    assert not scene.certify_path(inc)[0].any() and scene.certify_path(straight)[0].any()
    cutter, cuts = cspace_cuts.Cutter(scene, arm), 0
    for height in np.linspace(0, 0.29, 12):
        cand = straight + height * up
        step = cutter.step(inc, cand, 1.0, 0.5)
        if step["free"]:
            fine = np.vstack([a + t * (b - a) for a, b in zip(cand[:-1], cand[1:], strict=True)
                              for t in np.linspace(0, 1, 200)])
            assert gap(fine).min() >= padding
            break
        k, lam, a, b, eps = step["rows"]
        at = (1 - lam)[:, None] * inc[k] + lam[:, None] * inc[k + 1]
        assert (np.einsum("ij,ij->i", a, at) + b <= -eps + 1e-8).all()
        k, left, right, d, eps = step["pairs"]
        lhs = np.einsum("ij,ij->i", left, inc[k]) + np.einsum("ij,ij->i", right, inc[k + 1])
        assert (lhs + d <= -eps + 1e-8).all()
        _, _, witness, _ = scene.certify_path(cand)
        made = {c["edge"]: c for c in cutter.cuts()[len(cutter.cuts()) - step["added"]:]}
        for h in step["hits"]:
            assert padding < gap(h["w"]) < padding + 1.01e-7
            if h["no_cut"] is None:
                c = made[h["edge"]]
                assert c["a"] @ (witness[h["edge"]] - c["w"]) >= -1e-12     # the hit is cut off
                cuts += 1
    else:
        pytest.fail("no candidate was free")
    assert cuts >= 3


def test_paddings_are_checked_and_kept():
    scene, _ = held_box()
    held = scene.handles()["held"]
    for bad in (-1e-9, np.nan, np.inf):
        for call in (scene.set_world_padding, scene.set_self_padding, scene.set_cross_arm_padding,
                     lambda p: scene.set_padding(held, p),
                     lambda p: scene.add(ball(0.1), EYE, padding=p)):
            with pytest.raises(ValueError, match="padding"):
                call(bad)
    scene.detach(held, EYE)
    scene.attach(held, "link2", EYE)
    assert scene.padding(held) == 0.003     # kept from hand to hand


def test_a_changed_scene_needs_a_new_cutter():
    scene, _ = held_box()
    Q = np.linspace([-0.3, 0, 0.3], [0.3, 0, 0.3], 5)
    for change in (lambda: scene.set_world_padding(0.01), lambda: scene.set_cross_arm_padding(0.01),
                   lambda: scene.set_pose(scene.handles()["shelf"], EYE)):
        cutter = cspace_cuts.Cutter(scene, ARMS[0])
        assert cutter.step(Q, Q, 1.0, 0.5)["free"]
        change()
        with pytest.raises(RuntimeError, match="scene has changed"):
            cutter.step(Q, Q, 1.0, 0.5)
