"""Distances, gradients, masks and edge verdicts against Drake: on random robots with arbitrary joint
axes, prismatic and revolute, and on a scene that changes, against a plant built anew each time."""

from __future__ import annotations

import json

import numpy as np
import pytest
from export_drake import export, to_json
from models import Object, Tree, World, random_shapes, rotation, transform
from reference import Reference, box_box, box_gap, parallel_features

import cspace_cuts

TOL = 1e-10


def compare(ref: Reference, scene, q) -> None:
    """Every pair, then the calls on the closest one. Drake's distance of two boxes is off on rare
    poses, so an independent one decides there."""
    ours = scene.pair_table(q)
    ref.adopt(ours["label_a"], ours["label_b"])
    want = ref.drake(q)
    truth, sure = want.distance.copy(), np.ones(len(ref.pairs), bool)
    for k in ref.box_rows:
        parts = ref.boxes(k)
        truth[k] = box_box(*parts)[0]
        normal = ours["normal"][k]
        assert abs(box_gap(normal, *parts) - truth[k]) < TOL
        # Parallel features have no single pair of closest points, so no single gradient.
        sure[k] = (abs(want.distance[k] - truth[k]) < TOL
                   and np.abs(normal - want.normal[k]).max() < TOL
                   and not parallel_features(normal, parts[0], parts[2], parts[3], parts[5]))
    assert np.abs(ours["distance"] - truth).max() < TOL
    assert np.abs(ours["normal"] - want.normal)[sure].max(initial=0) < TOL
    assert np.abs(ours["grad"] - want.grad)[sure].max(initial=0) < TOL
    active, xor = ref.masks()
    assert np.array_equal(active, ours["active_mask"]) and np.array_equal(xor, ours["xor_mask"])

    k = int(np.argmin(truth))
    d, g, mask = scene.distance_and_grad(q[None])
    assert abs(d[0] - truth[k]) < TOL and scene.is_free(q[None])[0] == (d[0] > 0)
    if np.partition(truth, 1)[1] - truth[k] > TOL and sure[k]:
        size = np.linalg.norm(want.grad[k])
        assert np.abs(g[0] * size - want.grad[k]).max() < TOL and np.array_equal(mask[0], active[k])


def check_edges(ref: Reference, scene, Q) -> set:
    """The verdicts against Drake's distances sampled along each edge."""
    def smallest(a, b, upto=1.0):
        return min(ref.drake(a + s * (b - a)).distance.min() for s in np.linspace(0, upto, 15))

    verdict, lam, q, _ = scene.certify_path(Q)
    for k, v in enumerate(verdict):
        if v == 0:
            assert smallest(Q[k], Q[k + 1]) > 0
        else:
            assert np.abs(q[k] - (Q[k] + lam[k] * (Q[k + 1] - Q[k]))).max() < 1e-12
            d = scene.signed_distance(q[k][None])[0][0]
            assert d < -1e-6 if v == 1 else abs(d) < 5e-6
            assert lam[k] == 0 or smallest(Q[k], Q[k + 1], lam[k]) > -5e-6   # the earliest
    return set(verdict.tolist())


def test_random_robots():
    seen, compared = set(), 0
    for seed in range(16):
        rng = np.random.default_rng(1000 + seed)
        model = World(Tree(seed=seed, joints=int(rng.integers(3, 9)), box_share=0.4)).build()
        ref, scene = Reference(model), cspace_cuts.Scene(to_json(model))
        if len(ref.pairs) < 2:
            continue
        for q in rng.uniform(-2, 2, (15, scene.n)):
            compare(ref, scene, q)
            compared += 1
        Q = rng.uniform(-1.5, 1.5, (6, scene.n))
        seen |= check_edges(ref, scene, Q[0] + 0.3 * (Q - Q[0]))
    assert compared > 150 and {0, 1} <= seen


@pytest.mark.parametrize("seed", range(6))
def test_a_changing_scene(seed):
    """Random adds, removes, moves, attachments and releases."""
    rng = np.random.default_rng([4, seed])
    world = World(Tree(seed=9000 + seed, joints=4, welds=1, shapes=1, prismatic=0.4))
    base = export(world.build())
    scene = cspace_cuts.Scene(json.dumps(base))
    links = [b["name"] for b in base["bodies"]]
    shaped = [b["name"] for b in base["bodies"] if b["shapes"]]
    handles = {}

    def pose(spread):
        return transform(rotation(rng), rng.uniform(-spread, spread, 3))

    for step in range(12):
        held = [k for k, o in world.objects.items() if o.link]
        free = [k for k, o in world.objects.items() if not o.link]
        call = rng.choice(["add"] * (len(handles) < 5) + ["remove"] * (len(handles) > 2)
                          + ["move", "attach"] * bool(free) + ["detach"] * bool(held))
        ignored = [s for s in shaped if rng.random() < 0.2]
        if call == "add":
            name = f"object{step}"
            shapes = [s | dict(label=f"{name}::{k}")
                      for k, s in enumerate(random_shapes(rng, 2, 0.08), start=1)]
            o = world.objects[name] = Object(shapes, pose(0.6), None, tuple(ignored))
            handles[name] = scene.add(shapes, o.X, ignored_links=ignored, name=name)
        else:
            name = str(rng.choice(dict(move=free, attach=free, detach=held,
                                       remove=held + free)[call]))
            o = world.objects[name]
            if call == "remove":
                scene.remove(handles.pop(name))
                del world.objects[name]
            elif call == "move":
                o.X = pose(0.6)
                scene.set_pose(handles[name], o.X)
            elif call == "attach":
                o.link = str(rng.choice(links))
                o.X, o.ignored = pose(0.16), tuple(sorted({*ignored, o.link} & set(shaped)))
                scene.attach(handles[name], o.link, o.X, ignored_links=list(o.ignored))
            else:
                o.X, o.link, o.ignored = pose(0.6), None, tuple(ignored)
                scene.detach(handles[name], o.X, ignored_links=ignored)
        ref = Reference(world.build())
        if len(ref.pairs) < 2:
            continue
        Q = rng.uniform(-1.5, 1.5, (3, scene.n))
        for q in Q:
            compare(ref, scene, q)
        check_edges(ref, scene, Q[0] + 0.3 * (Q - Q[0]))


def test_bad_input_is_refused():
    scene = cspace_cuts.Scene(to_json(World(Tree(seed=1)).build()))
    for bad in (np.zeros((2, scene.n + 1)), np.full((2, scene.n), np.nan)):
        with pytest.raises(ValueError):
            scene.certify_path(bad)
    with pytest.raises(ValueError):
        scene.remove(10_000)
