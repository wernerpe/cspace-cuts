"""The exporter, without the Rust core: poses and reaches read back from the snapshot
agree with Drake."""

from __future__ import annotations

import numpy as np
import pytest
from export_drake import body_names, export
from models import Tree, World
from pydrake.geometry import Cylinder
from pydrake.math import RigidTransform
from pydrake.multibody.plant import CoulombFriction
from pydrake.multibody.tree import BodyIndex
from pydrake.planning import RobotDiagramBuilder


def matrix(x) -> np.ndarray:
    X = np.eye(4)
    X[:3, :3], X[:3, 3] = np.reshape(x["R"], (3, 3)), x["p"]
    return X


def joint_pose(joint, q) -> np.ndarray:
    X = np.eye(4)
    if joint["type"] == "weld":
        return X
    a = np.array(joint["axis"])
    if joint["type"] == "prismatic":
        X[:3, 3] = q[joint["q"]] * a
        return X
    t, K = q[joint["q"]], np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    X[:3, :3] += np.sin(t) * K + (1 - np.cos(t)) * K @ K
    return X


def poses(snap, q) -> list[np.ndarray]:
    out = []
    for b in snap["bodies"]:
        up = np.eye(4) if b["parent"] < 0 else out[b["parent"]]
        out.append(up @ matrix(b["X_PF"]) @ joint_pose(b["joint"], q) @ matrix(b["X_MC"]))
    return out


def check(model, planned=None, fixed=None) -> None:
    snap, plant = export(model, planned, fixed), model.plant()
    nq = plant.num_positions()
    planned = np.arange(nq) if planned is None else np.asarray(planned)
    full = np.zeros(nq) if fixed is None else np.array(fixed, float)
    index = {n: BodyIndex(i) for i, n in enumerate(body_names(plant))}
    context, rng = plant.CreateDefaultContext(), np.random.default_rng(0)
    for _ in range(20):
        q = rng.uniform(-2, 2, snap["n"])
        full[planned] = q
        plant.SetPositions(context, full)
        for b, X in zip(snap["bodies"], poses(snap, q), strict=True):
            want = plant.EvalBodyPoseInWorld(context, plant.get_body(index[b["name"]]))
            assert np.abs(X - want.GetAsMatrix4()).max() < 1e-12
        for o in snap["objects"]:
            want = plant.EvalBodyPoseInWorld(context, plant.get_body(index[o["name"]]))
            assert np.abs(matrix(o["X_WO"]) - want.GetAsMatrix4()).max() < 1e-12
    # Each hop bounds how far apart two joints' centres can be, whatever the coordinates.
    for b in snap["bodies"]:
        offsets = np.linalg.norm(b["X_PF"]["p"]) + np.linalg.norm(b["X_MC"]["p"])
        assert b["hop"] >= offsets - 1e-12 or b["parent"] < 0


@pytest.mark.parametrize("seed", range(12))
def test_random_trees(seed):
    model = World(Tree(seed=seed)).build()
    check(model)
    # And with the coordinates reordered and a joint further up a chain held.
    plant, rng = model.plant(), np.random.default_rng(seed)
    nq = plant.num_positions()
    joints = [plant.get_joint(j) for j in plant.GetJointIndices()]
    held = next((j.position_start() for j in joints
                 if j.num_positions() and not plant.IsAnchored(j.parent_body())), None)
    planned = [i for i in rng.permutation(nq) if i != held]
    check(model, planned, rng.uniform(-1, 1, nq))


def test_a_pair_fixed_in_the_world_is_refused():
    """Holding the first joint fixes a link that Drake still checks against the base."""
    model = World(Tree(seed=0, joints=3, welds=0)).build()
    with pytest.raises(ValueError, match="both fixed in the world"):
        export(model, planned=[])


def test_other_shapes_are_refused():
    builder = RobotDiagramBuilder(time_step=0.0)
    plant = builder.plant()
    Tree(seed=0).add(plant)
    plant.RegisterCollisionGeometry(plant.world_body(), RigidTransform(), Cylinder(0.1, 0.2), "c",
                                    CoulombFriction(1.0, 1.0))
    plant.Finalize()
    with pytest.raises(ValueError, match="Cylinder"):
        export(builder.Build())
