"""Export a Drake ``RobotDiagram`` as the snapshot of ``docs/snapshot.md``.

    export(model, planned=None, fixed=None) -> dict        to_json(...) -> str

``planned`` lists the plant positions that are the coordinates, in their order (default: all);
the others are held at ``fixed`` and their joints become welds. Bodies no coordinate moves become
world objects. Refused: any shape but ``Sphere`` and ``Box``, any joint but revolute, prismatic
and weld, and two bodies that Drake checks in only part of their shape pairs.
"""

from __future__ import annotations

import json

import numpy as np
from pydrake.geometry import Box, Role, Sphere
from pydrake.multibody.tree import BodyIndex

VERSION = 1


def pose(X) -> dict:
    return {"R": X.rotation().matrix().ravel().tolist(), "p": X.translation().tolist()}


def norm(v) -> float:
    return float(np.sqrt(sum(float(x) ** 2 for x in v)))


def body_names(plant) -> list[str]:
    """One unique name per body: its own, or ``<instance>/<name>`` where that is not unique."""
    bodies = [plant.get_body(BodyIndex(b)) for b in range(plant.num_bodies())]
    plain = [b.name() for b in bodies]
    return [n if plain.count(n) == 1 else f"{plant.GetModelInstanceName(b.model_instance())}/{n}"
            for n, b in zip(plain, bodies, strict=True)]


def geometry_table(model) -> list[tuple]:
    """``(geometry id, body index, label)`` of every proximity geometry, by id. The label is
    ``<body>::<ordinal on the body, from 1>``."""
    plant, inspector = model.plant(), model.scene_graph().model_inspector()
    names, count, out = body_names(plant), {}, []
    for g in sorted(inspector.GetAllGeometryIds(Role.kProximity), key=lambda g: g.get_value()):
        b = int(plant.GetBodyFromFrameId(inspector.GetFrameId(g)).index())
        count[b] = count.get(b, 0) + 1
        out.append((g, b, f"{names[b]}::{count[b]}"))
    return out


def shape_dict(shape, X, label: str) -> dict:
    if type(shape) is Sphere:
        return dict(type="sphere", label=label, p=X.translation().tolist(), r=shape.radius())
    if type(shape) is Box:
        return dict(type="box", label=label, X=pose(X), half=(0.5 * shape.size()).tolist())
    raise ValueError(f"{label}: unsupported shape {type(shape).__name__}; only Sphere and Box")


def export(model, planned=None, fixed=None) -> dict:
    plant, inspector = model.plant(), model.scene_graph().model_inspector()
    nq, nb, names = plant.num_positions(), plant.num_bodies(), body_names(plant)
    planned = list(range(nq)) if planned is None else [int(i) for i in planned]
    coordinate = {p: i for i, p in enumerate(planned)}
    q0 = np.zeros(nq) if fixed is None else np.array(fixed, float)
    q0[planned] = 0.0
    context = plant.CreateDefaultContext()
    plant.SetPositions(context, q0)

    inboard = {}
    for j in plant.GetJointIndices():
        joint = plant.get_joint(j)
        child = int(joint.child_body().index())
        if child in inboard:
            raise ValueError(f"{names[child]} has two inboard joints")
        if joint.type_name() not in ("weld", "revolute", "prismatic"):
            raise ValueError(f"joint {joint.name()}: unsupported type {joint.type_name()}")
        inboard[child] = joint
    if set(inboard) != set(range(1, nb)):
        raise ValueError("the plant is not a tree of joints rooted at the world")

    X_WB = [plant.EvalBodyPoseInWorld(context, plant.get_body(BodyIndex(b))) for b in range(nb)]
    index, bodies, todo = {}, [], [0]
    while todo:   # breadth first, so parents come before their children
        up = todo.pop(0)
        for b in sorted(c for c, j in inboard.items() if int(j.parent_body().index()) == up):
            todo.append(b)
            joint, kind = inboard[b], inboard[b].type_name()
            q = joint.position_start() if kind != "weld" else None
            if q not in coordinate and up not in index:
                continue   # fixed in the world
            X_PF = joint.frame_on_parent().GetFixedPoseInBodyFrame()
            X_MC = joint.frame_on_child().GetFixedPoseInBodyFrame().inverse()
            hop = norm(X_MC.translation()) + norm(X_PF.translation())
            if q in coordinate:
                axis = joint.revolute_axis() if kind == "revolute" else joint.translation_axis()
                record = dict(type=kind, axis=np.asarray(axis, float).tolist(), q=coordinate[q])
            else:
                X_FM = joint.frame_on_child().CalcPose(context, joint.frame_on_parent())
                record, X_PF, hop = dict(type="weld"), X_PF @ X_FM, hop + norm(X_FM.translation())
            if up not in index:
                X_PF = X_WB[up] @ X_PF
            index[b] = len(bodies)
            bodies.append(dict(name=names[b], parent=index.get(up, -1), joint=record,
                               X_PF=pose(X_PF), X_MC=pose(X_MC), hop=hop, shapes=[]))

    owner, shapes = {}, {}
    for g, b, label in geometry_table(model):
        owner[g] = b
        shapes.setdefault(b, []).append(
            shape_dict(inspector.GetShape(g), inspector.GetPoseInFrame(g), label))
    for b, i in index.items():
        bodies[i]["shapes"] = shapes.get(b, [])

    count = {}
    for g, h in inspector.GetCollisionCandidates():
        key = tuple(sorted((owner[g], owner[h])))
        count[key] = count.get(key, 0) + 1
    for (a, b), m in count.items():
        if a == b or m != len(shapes[a]) * len(shapes[b]):
            raise ValueError(f"{names[a]} and {names[b]} are checked in part of their pairs")
        if a not in index and b not in index:
            raise ValueError(f"{names[a]} and {names[b]} are both fixed in the world")
    # The fixed bodies the robot's first joints are mounted on are its bases; the world is not.
    carries = {}
    for b in index:
        up = int(inboard[b].parent_body().index())
        if up not in index and up != 0:
            carries.setdefault(up, []).append(names[b])
    return dict(
        version=VERSION, n=len(planned), bodies=bodies,
        body_pairs=sorted(sorted((index[a], index[b])) for a, b in count
                          if a in index and b in index),
        objects=[dict(name=names[b], X_WO=pose(X_WB[b]), shapes=own,
                      carries=carries.get(b, []),
                      ignored_links=[names[a] for a in index
                                     if a in shapes and tuple(sorted((a, b))) not in count])
                 for b, own in shapes.items() if b not in index])


def to_json(model, planned=None, fixed=None) -> str:
    return json.dumps(export(model, planned, fixed))
