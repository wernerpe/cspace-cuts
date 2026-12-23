"""Robots and scenes the tests build in Drake: random trees with arbitrary joint axes, and a robot with
objects as a freshly built plant has them for the given state of a dynamic scene."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from pydrake.geometry import Box, CollisionFilterDeclaration, GeometrySet, Role, Sphere
from pydrake.math import RigidTransform, RotationMatrix
from pydrake.multibody.plant import CoulombFriction
from pydrake.multibody.tree import (
    FixedOffsetFrame,
    PrismaticJoint,
    RevoluteJoint,
    SpatialInertia,
    WeldJoint,
)
from pydrake.planning import RobotDiagramBuilder

FRICTION = CoulombFriction(1.0, 1.0)


def unit(rng) -> np.ndarray:
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def rotation(rng) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    return q * np.sign(np.linalg.det(q))


def transform(R, p) -> np.ndarray:
    X = np.eye(4)
    X[:3, :3], X[:3, 3] = R, p
    return X


def drake_pose(X) -> RigidTransform:
    return RigidTransform(RotationMatrix.ProjectToRotationMatrix(X[:3, :3]), X[:3, 3])


def random_shapes(rng, count: int, scale: float, box_share: float = 0.5) -> list[dict]:
    """Shapes as ``docs/snapshot.md`` has them, without labels."""
    out = []
    for _ in range(count):
        p = rng.uniform(-scale, scale, 3)
        if rng.random() < box_share:
            R = rotation(rng)
            out.append(dict(type="box", X=dict(R=R.ravel().tolist(), p=p.tolist()),
                            half=(scale * rng.uniform(0.2, 0.8, 3)).tolist()))
        else:
            out.append(dict(type="sphere", p=p.tolist(), r=scale * rng.uniform(0.2, 0.7)))
    return out


def register(plant, body, name: str, shapes) -> None:
    for k, s in enumerate(shapes, start=1):
        if s["type"] == "sphere":
            X, shape = RigidTransform(np.array(s["p"])), Sphere(s["r"])
        else:
            X = drake_pose(transform(np.reshape(s["X"]["R"], (3, 3)), s["X"]["p"]))
            shape = Box(*(2.0 * np.array(s["half"])))
        plant.RegisterCollisionGeometry(body, X, shape, f"{name}_{k}", FRICTION)


@dataclass
class Tree:
    """A random robot: bodies ``link0, link1, ..`` with joints of every kind about random axes on
    random offset frames, and ``base``, world-fixed geometry of its own."""

    seed: int
    joints: int = 6
    welds: int = 2
    shapes: int = 2
    box_share: float = 0.5
    prismatic: float = 0.3

    def add(self, plant) -> None:
        rng = np.random.default_rng(self.seed)
        kinds = ["weld"] * self.welds + \
            ["prismatic" if rng.random() < self.prismatic else "revolute"
             for _ in range(self.joints)]
        rng.shuffle(kinds)
        base = plant.AddRigidBody("base", SpatialInertia.SolidSphereWithMass(1.0, 0.1))
        plant.WeldFrames(plant.world_frame(), base.body_frame(),
                         drake_pose(transform(rotation(rng), rng.uniform(-0.1, 0.1, 3))))
        register(plant, base, "base", random_shapes(rng, 2, 0.1, self.box_share))
        bodies = [base]
        for i, kind in enumerate(kinds):
            parent = bodies[-1] if rng.random() < 0.7 else bodies[rng.integers(len(bodies))]
            body = plant.AddRigidBody(f"link{i}", SpatialInertia.SolidSphereWithMass(1.0, 0.1))
            F, M = (plant.AddFrame(FixedOffsetFrame(
                f"{side}{i}", b.body_frame(),
                drake_pose(transform(rotation(rng), rng.uniform(-0.2, 0.2, 3)))))
                for side, b in (("F", parent), ("M", body)))
            if kind == "weld":
                X = drake_pose(transform(rotation(rng), rng.uniform(-0.1, 0.1, 3)))
                plant.AddJoint(WeldJoint(f"j{i}", F, M, X))
            elif kind == "revolute":
                plant.AddJoint(RevoluteJoint(f"j{i}", F, M, unit(rng)))
            else:
                plant.AddJoint(PrismaticJoint(f"j{i}", F, M, unit(rng)))
            if rng.random() < 0.85:
                register(plant, body, f"link{i}", random_shapes(rng, self.shapes, 0.1,
                                                                self.box_share))
            bodies.append(body)


@dataclass
class Object:
    """An object of a dynamic scene: ``link`` is ``None`` in the world, ``X`` its pose there or
    in the link."""

    shapes: list
    X: np.ndarray
    link: str | None = None
    ignored: tuple[str, ...] = ()


@dataclass
class World:
    robot: object
    objects: dict[str, Object] = field(default_factory=dict)

    def build(self):
        """A fresh ``RobotDiagram``. Every object is a body of its own, welded to the world or
        its link. Drake's default filters stand (rigidly joined bodies are not candidates); the
        ignored links of each object are excluded on top."""
        builder = RobotDiagramBuilder(time_step=0.0)
        plant, scene_graph = builder.plant(), builder.scene_graph()
        self.robot.add(plant)
        own = plant.AddModelInstance("objects")
        for name, o in self.objects.items():
            body = plant.AddRigidBody(name, own, SpatialInertia.SolidSphereWithMass(1.0, 0.1))
            at = plant.world_frame() if o.link is None else plant.GetFrameByName(o.link)
            plant.WeldFrames(at, body.body_frame(), drake_pose(o.X))
            register(plant, body, name, o.shapes)
        plant.Finalize()

        inspector = scene_graph.model_inspector()
        geometries = {}
        for g in inspector.GetAllGeometryIds(Role.kProximity):
            body = plant.GetBodyFromFrameId(inspector.GetFrameId(g))
            geometries.setdefault(body.name(), []).append(g)
        for name, o in self.objects.items():
            for link in o.ignored:
                scene_graph.collision_filter_manager().Apply(
                    CollisionFilterDeclaration().ExcludeBetween(GeometrySet(geometries[name]),
                                                                GeometrySet(geometries[link])))
        return builder.Build()
