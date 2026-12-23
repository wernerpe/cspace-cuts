"""The reference of the tests, from Drake: every candidate pair's distance, normal, witness points, raw
gradient and masks at a configuration.

A pair is ``(a, b)`` with the normal ``nhat_BA`` pointing from b to a; the raw gradient is
``nhat_BA . (J_a - J_b)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from export_drake import geometry_table
from pydrake.geometry import Sphere
from pydrake.multibody.tree import BodyIndex, JacobianWrtVariable
from scipy.optimize import lsq_linear


@dataclass
class Table:
    """One row per pair of :attr:`Reference.pairs`."""

    distance: np.ndarray
    normal: np.ndarray
    p_a: np.ndarray
    p_b: np.ndarray
    grad: np.ndarray


class Reference:
    def __init__(self, model, planned=None, fixed=None):
        self.model, self.plant = model, model.plant()
        nq = self.plant.num_positions()
        self.planned = np.arange(nq) if planned is None else np.asarray(planned, int)
        self.fixed = np.zeros(nq) if fixed is None else np.array(fixed, float)
        self.root = model.CreateDefaultContext()
        self.context = self.plant.GetMyMutableContextFromRoot(self.root)
        self.scene_context = model.scene_graph().GetMyContextFromRoot(self.root)
        self.inspector = model.scene_graph().model_inspector()
        table = geometry_table(model)
        self.gid = [g for g, _, _ in table]
        self.body = np.array([b for _, b, _ in table])
        self.label = [s for _, _, s in table]
        self.slot = {s: i for i, s in enumerate(self.label)}
        self._slot_of_gid = {g.get_value(): i for i, g in enumerate(self.gid)}
        shapes = [self.inspector.GetShape(g) for g in self.gid]
        self.sphere = np.array([type(s) is Sphere for s in shapes])
        self.radius = np.array([s.radius() if type(s) is Sphere else 0.0 for s in shapes])
        self.half = np.array([np.zeros(3) if type(s) is Sphere else 0.5 * s.size()
                              for s in shapes])
        X = [self.inspector.GetPoseInFrame(g) for g in self.gid]
        self.R_BG = np.array([x.rotation().matrix() for x in X])
        self.p_BG = np.array([x.translation() for x in X])
        self.moves = self._movers()   # [body, coordinate]
        pairs = [(self._slot_of_gid[a.get_value()], self._slot_of_gid[b.get_value()])
                 for a, b in self.inspector.GetCollisionCandidates()]
        self.set_pairs(np.array(sorted(tuple(sorted(p)) for p in pairs), int).reshape(-1, 2))
        self._edge = self._adopted = None

    def set_pairs(self, pairs) -> None:
        """The rows of every table: slots ``(a, b)``, in this order and orientation."""
        self.pairs = np.asarray(pairs, int).reshape(-1, 2)
        self._row = {(min(a, b), max(a, b)): k for k, (a, b) in enumerate(self.pairs.tolist())}
        self._rows_of = [[(b, np.flatnonzero(side == b)) for b in np.unique(side)
                          if self.moves[b].any()] for side in self.body[self.pairs.T]]

    def adopt(self, labels_a, labels_b) -> None:
        """Order the rows as another table's; raises unless it holds exactly Drake's pairs."""
        if self._adopted == (labels_a, labels_b):
            return
        new = np.array([[self.slot[a], self.slot[b]]
                        for a, b in zip(labels_a, labels_b, strict=True)], int).reshape(-1, 2)
        have = {tuple(p) for p in np.sort(self.pairs, axis=1).tolist()}
        want = {tuple(p) for p in np.sort(new, axis=1).tolist()}
        if have != want or len(new) != len(want):
            show = [[tuple(self.label[i] for i in p) for p in list(s)[:3]]
                    for s in (have - want, want - have)]
            raise AssertionError(f"pair sets differ: {len(have - want)} only in Drake {show[0]}, "
                                 f"{len(want - have)} only in the other {show[1]}")
        self.set_pairs(new)
        self._adopted = (labels_a, labels_b)

    def _movers(self) -> np.ndarray:
        """Bodies moved by each coordinate, from Drake's own kinematic query."""
        out = np.zeros((self.plant.num_bodies(), len(self.planned)), bool)
        for j in self.plant.GetJointIndices():
            joint = self.plant.get_joint(j)
            for p in range(joint.position_start(), joint.position_start() + joint.num_positions()):
                for c in np.flatnonzero(self.planned == p):
                    out[[int(b) for b in self.plant.GetBodiesKinematicallyAffectedBy([j])], c] = 1
        return out

    def masks(self) -> tuple[np.ndarray, np.ndarray]:
        """``(active, xor)`` per pair: coordinates moving either body, and exactly one."""
        a, b = (self.moves[self.body[self.pairs[:, i]]] for i in (0, 1))
        return a | b, a ^ b

    # ------------------------------------------------------------------ configurations

    def full(self, q) -> np.ndarray:
        out = self.fixed.copy()
        out[self.planned] = q
        return out

    def set(self, q) -> None:
        """Poses and Jacobians of every body that carries geometry."""
        self.plant.SetPositions(self.context, self.full(q))
        W = self.plant.world_frame()
        nb = self.plant.num_bodies()
        self.R_WB, self.p_WB = np.tile(np.eye(3), (nb, 1, 1)), np.zeros((nb, 3))
        self.Jw, self.Jv = np.zeros((2, nb, 3, len(self.planned)))
        for b in np.unique(self.body):
            body = self.plant.get_body(BodyIndex(int(b)))
            X = self.plant.EvalBodyPoseInWorld(self.context, body)
            self.R_WB[b], self.p_WB[b] = X.rotation().matrix(), X.translation()
            if self.moves[b].any():
                J = self.plant.CalcJacobianSpatialVelocity(
                    self.context, JacobianWrtVariable.kQDot, body.body_frame(), np.zeros(3), W, W)
                self.Jw[b], self.Jv[b] = J[:3, self.planned], J[3:, self.planned]
        R = self.R_WB[self.body]
        self.R_WG = R @ self.R_BG
        self.p_WG = np.einsum("gij,gj->gi", R, self.p_BG) + self.p_WB[self.body]

    def gradient(self, normal, p_a, p_b) -> np.ndarray:
        out = np.zeros((len(self.pairs), len(self.planned)))
        for sign, p, rows_of in ((1.0, p_a, self._rows_of[0]), (-1.0, p_b, self._rows_of[1])):
            for b, rows in rows_of:   # the bodies some coordinate moves
                n = normal[rows]
                arm = np.cross(p[rows] - self.p_WB[b], n)
                out[rows] += sign * (n @ self.Jv[b] + arm @ self.Jw[b])
        return out

    def drake(self, q) -> Table:
        """Every pair from ``ComputeSignedDistancePairwiseClosestPoints`` at infinite reach."""
        self.set(q)
        query = self.model.scene_graph().get_query_output_port().Eval(self.scene_context)
        P = len(self.pairs)
        d, n, p = np.full(P, np.nan), np.full((P, 3), np.nan), np.full((2, P, 3), np.nan)
        for r in query.ComputeSignedDistancePairwiseClosestPoints(np.inf):
            i, j = self._slot_of_gid[r.id_A.get_value()], self._slot_of_gid[r.id_B.get_value()]
            k = self._row[(min(i, j), max(i, j))]
            flip = self.pairs[k, 0] != i
            d[k], n[k] = r.distance, (-1.0 if flip else 1.0) * r.nhat_BA_W
            for side, g, c in ((0, i, r.p_ACa), (1, j, r.p_BCb)):
                p[side ^ flip, k] = self.R_WG[g] @ c + self.p_WG[g]
        if np.isnan(d).any():
            raise RuntimeError("Drake returned no distance for a candidate pair")
        return Table(d, n, p[0], p[1], self.gradient(n, p[0], p[1]))

    # ------------------------------------------------------------------ boxes

    def boxes(self, k: int) -> tuple:
        """``(R_a, c_a, h_a, R_b, c_b, h_b)`` of the box-box row ``k`` at the last ``q``."""
        a, b = self.pairs[k]
        return (self.R_WG[a], self.p_WG[a], self.half[a], self.R_WG[b], self.p_WG[b], self.half[b])

    @property
    def box_rows(self) -> np.ndarray:
        return np.flatnonzero(~self.sphere[self.pairs].any(axis=1))


def box_gap(normal, R_a, c_a, h_a, R_b, c_b, h_b) -> float:
    """The gap between two boxes along the unit ``normal`` from b to a: at most the signed distance,
    and equal to it exactly for a right normal."""
    return float(normal @ (c_a - c_b) - np.abs(normal @ R_a) @ h_a - np.abs(normal @ R_b) @ h_b)


def box_box(R_a, c_a, h_a, R_b, c_b, h_b) -> tuple:
    """``(distance, p_a, p_b)`` of two boxes, independent of Drake and of the Rust core. Apart: the
    bounded least-squares problem ``min |c_a + R_a u - c_b - R_b v|``, solved by the active-set
    method BVLS. Overlapping: the largest gap over the 15 separating axes, points ``None``."""
    axes = [*R_a.T, *R_b.T, *(np.cross(x, y) for x in R_a.T for y in R_b.T)]
    gap = max(abs(u @ (c_a - c_b)) - np.abs(u @ R_a) @ h_a - np.abs(u @ R_b) @ h_b
              for u in (x / np.linalg.norm(x) for x in axes if np.linalg.norm(x) > 1e-9))
    if gap <= 0.0:
        return float(gap), None, None
    A = np.hstack([R_a * h_a, -R_b * h_b])      # variables scaled to [-1, 1]
    r = lsq_linear(A, c_b - c_a, bounds=(-1.0, 1.0), method="bvls", tol=1e-15, max_iter=200)
    p_a, p_b = c_a + (R_a * h_a) @ r.x[:3], c_b + (R_b * h_b) @ r.x[3:]
    return float(np.linalg.norm(p_a - p_b)), p_a, p_b


def parallel_features(normal, R_a, h_a, R_b, h_b, tol: float = 1e-7) -> bool:
    """Whether the features of two boxes facing each other along ``normal`` share a direction
    (face-face, or an edge along a face or an edge): then the closest points can be non-unique."""
    free = [R[:, np.abs(normal @ R) < tol] for R in (R_a, R_b)]
    k = free[0].shape[1] + free[1].shape[1]
    s = np.linalg.svd(np.hstack(free), compute_uv=False) if k else np.zeros(0)
    return k > 3 or bool(k and (len(s) < k or s.min() < tol))
