# Snapshot and Python interface

## Snapshot (JSON)

A transform is `{"R": [9 numbers, row-major], "p": [3]}`. Lengths in metres, angles in radians.

```
{
  "version": 1,
  "n": 14,                                  coordinates of q
  "bodies": [                               bodies some coordinate moves, every parent before its children
    {"name": "arm::link1",                  unique
     "parent": -1,                          index into bodies; -1 is the world
     "joint": {"type": "revolute" | "prismatic" | "weld", "axis": [0, 0, 1], "q": 0},
                                            axis (unit, in F) and q (index into q) absent for a weld
     "X_PF": transform,                     joint frame F in the parent body. With parent -1, in the
                                            world, static welds folded in. For a weld, X_PF X_FM.
     "X_MC": transform,                     the child body in the joint frame M: X_PC = X_PF X_FM(q) X_MC
     "hop": 0.333,                          |p_CM| + |p_PF|, for a weld + |p_FM|, each in the original
                                            unfolded tree; used only in the reach of joints further up
     "shapes": [shape, ...]}                in the body frame; may be empty
  ],
  "body_pairs": [[0, 3], ...],              candidate pairs of bodies (all shapes against all shapes)
  "objects": [                              world-fixed geometry, the robot's static base included
    {"name": "shelf", "X_WO": transform, "shapes": [shape, ...],
     "ignored_links": ["arm::link1"],       bodies it is not a candidate with
     "carries": ["arm::link1"]}             optional: the bodies whose joints are mounted on it, which
                                            make it a fixed base of the robot
  ]
}
shape = {"type": "sphere", "label": "link::1", "p": [3], "r": 0.05}
      | {"type": "box", "label": "shelf::1", "X": transform, "half": [3]}      half sizes
```

Objects fixed in the world are never candidates with each other.

## Python

```python
s = cspace_cuts.Scene(json_text)
s.n; s.links                                  # number of coordinates, body names
s.handles()                                   # {object name: handle}
h = s.add(shapes, X_WO, ignored_links=[], name=None, padding=0.0)   # shapes as in the snapshot
                                              #   (label optional)
s.remove(h); s.set_pose(h, X_WO)              # set_pose needs a world object
s.attach(h, link, X_LO, ignored_links=[], padding=None)     # padding=None keeps the object's
s.detach(h, X_WO, ignored_links=[], padding=None)
s.set_padding(h, p); s.padding(h)             # metres; see Padding
s.set_world_padding(p); s.world_padding
s.set_self_padding(p); s.self_padding
s.set_cross_arm_padding(p); s.cross_arm_padding   # None: the world padding
s.is_free(Q)                                  # bool[B]
s.signed_distance(Q)                          # d[B], pair[B] (row of pair_table)
s.distance_and_grad(Q)                        # d[B], unit grad[B, n], active mask[B, n]
s.pair_table(q)                               # dict: label_a, label_b (lists), distance[P], grad[P, n] (raw),
                                              #   active_mask[P, n], xor_mask[P, n], normal[P, 3], unique[P], padding[P]
s.certify_path(Q, threads=0)                  # verdict[N] (0 free, 1 colliding, 2 inconclusive),
                                              #   lam[N] (nan if free), q[N, n] (nan if free), nodes[N]
```

Poses are 4x4 arrays. `ignored_links` given to `attach` and `detach` replaces the object's list.
`threads=0` uses every core. `normal` is the unit vector from shape b to shape a (Drake's
`nhat_BA_W`), `grad = normal . (J_a - J_b)`. `unique` is false when the closest points of two boxes
are not unique (parallel features).

### Padding

Every pair has a padding: that of its kind, plus those of the objects in it. All are 0 by default.

| pair | padding |
|---|---|
| link, link of the same arm | `self_padding` |
| link, link of another arm | `cross_arm_padding`, or `world_padding` while that is `None` |
| link, a fixed base of the robot (`"carries"`) | as for links, + the base's own |
| link, world object | `world_padding` + the object's |
| held object, link or base | `world_padding` + the object's (and the base's) |
| held object, object | `world_padding` + both objects' |

Two links are of the same arm when some joint moves both; a base is of the arms it carries.

All distances, `is_free`, the edge checks and the cuts use the signed distance minus the padding, as
if one of the two shapes were inflated by a ball. `pair_table` gives that too; add `padding` for the
distance of the shapes themselves. Gradients, normals and witness points are the shapes' own, so at
a padded boundary the two witness points are `padding` apart. A pair whose distance is constant and
below its padding makes every configuration collide. Negative and non-finite paddings raise
`ValueError`. A changed padding is a changed scene.

### Cuts

One `Cutter` serves one run of an outer loop. The optimizer gets `rows` and `pairs` as they stand.

```python
c = cspace_cuts.Cutter(scene, "TV_lerp-h3-ref")   # or TV_lerp-h3, Grad-W_{0.5,1.5,3.0,6.0,inf}
step = c.step(Q_inc, Q_cand, T_inc, T_cand, threads=0)    # knots [N + 1, n]; Q_inc must be free
```

A step checks every edge of `Q_cand`. If all are free, `Q_cand` is the new incumbent and the cuts it
rests on are dropped, inside the same call. If not, cuts are built against `Q_inc`, unless the step
is `converged`. The result is a dict:

| key | |
|---|---|
| `free` | the candidate is certified free: the caller takes it as the incumbent |
| `converged` | `T_inc - T_cand < 1e-3 T_inc`: stop, whether free (accept) or not (lower bound) |
| `stalled` | cuts were due and none that the candidate violates could be added: stop |
| `rows` | `(k, lam, a, b, eps)`: every distinct row `a . ((1 - lam) q_k + lam q_{k+1}) + b <= -eps` in force, for the next solve |
| `pairs` | `(k, c_left, c_right, d, eps)`: likewise `c_left . q_k + c_right . q_{k+1} + d <= -eps` |
| `added`, `dropped` | numbers of cuts |
| `hits` | one dict per run of edges that are not free: `run`, `edge`, `lam`, `verdict`, `w`, `normal`, `theta`, `tau`, `m_g`, `m_fb`, `m_ref`, `no_cut`, `wings`, `retracted` |
| `verdicts`, `nodes` | per edge, and in total |
| `seconds` | of the edge checks and of the cuts |

`c.rows()`, `c.pairs()` and `c.cuts()` give the state without a step. The cutter keeps the scene
alive but does not copy it. A scene that changes makes the cuts and the incumbent meaningless, so
`step` then raises `RuntimeError`: make a new `Cutter` for the new plan.

### Splines

Minimum time on C2 uniform cubic B-splines. A curve of `N >= 3` segments of equal
duration `h` has the control points `B[N + 3, n]`. By default it is at rest at both ends, with
whatever acceleration is fastest there.

```python
certify_c2_bspline(scene, B, threads=0)
build_c2_cuts(scene, B_inc, B_cand, arm="C2-TV_lerp-h3-stallsplit", threads=0)
solve_c2_socp(start, goal, N, limits, h_ref, path_ref, rows)
build_c2_velocity_seed(scene, waypoints, v_start, v_goal, limits, N=32)
solve_c2_bspline(scene, B_seed, h_seed, limits, arm="C2-TV_lerp-h3-stallsplit", max_solves=200,
                 threads=0, trace=False)
# build_c2_cuts, solve_c2_socp and solve_c2_bspline also take v_start=None, v_goal=None;
# solve_c2_bspline takes solver="clarabel-socp", coarse=False;
# solve_c2_socp takes secant=None, solver="clarabel-socp", tol=None
C2Optimizer(start, goal, N, limits, h_ref, path_ref, v_start=None, v_goal=None,
            solver="clarabel-socp").solve(rows, secant=None, tol=None)
```

`limits` is a dict of vectors `q_min, q_max, v_max, a_max`. `rows` are `(k[m], C[m, 4, n], d[m], eps[m])`:
`sum_j C_j . B_{k + j} + d <= -eps`. The other arm, `C2-TV_lerp-h3`, makes no cut where the default
splits the segment. The scene's paddings apply. Each function returns a dict:

| function | keys |
|---|---|
| `certify_c2_bspline` | per segment `verdict` (0 free, 1 colliding, 2 inconclusive), `u` and `q` of the witness (nan if free), `nodes`; `hits`, one per run of segments not free: `run`, `segment`, `u`, `q` |
| `build_c2_cuts` | `hits` as from `Cutter.step`, with `width`, the part of the segment used; `cuts`: `edge`, `w`, `a`, `eps`, `normal`, `points` as `(k, u0, u1, i)`, control point `i` of the part `[u0, u1]`, and the rows `wings`; `rows`, all of them |
| `solve_c2_socp`, `C2Optimizer.solve` | `status`, `B` (`None` unless `solved`), `t1`, `t2`, `J`, `violation`, `iterations`, `seconds` (to assemble, in the solver), `tangents_added`, `fallbacks` |
| `build_c2_velocity_seed` | `B`, `h`, `N`, `vertices` where it stops, `segments` between them, `stubs` (where the one at the start and at the goal ends, or `None`), `shortcuts` (whether the curve goes on from there without coming back) |
| `solve_c2_bspline` | `B_final`, `T_final`, `h`, `exit_reason`, `solves`, `accepts` as `(solve, T)`, `J_rise_max`, `peak_rows`, `peak_cuts`, `iterations` of the solver (also `solver_iterations`), `tangent_solves` (also `tangents_added`), `tangents_max` in one solve, `tangent_violation_max`, `fine_solves`, `fallbacks`, `boundary` (`free` or `prescribed`), `leomanni_solves`, `leomanni_gap_max`, `boundary_velocity_error`, `queries` (`free`, `value`, `gradient`, `nodes`), `seconds` (`seed_check`, `certify`, `cut_build`, `socp_assemble`, `clarabel_solve`, `total`), `trace` |

`solve_c2_bspline` raises `ValueError` unless the seed is certified free. Its answer is always a
certified incumbent. `exit_reason` is `converged_accept`, `converged_lower_bound`, `stalled`,
`leomanni_stall`, `solver_failure` or `max_solves`. A `trace` entry has the solve's `status`, `candidate`, `t1`, `t2`, `T`, `J`,
`iterations`, `rows` in force, `cuts_in_force`, `verdict` per segment, `accepted`, `hits`, `added` and
`dropped`, `tangents` and whether there were any (`tangent`), `fine`, and `leomanni` and `secant`, below.
The result does not depend on `threads`; the solvers always run on one. Their time is under
`clarabel_solve`, whichever it is.

**Solvers.** The optimizer has one constraint that is not linear, `t1^2 <= t2`.

- `clarabel-socp`: an interior point method, with that as a cone.
- `clarabel-qp`: the same method on a quadratic program. Tangents of `t1^2` stand in for the cone: six from
  a tenth to twice the seed's timestep, and one more where an answer breaks the constraint by more
  than 1e-6, relative, before anyone looks at the answer.
- `active-set`: the same tangents, by a dual active set method that starts each solve from the working
  set of the last. Between two solves a run mostly adds rows, and then few steps lead to the
  new answer: it is the fastest by far. Its answers are checked for optimality, and Clarabel solves
  what does not pass (`fallbacks`).

All give the same duration to 1e-6. Runs still differ, as anything at the level of rounding changes
which cuts are made later. With `coarse=True`, for Clarabel, a solve is first made to 1e-4 and only
repeated to 1e-8 if the candidate is free or the run might end. `C2Optimizer` is the optimizer alone, kept
from one solve to the next.

**Velocities at the ends.** With `v_start` or `v_goal` given (one that is not is zero) the curve has these
velocities at its ends and no acceleration there; then `N >= 4`, and the seed must have them too.
`build_c2_velocity_seed` makes one from a collision-free polyline: it leaves and arrives on straight
stubs and stops at every vertex. It uses more segments than asked, up to 64, if the legs do not fit or
to shorten a blocked stub, and raises `SeedStubCollision`, a `ValueError`, if a stub is blocked anyway.
With velocities of zero it is a seed for either mode.

The curve has the velocity `v` where `t1` is the timestep, but the cone only gives `t1 <= sqrt(t2)`. A
candidate short of that by more than 1e-4, relative, is not checked for collisions. Instead `t1` is
held above a chord of the square root, `secant = (t2_lb, t2_inc, rho)`:
`t1 >= rho (sqrt(t2_lb) + (t2 - t2_lb) / (sqrt(t2_inc) + sqrt(t2_lb)))`. Such solves are counted in
`leomanni_solves`. So the velocities of the answer are within 1e-4 of the given ones, relative, and never
larger; `boundary_velocity_error` has the difference, relative to `max(1, |v|)`.
