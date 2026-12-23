*Co-authored by Peter Werner and Claude (Anthropic).*

# cspace-cuts

Continuous collision checking, signed distances with configuration-space gradients, and
cutting-plane trajectory optimization for robot arms. Rust, with Python bindings.

- **Certification.** A straight edge or a cubic Bezier segment is proved collision-free on its whole
  length, or the earliest collision is returned.
- **Distances.** Signed distance of the closest pair, its gradient, and the joints it depends on.
- **Changing scenes.** The robot is fixed after load. Obstacles are added, moved, removed, and attached
  to a link in tens of microseconds. Padding per object, for the world, between arms, and for
  self-collision.
- **Cuts and planning.** Linear cuts that exclude a colliding candidate and keep a free incumbent, for
  polylines and C2 cubic B-splines, and a complete minimum-time spline planner on
  [Clarabel](https://github.com/oxfordcontrol/Clarabel.rs).

Shapes are spheres and boxes. Joints are revolute, prismatic and fixed, in a tree. The planner starts
from a collision-free polyline, turned into a spline by `build_c2_velocity_seed`, and improves it. It can
start and end at rest or with given velocities.

## Install

Needs a recent stable Rust and Python 3.10 or later. The build targets CPUs with AVX2 (see
`.cargo/config.toml`).

```bash
pip install .
```

## Use

The robot and its scene come from a Drake model once, as JSON; nothing parses URDF at run time. The
format is plain enough to write by hand.

```python
import sys

import cspace_cuts
import numpy as np

sys.path.append("python")
from export_drake import to_json                    # needs drake

scene = cspace_cuts.Scene(to_json(robot_diagram))   # spheres and boxes only
X = np.eye(4)
X[:3, 3] = [0.5, 0.0, 0.3]
brick = scene.add([{"type": "box", "half": [0.03, 0.05, 0.1],
                    "X": {"R": np.eye(3).ravel().tolist(), "p": [0, 0, 0]}}], X, name="brick")
scene.set_world_padding(0.005)

distance, gradient, mask = scene.distance_and_grad(Q)       # Q: [B, n]
verdict, where, q, work = scene.certify_path(Q)             # 0 free, 1 colliding, 2 too close to say

limits = dict(q_min=q_min, q_max=q_max, v_max=v_max, a_max=a_max)
rest = np.zeros(scene.n)
seed = cspace_cuts.build_c2_velocity_seed(scene, waypoints, rest, rest, limits)
result = cspace_cuts.solve_c2_bspline(scene, seed["B"], seed["h"], limits)
result["B_final"], result["T_final"], result["exit_reason"]
```

`docs/snapshot.md` has the JSON format and every function. `tests/test_spline.py` plans for a small
scene written by hand.

## Guarantee

A free verdict means every checked pair keeps a signed distance above its padding on the whole piece,
in the model given and up to a tolerance of 1 micrometre in the distances. It says nothing about
errors of the model or of the controller; that is what padding is for.

## Test

```bash
cargo test --release
pip install drake scipy pytest && pytest tests
```

The Python tests compare with Drake on random robots and on scenes that change.
