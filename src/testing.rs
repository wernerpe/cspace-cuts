//! Random numbers, poses and robots for the unit tests.

use crate::geometry::{cross, norm, scale, Transform, Vec3};
use crate::model::{Placed, ShapeSpec, Snapshot};
use serde_json::{json, Value};

/// SplitMix64.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed)
    }

    pub fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        lo + (hi - lo) * ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    pub fn below(&mut self, n: usize) -> usize {
        self.uniform(0.0, n as f64) as usize
    }

    pub fn unit(&mut self) -> Vec3 {
        loop {
            let v: Vec3 = std::array::from_fn(|_| self.uniform(-1.0, 1.0));
            let len = norm(v);
            if len > 0.1 && len < 1.0 {
                return scale(1.0 / len, v);
            }
        }
    }

    pub fn pose(&mut self, reach: f64) -> Transform {
        let x = self.unit();
        let y = cross(x, self.unit());
        let y = scale(1.0 / norm(y), y);
        Transform {
            r: [x, y, cross(x, y)],
            p: std::array::from_fn(|_| self.uniform(-reach, reach)),
        }
    }
}

pub fn pose_json(x: &Transform) -> Value {
    json!({"R": x.r.concat(), "p": x.p})
}

pub fn shape_json(rng: &mut Rng, reach: f64) -> Value {
    if rng.uniform(0.0, 1.0) < 0.6 {
        let p: Vec3 = std::array::from_fn(|_| rng.uniform(-reach, reach));
        json!({"type": "sphere", "p": p, "r": rng.uniform(0.02, 0.08)})
    } else {
        let half: Vec3 = std::array::from_fn(|_| rng.uniform(0.02, 0.1));
        json!({"type": "box", "X": pose_json(&rng.pose(reach)), "half": half})
    }
}

/// A random tree of revolute, prismatic and weld joints with arbitrary axes, with objects around.
pub fn random_snapshot(rng: &mut Rng) -> Snapshot {
    let (mut bodies, mut n) = (vec![], 0);
    for b in 0..8usize {
        let parent = if b == 0 { -1 } else { rng.below(b + 1).max(b.saturating_sub(2)) as i64 - 1 };
        let kind = if parent < 0 { rng.below(3) } else { rng.below(4) };
        let joint = if kind == 3 {
            json!({"type": "weld"})
        } else {
            n += 1;
            let kind = if kind == 2 { "prismatic" } else { "revolute" };
            json!({"type": kind, "axis": rng.unit(), "q": n - 1})
        };
        let (pf, mc) = (rng.pose(0.2), rng.pose(0.05));
        let shapes: Vec<Value> = (0..rng.below(3)).map(|_| shape_json(rng, 0.1)).collect();
        bodies.push(json!({"name": format!("b{b}"), "parent": parent, "joint": joint,
            "X_PF": pose_json(&pf), "X_MC": pose_json(&mc), "hop": norm(pf.p) + norm(mc.p),
            "shapes": shapes}));
    }
    let pairs: Vec<[usize; 2]> = (0..8).flat_map(|a| (a + 2..8).map(move |b| [a, b])).collect();
    let objects: Vec<Value> = (0..4)
        .map(|k| {
            let mut x = rng.pose(0.6);
            x.p[k % 3] += if k % 2 == 0 { 0.5 } else { -0.5 };
            json!({"name": format!("o{k}"), "X_WO": pose_json(&x),
                "shapes": [shape_json(rng, 0.1), shape_json(rng, 0.1)], "ignored_links": ["b0"]})
        })
        .collect();
    let text = json!({"version": 1, "n": n, "bodies": bodies, "body_pairs": pairs,
        "objects": objects});
    serde_json::from_value(text).unwrap()
}

/// Two random shapes, without labels.
pub fn held_shapes(rng: &mut Rng) -> Vec<Placed> {
    let specs = json!([shape_json(rng, 0.1), shape_json(rng, 0.1)]);
    let specs: Vec<ShapeSpec> = serde_json::from_value(specs).unwrap();
    // The scene names the first object it is given without a name `object4`.
    Placed::read_all(&specs, "object4").unwrap()
}
