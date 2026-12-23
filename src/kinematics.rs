//! Forward kinematics and point Jacobians.

use crate::geometry::{add, cross, dot, mul, sub, Transform, Vec3};
use crate::model::RobotModel;

impl RobotModel {
    /// The world poses of the frames: 0 the world, `k + 1` mover `k`.
    pub fn poses(&self, q: &[f64], out: &mut Vec<Transform>) {
        out.clear();
        out.push(Transform::IDENTITY);
        for m in &self.movers {
            let x = m.relative(q[m.q]);
            out.push(if m.parent == 0 { x } else { out[m.parent].compose(&x) });
        }
    }

    /// `out[j] += sign n . dp/dq_j` for the coordinates `j` in `mask`, `p` a world point fixed on a
    /// body those coordinates move.
    pub fn add_jacobian(
        &self,
        poses: &[Transform],
        mask: u64,
        p: Vec3,
        n: Vec3,
        sign: f64,
        out: &mut [f64],
    ) {
        for (k, m) in self.movers.iter().enumerate() {
            if mask >> m.q & 1 == 0 {
                continue;
            }
            let x = &poses[k + 1];
            let axis = mul(&x.r, m.axis);
            let v =
                if m.revolute { cross(axis, sub(p, add(mul(&x.r, m.origin), x.p))) } else { axis };
            out[m.q] += sign * dot(n, v);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{random_snapshot, Rng};

    #[test]
    fn jacobian_matches_finite_differences() {
        let mut rng = Rng::new(2);
        let mut poses = vec![];
        for _ in 0..200 {
            let model = RobotModel::new(&random_snapshot(&mut rng)).unwrap();
            let q: Vec<f64> = (0..model.n).map(|_| rng.uniform(-2.0, 2.0)).collect();
            for body in &model.bodies {
                let local: Vec3 = std::array::from_fn(|_| rng.uniform(-0.3, 0.3));
                let mut at = |q: &[f64]| {
                    model.poses(q, &mut poses);
                    poses[body.frame].compose(&body.x).apply(local)
                };
                let n = rng.unit();
                let fd: Vec<f64> = (0..model.n)
                    .map(|j| {
                        let (mut hi, mut lo) = (q.clone(), q.clone());
                        hi[j] += 1e-5;
                        lo[j] -= 1e-5;
                        dot(n, sub(at(&hi), at(&lo))) / 2e-5
                    })
                    .collect();
                let p = at(&q);
                let mut jac = vec![0.0; model.n];
                model.add_jacobian(&poses, body.mask, p, n, 1.0, &mut jac);
                for (a, b) in jac.iter().zip(&fd) {
                    assert!((a - b).abs() < 1e-8, "{a} {b}");
                }
                poses[body.frame].check().unwrap();
            }
        }
    }

    /// The chain written out with the axis-angle rotation, against the folded movers.
    #[test]
    fn rotation_about_an_arbitrary_axis() {
        let text = r#"{"version": 1, "n": 1, "body_pairs": [], "objects": [], "bodies": [
            {"name": "a", "parent": -1, "joint": {"type": "revolute", "axis": [0, 1, 0], "q": 0},
             "X_PF": {"R": [1,0,0,0,1,0,0,0,1], "p": [1, 0, 0]},
             "X_MC": {"R": [1,0,0,0,1,0,0,0,1], "p": [0, 0, 2]}, "hop": 3.0, "shapes": []}]}"#;
        let model = RobotModel::new(&serde_json::from_str(text).unwrap()).unwrap();
        let mut poses = vec![];
        model.poses(&[0.3], &mut poses);
        let (s, c) = 0.3f64.sin_cos();
        let want = [1.0 + 2.0 * s, 0.0, 2.0 * c];
        assert!((0..3).all(|i| (poses[1].p[i] - want[i]).abs() < 1e-15));
    }
}
