//! What a cut builder asks of a constraint `c(q) > 0`, and collision avoidance as one.

use rayon::prelude::*;

use crate::certify::{certify_curve, EdgeCheck};
use crate::scene::{Pair, Posed, Scene};

/// A pair gradient no longer than this (m/rad) is rounding, not a direction.
pub const ZERO_GRADIENT: f64 = 1e-9;

/// The constraint at one configuration.
#[derive(Clone, Debug)]
pub struct Witness {
    pub value: f64,
    /// The unit gradient, zero where the constraint does not change; `None` if it has none to give.
    pub gradient: Option<Vec<f64>>,
    /// The coordinates the value may depend on, as bits.
    pub active_mask: u64,
}

pub trait ConstraintOracle: Sync {
    /// The number of coordinates.
    fn dim(&self) -> usize;

    fn value(&self, q: &[f64]) -> f64;

    fn is_free(&self, q: &[f64]) -> bool {
        self.value(q) > 0.0
    }

    fn eval_witness(&self, q: &[f64]) -> Witness;

    /// Decide a whole Bezier curve, given by its control points.
    fn certify_curve(&self, points: &[Vec<f64>]) -> EdgeCheck;

    /// Decide the whole straight edge from `q0` to `q1`.
    fn certify_edge(&self, q0: &[f64], q1: &[f64]) -> EdgeCheck {
        self.certify_curve(&[q0.to_vec(), q1.to_vec()])
    }

    /// Every edge of a path of knots, on the current `rayon` pool.
    fn certify_path(&self, knots: &[Vec<f64>]) -> Vec<EdgeCheck> {
        let edges = knots.par_windows(2).with_max_len(1);
        edges.map(|e| self.certify_curve(e)).collect()
    }
}

impl Scene {
    /// The smallest signed distance and its pair, the first on a tie; `None` without candidates.
    pub fn deepest(&self, posed: &mut Posed, q: &[f64]) -> Option<(f64, Pair)> {
        posed.set(self, q);
        let best = std::cell::Cell::new(self.still);
        let limit = || best.get().map_or(f64::INFINITY, |b| b.0);
        for g in (0..self.groups.len()).filter(|&g| self.groups[g].xor != 0) {
            self.near_pairs(posed, g, limit, |posed, pair, lower| {
                let d = posed.distance(self, pair, lower);
                let first = best.get().is_none_or(|(b, p)| d < b || d == b && pair.index < p.index);
                if first {
                    best.set(Some((d, pair)));
                }
            });
        }
        best.get()
    }
}

impl ConstraintOracle for Scene {
    fn dim(&self) -> usize {
        self.robot.n
    }

    /// The smallest signed distance over the candidate pairs; infinite without any.
    fn value(&self, q: &[f64]) -> f64 {
        self.deepest(&mut Posed::default(), q).map_or(f64::INFINITY, |b| b.0)
    }

    fn is_free(&self, q: &[f64]) -> bool {
        if self.still.is_some_and(|(d, _)| d <= 0.0) {
            return false;
        }
        let mut posed = Posed::default();
        posed.set(self, q);
        let hit = std::cell::Cell::new(false);
        for g in (0..self.groups.len()).filter(|&g| self.groups[g].xor != 0) {
            self.near_pairs(
                &mut posed,
                g,
                || 0.0,
                |posed, pair, lower| {
                    if !hit.get() && posed.distance(self, pair, lower) <= 0.0 {
                        hit.set(true);
                    }
                },
            );
            if hit.get() {
                return false;
            }
        }
        true
    }

    fn eval_witness(&self, q: &[f64]) -> Witness {
        let mut posed = Posed::default();
        let mut gradient = vec![0.0; self.robot.n];
        let Some((value, pair)) = self.deepest(&mut posed, q) else {
            return Witness { value: f64::INFINITY, gradient: Some(gradient), active_mask: 0 };
        };
        let group = &self.groups[pair.group as usize];
        let contact = posed.contact(self, pair);
        self.add_gradient(&posed, group, &contact, &mut gradient);
        let len = gradient.iter().map(|g| g * g).sum::<f64>().sqrt();
        let scale = if len > ZERO_GRADIENT { 1.0 / len } else { 0.0 };
        gradient.iter_mut().for_each(|g| *g *= scale);
        Witness { value, gradient: Some(gradient), active_mask: group.active }
    }

    fn certify_curve(&self, points: &[Vec<f64>]) -> EdgeCheck {
        certify_curve(self, points)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{random_snapshot, Rng};

    #[test]
    fn gradients_match_finite_differences() {
        let mut rng = Rng::new(5);
        let (mut posed, mut checked) = (Posed::default(), 0);
        for _ in 0..300 {
            let scene = Scene::new(&random_snapshot(&mut rng)).unwrap();
            let n = scene.dim();
            let q: Vec<f64> = (0..n).map(|_| rng.uniform(-1.0, 1.0)).collect();
            let every: Vec<Pair> = (0..scene.groups.len()).flat_map(|g| scene.pairs(g)).collect();
            posed.set(&scene, &q);
            let brute =
                every.iter().map(|&p| posed.contact(&scene, p).d).fold(f64::INFINITY, f64::min);
            let w = scene.eval_witness(&q);
            // Some of these robots have no shapes, and then both are infinite.
            assert!(w.value == brute || (w.value - brute).abs() < 1e-12, "{} {brute}", w.value);
            assert_eq!(scene.is_free(&q), brute > 0.0);
            for pair in every {
                let c = {
                    posed.set(&scene, &q);
                    posed.contact(&scene, pair)
                };
                let mut grad = vec![0.0; n];
                scene.add_gradient(&posed, &scene.groups[pair.group as usize], &c, &mut grad);
                let mut slope = |j: usize, h: f64| {
                    let mut at = |h: f64| {
                        let mut x = q.clone();
                        x[j] += h;
                        posed.set(&scene, &x);
                        posed.contact(&scene, pair).d
                    };
                    (at(h) - at(-h)) / (2.0 * h)
                };
                for (j, g) in grad.iter().enumerate() {
                    let (fine, coarse) = (slope(j, 1e-6), slope(j, 2e-6));
                    // Skip the few pairs whose closest features change within the step.
                    if c.unique && (fine - coarse).abs() < 1e-8 {
                        assert!((g - fine).abs() < 1e-6, "{} {fine} {c:?}", g);
                        checked += 1;
                    }
                }
            }
        }
        assert!(checked > 50_000, "{checked}");
    }
}
