//! Adaptive certification of a piece of a path, a Bezier curve of any degree (1 is a straight
//! edge), with the decisions of `continuous-collision`.
//!
//! The piece is halved recursively. At a node's midpoint a pair with signed distance `phi` is settled
//! on the whole node when `phi` exceeds how far the pair can move from there, the sum over joints of
//! reach times the distance of the node's furthest control point from the midpoint. The verdict is
//!
//! * `Free`: every pair is settled everywhere, a proof;
//! * `Colliding`: some pair has `phi < -TAU`; the earliest such configuration found;
//! * `Inconclusive`: a pair is undecided on a node too short to matter; the earliest such midpoint.

use crate::scene::{Pair, Posed, Scene};

/// The accuracy charged to a signed distance (m).
pub const TAU: f64 = 1e-6;
/// A node on which a pair travels at most this far (m) is not split for it.
pub const RESOLUTION: f64 = 1e-6;
/// Room for rounding in the bounds (m).
const SLACK: f64 = 1e-9;
/// A coordinate that varies by at most this much on an edge counts as constant; the motion it could
/// still cause is charged to every bound.
const CONSTANT: f64 = 1e-7;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Free,
    Colliding,
    Inconclusive,
}

#[derive(Clone, Debug)]
pub struct EdgeCheck {
    pub verdict: Verdict,
    /// Where on the piece, in `[0, 1]`, and the configuration there, unless free.
    pub witness: Option<(f64, Vec<f64>)>,
    /// Nodes visited; the two ends are not counted.
    pub nodes: usize,
}

#[inline]
fn settled(phi: f64, bound: f64) -> bool {
    phi - TAU - bound > SLACK
}

#[inline]
fn violates(phi: f64) -> bool {
    phi + TAU < 0.0
}

/// The earliest configuration recorded.
#[derive(Default)]
struct Earliest(Option<(f64, Vec<f64>)>);

impl Earliest {
    fn time(&self) -> f64 {
        self.0.as_ref().map_or(f64::INFINITY, |w| w.0)
    }

    fn record(&mut self, s: f64, q: &[f64]) {
        if s < self.time() {
            self.0 = Some((s, q.to_vec()));
        }
    }
}

/// A sub-interval and its undecided pairs, a range of the shared stack of pairs. The root's are
/// every pair that moves, not listed.
struct Node {
    s: [f64; 2],
    /// Its control points, one after the other.
    points: Vec<f64>,
    pairs: Option<(usize, usize)>,
}

/// De Casteljau at 1/2: the control points of the two halves. The first of the right half is the
/// midpoint.
fn halves(points: &[f64], n: usize) -> [Vec<f64>; 2] {
    let (mut left, mut right) = (points.to_vec(), points.to_vec());
    let degree = points.len() / n - 1;
    for r in 1..=degree {
        for i in 0..(degree - r + 1) * n {
            right[i] = 0.5 * (right[i] + right[i + n]);
        }
        left[r * n..(r + 1) * n].copy_from_slice(&right[..n]);
    }
    [left, right]
}

/// Decide the Bezier curve with the given control points, at least two.
pub fn certify_curve(scene: &Scene, points: &[Vec<f64>]) -> EdgeCheck {
    let n = scene.robot.n;
    let (q0, q1) = (&points[0][..], &points[points.len() - 1][..]);
    let over = |j: usize, pick: fn(f64, f64) -> f64| {
        points[1..].iter().fold(points[0][j], |x, p| pick(x, p[j]))
    };
    let mut moving = 0u64;
    let mut span = vec![0.0; n];
    for (j, span) in span.iter_mut().enumerate() {
        let s = over(j, f64::max) - over(j, f64::min);
        if s <= CONSTANT {
            *span = s;
        } else {
            moving |= 1 << j;
        }
    }
    let abs_max: Vec<f64> =
        (0..n).map(|j| over(j, f64::max).abs().max(over(j, f64::min).abs())).collect();
    let mut bounds = vec![];
    scene.motion_bounds(&abs_max, &mut bounds);
    let travel = |g: usize, w: &[f64]| -> f64 {
        bounds[g * n..(g + 1) * n].iter().zip(w).map(|(l, w)| l * w).sum()
    };
    // What the constant coordinates can still do.
    let residual: Vec<f64> = (0..scene.groups.len()).map(|g| travel(g, &span)).collect();
    let moves = |g: usize| scene.groups[g].xor & moving != 0;

    let mut posed = Posed::default();
    let (mut hit, mut graze) = (Earliest::default(), Earliest::default());
    let mut nodes = 0;

    // The ends, which midpoints only approach. A pair that does not move on this edge is decided
    // here once and for all, one that never moves was measured with the scene.
    if let Some((phi, _)) = scene.still {
        if violates(phi) {
            hit.record(0.0, q0);
        } else if !settled(phi, 0.0) {
            graze.record(0.0, q0);
        }
    }
    for (s, q) in [(0.0, q0), (1.0, q1)] {
        if hit.time() <= s {
            break;
        }
        posed.set(scene, q);
        for g in 0..scene.groups.len() {
            let still = !moves(g);
            if scene.groups[g].xor == 0 || still && s > 0.0 {
                continue;
            }
            let limit = if still { residual[g] + TAU + SLACK } else { 0.0 };
            scene.near_pairs(
                &mut posed,
                g,
                || limit,
                |posed, pair, lower| {
                    let phi = posed.distance(scene, pair, lower);
                    if violates(phi) {
                        hit.record(s, q);
                    } else if still && !settled(phi, residual[g]) {
                        graze.record(s, q);
                    }
                },
            );
        }
    }

    // Depth first, left before right, so the first violation found prunes the most.
    let mut pairs: Vec<Pair> = vec![];
    let mut stack = vec![];
    if (0..scene.groups.len()).any(moves) {
        stack.push(Node { s: [0.0, 1.0], points: points.concat(), pairs: None });
    }
    let mut group_travel = vec![(0, 0.0); scene.groups.len()];
    while let Some(node) = stack.pop() {
        // Both children read the same range, which lies below everything pushed since.
        pairs.truncate(node.pairs.map_or(0, |(_, end)| end));
        let [lo, hi] = node.s;
        if lo >= hit.time() {
            continue;
        }
        nodes += 1;
        let [left, right] = halves(&node.points, n);
        let mid = &right[..n];
        let s = 0.5 * (lo + hi);
        let shortest = !(s > lo && s < hi);
        let w: Vec<f64> = (0..n)
            .map(|j| {
                if moving >> j & 1 == 0 {
                    0.0
                } else {
                    let off = node.points[j..].iter().step_by(n).map(|x| (x - mid[j]).abs());
                    off.fold(0.0, f64::max)
                }
            })
            .collect();
        posed.set(scene, mid);

        let start = pairs.len();
        let mut decide =
            |posed: &mut Posed, pair: Pair, lower: f64, travel: f64, pairs: &mut Vec<Pair>| {
                let bound = residual[pair.group as usize] + travel;
                if settled(lower, bound) {
                    return;
                }
                let phi = posed.distance(scene, pair, lower);
                let floor = shortest || travel <= RESOLUTION;
                if violates(phi) {
                    hit.record(s, mid);
                } else if settled(phi, bound) {
                    return;
                } else if floor {
                    graze.record(s, mid);
                }
                if !floor {
                    pairs.push(pair);
                }
            };
        match node.pairs {
            None => {
                for g in (0..scene.groups.len()).filter(|&g| moves(g)) {
                    let t = travel(g, &w);
                    let limit = residual[g] + t + TAU + SLACK;
                    scene.near_pairs(
                        &mut posed,
                        g,
                        || limit + SLACK,
                        |posed, pair, lower| decide(posed, pair, lower, t, &mut pairs),
                    );
                }
            }
            Some((first, end)) => {
                for k in first..end {
                    let pair = pairs[k];
                    let g = pair.group as usize;
                    if group_travel[g].0 != nodes {
                        group_travel[g] = (nodes, travel(g, &w));
                    }
                    let lower = posed.lower_bound(scene, pair);
                    decide(&mut posed, pair, lower, group_travel[g].1, &mut pairs);
                }
            }
        }
        if pairs.len() > start {
            let range = Some((start, pairs.len()));
            stack.push(Node { s: [s, hi], points: right, pairs: range });
            stack.push(Node { s: [lo, s], points: left, pairs: range });
        }
    }

    let (verdict, witness) = match (hit.0, graze.0) {
        (Some(w), _) => (Verdict::Colliding, Some(w)),
        (None, Some(w)) => (Verdict::Inconclusive, Some(w)),
        (None, None) => (Verdict::Free, None),
    };
    EdgeCheck { verdict, witness, nodes }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::oracle::ConstraintOracle;
    use crate::testing::{random_snapshot, Rng};

    #[test]
    fn verdicts_agree_with_dense_sampling() {
        let mut rng = Rng::new(6);
        let mut count = [0; 3];
        for k in 0..400 {
            let mut scene = Scene::new(&random_snapshot(&mut rng)).unwrap();
            if k % 4 > 1 {
                scene.set_world_padding(0.02).unwrap();
                scene.set_self_padding(0.005).unwrap();
            }
            let n = scene.dim();
            for _ in 0..5 {
                let q0: Vec<f64> = (0..n).map(|_| rng.uniform(-1.0, 1.0)).collect();
                // Some coordinates constant, exactly or nearly.
                let reach = if k % 2 == 0 { 0.6 } else { 0.1 };
                let step = [reach, reach, 0.0, 5e-8];
                let q1: Vec<f64> =
                    q0.iter().map(|q| q + rng.uniform(-1.0, 1.0) * step[rng.below(4)]).collect();
                let at = |s: f64| -> Vec<f64> {
                    q0.iter().zip(&q1).map(|(a, b)| a + s * (b - a)).collect()
                };
                let check = scene.certify_edge(&q0, &q1);
                count[check.verdict as usize] += 1;
                let sampled = |to: f64| {
                    (0..=200)
                        .map(|i| scene.value(&at(to * i as f64 / 200.0)))
                        .fold(f64::INFINITY, f64::min)
                };
                match (check.verdict, check.witness) {
                    (Verdict::Free, None) => assert!(sampled(1.0) > 0.0),
                    (Verdict::Colliding, Some((s, q))) => {
                        assert!(scene.value(&q) < -TAU);
                        assert!(q.iter().zip(at(s)).all(|(a, b)| (a - b).abs() < 1e-14));
                        // Nothing earlier is deeper than the resolution lets through.
                        assert!(s == 0.0 || sampled(s) > -5.0 * TAU, "{s} {}", sampled(s));
                    }
                    (Verdict::Inconclusive, Some((_, q))) => {
                        assert!(scene.value(&q).abs() < 5.0 * TAU)
                    }
                    other => panic!("{other:?}"),
                }
            }
        }
        assert!(count[0] > 300 && count[1] > 300, "{count:?}");
    }

    #[test]
    fn curves_agree_with_dense_sampling() {
        let mut rng = Rng::new(12);
        let mut count = [0; 3];
        for k in 0..400 {
            let mut scene = Scene::new(&random_snapshot(&mut rng)).unwrap();
            if k % 2 == 1 {
                scene.set_world_padding(0.02).unwrap();
                scene.set_self_padding(0.005).unwrap();
            }
            let n = scene.dim();
            for _ in 0..5 {
                let reach = [0.6, 0.6, 0.1, 5e-8][rng.below(4)];
                let q: Vec<f64> = (0..n).map(|_| rng.uniform(-1.0, 1.0)).collect();
                let degree = 2 + rng.below(2);
                let points: Vec<Vec<f64>> = (0..=degree)
                    .map(|_| q.iter().map(|q| q + reach * rng.uniform(-1.0, 1.0)).collect())
                    .collect();
                let at = |s: f64| crate::cutbuilder::tests::curve_point(&points, s);
                let sampled = |to: f64| {
                    let all = (0..=200).map(|i| scene.value(&at(to * i as f64 / 200.0)));
                    all.fold(f64::INFINITY, f64::min)
                };
                let check = scene.certify_curve(&points);
                count[check.verdict as usize] += 1;
                match (check.verdict, check.witness) {
                    (Verdict::Free, None) => assert!(sampled(1.0) > 0.0),
                    (Verdict::Colliding, Some((s, q))) => {
                        assert!(scene.value(&q) < -TAU);
                        assert!(q.iter().zip(at(s)).all(|(a, b)| (a - b).abs() < 1e-14));
                        assert!(s == 0.0 || sampled(s) > -5.0 * TAU, "{s} {}", sampled(s));
                    }
                    (Verdict::Inconclusive, Some((_, q))) => {
                        assert!(scene.value(&q).abs() < 5.0 * TAU)
                    }
                    other => panic!("{other:?}"),
                }
            }
        }
        assert!(count[0] > 300 && count[1] > 300, "{count:?}");
    }

    /// A sphere that slides along a wall at a given clearance.
    #[test]
    fn near_contact() {
        let scene = |clearance: f64| {
            let text = format!(
                r#"{{"version": 1, "n": 1, "body_pairs": [], "bodies": [
                {{"name": "a", "parent": -1, "joint": {{"type": "prismatic", "axis": [1, 0, 0], "q": 0}},
                 "X_PF": {{"R": [1,0,0,0,1,0,0,0,1], "p": [0, 0, 0]}},
                 "X_MC": {{"R": [1,0,0,0,1,0,0,0,1], "p": [0, 0, 0]}}, "hop": 0.0,
                 "shapes": [{{"type": "sphere", "label": "s", "p": [0, 0, 0], "r": 0.1}}]}}],
                "objects": [{{"name": "wall", "X_WO": {{"R": [1,0,0,0,1,0,0,0,1], "p": [0, 0, -1]}},
                 "shapes": [{{"type": "box", "half": [5, 5, {}],
                 "X": {{"R": [1,0,0,0,1,0,0,0,1], "p": [0, 0, 0]}}}}]}}]}}"#,
                0.9 - clearance
            );
            Scene::new(&serde_json::from_str(&text).unwrap()).unwrap()
        };
        let verdict = |c: f64| scene(c).certify_edge(&[0.0], &[0.01]).verdict;
        assert_eq!(verdict(1e-4), Verdict::Free);
        assert_eq!(verdict(5e-6), Verdict::Free);
        assert_eq!(verdict(5e-7), Verdict::Inconclusive);
        assert_eq!(verdict(-5e-7), Verdict::Inconclusive);
        assert_eq!(verdict(-1e-5), Verdict::Colliding);
        // An edge of no length costs no node.
        assert_eq!(scene(1e-4).certify_edge(&[0.3], &[0.3]).nodes, 0);
    }
}
