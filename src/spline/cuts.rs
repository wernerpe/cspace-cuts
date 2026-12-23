//! The cuts of a rejected spline.
//!
//! Each run of segments that are not free gives one hit and at most one cut: a plane through the
//! witness, held on the hit segment, and up to two wings on which it turns, linearly in the curve's
//! parameter, into a plane made for a junction further along.

use rayon::prelude::*;

use super::boundary::Boundary;
use super::curve::{
    bezier, distinct, junction, moving, part_weights, point, point_row, points, same_plane,
    segments, Plane, Row, Spline,
};
use crate::certify::EdgeCheck;
use crate::cutbuilder::normal::{choose, minus_gradient};
use crate::cutbuilder::{dot, margin, mix, witness, Handled, Hit, Kind, NoCut, Normal, Wing};
use crate::cutbuilder::{EPS_CAP, M_MIN, TOL};
use crate::oracle::ConstraintOracle;

/// The most segments a wing spans.
const REACH: usize = 3;
/// A wing whose normal has a smaller product with the core's is left out.
const GUARD: f64 = -1e-3;
/// The parts of the hit segment tried, by width, when no plane through the witness clears all of it.
const SPLITS: [f64; 3] = [0.5, 0.25, 0.125];

/// What is done with a hit whose witness is in, or too close to, the hull of its segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arm {
    /// No cut.
    Plain,
    /// A cut on a part of the segment around the hit.
    StallSplit,
}

impl Arm {
    pub fn parse(name: &str) -> Result<Arm, String> {
        match name {
            "C2-TV_lerp-h3" => Ok(Arm::Plain),
            "C2-TV_lerp-h3-stallsplit" => Ok(Arm::StallSplit),
            _ => Err(format!("there is no spline arm called {name:?}")),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Cut {
    pub segment: usize,
    pub w: Vec<f64>,
    /// Unit, from the free side to the constraint.
    pub a: Vec<f64>,
    pub eps: f64,
    pub normal: Kind,
    /// The part of the segment the core holds on, and which of its control points carry a row.
    pub part: [f64; 2],
    pub points: Vec<usize>,
    /// The rows of the wings, without any of the core's.
    pub wings: Vec<Row>,
}

impl Cut {
    pub fn plane(&self) -> Plane {
        Plane { a: self.a.clone(), b: -dot(&self.a, &self.w) }
    }

    fn core_rows(&self) -> Vec<Row> {
        let (weights, plane) = (part_weights(self.part), self.plane());
        let row = |&i: &usize| point_row(self.segment, &weights[i], &plane, self.eps);
        self.points.iter().map(row).collect()
    }

    /// The smallest slack of its rows at a spline; negative when one is violated.
    pub fn slack(&self, b: &Spline) -> f64 {
        let at = points(b, self.segment, &part_weights(self.part));
        let core = self.points.iter().map(|&i| margin(&self.a, &self.w, &at[i]));
        core.chain(self.wings.iter().map(|r| r.margin(b))).fold(f64::INFINITY, f64::min) - self.eps
    }
}

/// Every distinct row of the cuts, in the order the optimizer gets them.
pub fn rows(cuts: &[Cut]) -> Vec<Row> {
    let all = cuts.iter().flat_map(|c| c.core_rows().into_iter().chain(c.wings.iter().cloned()));
    distinct(all.collect())
}

/// Check every segment, side by side.
pub fn certify(oracle: &impl ConstraintOracle, b: &Spline) -> Vec<EdgeCheck> {
    let all = (0..segments(b)).into_par_iter().with_max_len(1);
    all.map(|k| oracle.certify_curve(&bezier(b, k))).collect()
}

/// The cuts of a candidate whose segments were checked, against the incumbent `inc`, added to those
/// in force. The hits depend on the two curves alone, so they are built side by side.
pub fn reject(
    oracle: &impl ConstraintOracle,
    arm: Arm,
    ends: &Boundary,
    inc: &Spline,
    cand: &Spline,
    checks: &[EdgeCheck],
    cuts: &mut Vec<Cut>,
) -> Vec<Handled> {
    let runs = witness::runs(checks);
    let built: Vec<_> = runs
        .par_iter()
        .with_max_len(1)
        .map(|&run| {
            let hit = witness::hit(oracle, run, |k, u| point(inc, k, u), checks);
            build(oracle, arm, ends, inc, hit)
        })
        .collect();
    let add = |(mut handled, cut): (Handled, Option<Cut>)| {
        if let Some(cut) = cut {
            if cuts.contains(&cut) {
                handled.no_cut = Some(NoCut::Duplicate);
            } else {
                handled.retracted = cut.slack(cand) < 0.0;
                cuts.push(cut);
            }
        }
        handled
    };
    built.into_iter().map(add).collect()
}

/// The part of width `width` around `u`, cut off at the ends of the segment.
fn around(u: f64, width: f64) -> [f64; 2] {
    [(u - 0.5 * width).max(0.0), (u + 0.5 * width).min(1.0)]
}

fn build(
    oracle: &impl ConstraintOracle,
    arm: Arm,
    ends: &Boundary,
    inc: &Spline,
    hit: Hit,
) -> (Handled, Option<Cut>) {
    let k = hit.edge;
    let gradient = minus_gradient(oracle, &hit.w);
    // The normal that clears the control points of a part, and their smallest margin under it.
    let attempt = |part: [f64; 2]| -> (Normal, Option<f64>) {
        let refs = points(inc, k, &part_weights(part));
        let normal = choose(gradient.clone(), &hit.w, &refs);
        let margins = |a: &Vec<f64>| refs.iter().map(|x| margin(a, &hit.w, x)).collect::<Vec<_>>();
        let m_ref = normal.a.as_ref().map(|a| margins(a).into_iter().fold(f64::INFINITY, f64::min));
        (normal, m_ref)
    };
    let (mut part, mut width) = ([0.0, 1.0], 1.0);
    let (mut normal, mut m_ref) = attempt(part);
    if arm == Arm::StallSplit && normal.a.is_none() {
        for trial in SPLITS {
            let (n, m) = attempt(around(hit.lam, trial));
            if m.is_some_and(|m| m >= M_MIN) {
                (part, width, normal, m_ref) = (around(hit.lam, trial), trial, n, m);
                break;
            }
        }
    }
    let no_cut =
        normal.no_cut.or(m_ref.filter(|m| m.is_nan() || *m < M_MIN).map(|_| NoCut::Reference));
    let mut handled =
        Handled { hit, normal, width, m_ref, no_cut, wings: vec![], retracted: false };
    let (Some(a), Some(m_ref), None) = (handled.normal.a.clone(), m_ref, no_cut) else {
        return (handled, None);
    };
    let mut cut = Cut {
        segment: k,
        w: handled.hit.w.clone(),
        a,
        eps: EPS_CAP.min(0.5 * m_ref),
        normal: handled.normal.kind,
        part,
        points: vec![],
        wings: vec![],
    };
    let (weights, plane) = (part_weights(part), cut.plane());
    let holds = |i: &usize| !ends.is_constant(&point_row(k, &weights[*i], &plane, cut.eps));
    cut.points = (0..4).filter(holds).collect();
    let last = segments(inc);
    let (left, right) = (k.saturating_sub(REACH), last.min(k + 1 + REACH));
    let mut turning = vec![];
    for (inner, outer) in [(k, left), (k + 1, right)] {
        handled.wings.push(wing(oracle, &handled.hit, inc, &cut, [inner, outer], &mut turning));
    }
    let core = cut.core_rows();
    cut.wings = distinct(turning);
    cut.wings.retain(|r| !core.contains(r) && !ends.is_constant(r));
    (handled, Some(cut))
}

/// The wing between the junctions `inner`, an end of the core's segment, and `outer`. Its rows go
/// to `rows`.
fn wing(
    oracle: &impl ConstraintOracle,
    hit: &Hit,
    inc: &Spline,
    cut: &Cut,
    [inner, outer]: [usize; 2],
    rows: &mut Vec<Row>,
) -> Wing {
    let knots = [inner.min(outer), inner.max(outer)];
    let mut wing = Wing { knots, skip: None, normal: None, edges: 0, cross_omitted: 0 };
    if inner == outer {
        wing.skip = Some(NoCut::End);
        return wing;
    }
    // The outer plane: through the crossing on the chord from the outer junction, for it alone.
    let p = junction(inc, outer);
    let w = witness::crossing(oracle, &p, hit);
    let normal = choose(minus_gradient(oracle, &w), &w, &[&p]);
    let Some(a_w) = normal.a else {
        wing.skip = normal.no_cut;
        return wing;
    };
    wing.normal = Some(normal.kind);
    if dot(&a_w, &cut.a) < GUARD {
        wing.skip = Some(NoCut::Opposed);
        return wing;
    }
    let (b_w, core) = (-dot(&a_w, &w), cut.plane());
    let plane = |j: usize| {
        let u = j.abs_diff(outer) as f64 / inner.abs_diff(outer) as f64;
        Plane { a: mix(u, &a_w, &core.a), b: (1.0 - u) * b_w + u * core.b }
    };
    let mut j = inner;
    while j != outer {
        let next = if outer > inner { j + 1 } else { j - 1 };
        let k = j.min(next);
        let (start, end) = (plane(k), plane(k + 1));
        let held = moving(k, &start, &end, cut.eps);
        // The incumbent must satisfy every one of them, or the wing ends here.
        if held.iter().any(|row| row.margin(inc) - cut.eps < -TOL) {
            break;
        }
        wing.edges += 1;
        wing.cross_omitted += same_plane(&start, &end) as usize;
        rows.extend(held);
        j = next;
    }
    wing
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cutbuilder::tests::Balls;
    use crate::spline::curve::tests::vector;
    use crate::testing::Rng;

    fn random(rng: &mut Rng, n: usize, idle: usize, spread: f64) -> Vec<Vec<f64>> {
        let (a, b) = (vector(rng, n), vector(rng, n));
        let mut point = |i: usize| {
            let mut p = mix(i as f64 / 9.0, &a, &b);
            p[..n - idle].iter_mut().for_each(|x| *x += rng.uniform(-spread, spread));
            p
        };
        (0..10).map(&mut point).collect()
    }

    /// Whatever the curves: the incumbent satisfies every row, a cut excludes the hit, and nothing
    /// depends on the number of threads. The stall split changes only the hits that got no cut, and
    /// gives those a cut on a part of the segment.
    #[test]
    fn cuts_keep_the_incumbent_and_exclude_the_hit() {
        let mut rng = Rng::new(25);
        let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let (mut made, mut wings, mut blends, mut split, mut inside) = (0, 0, 0, 0, 0);
        for trial in 0..6000 {
            let dims = 2 + trial % 2;
            let n = dims + 1;
            let ball = |rng: &mut Rng| (vector(rng, dims), rng.uniform(0.01, 0.3));
            let mut balls: Vec<_> = (0..4).map(|_| ball(&mut rng)).collect();
            let spread = [0.1, 0.5][trial % 4 / 2];
            let inc = random(&mut rng, n, 1, spread);
            let mut cand = random(&mut rng, n, 1, 0.1);
            if trial % 4 == 3 {
                // A small ball in the bend of a segment, and the incumbent pulled into it.
                let q = bezier(&inc, 4);
                let (mid, chord) = (point(&inc, 4, 0.5), mix(0.5, &q[0], &q[3]));
                let c = mix(rng.uniform(0.2, 1.2), &mid, &chord);
                let far = crate::cutbuilder::norm(&crate::cutbuilder::sub(&c, &mid));
                balls = vec![(c[..dims].to_vec(), rng.uniform(0.1, 0.9) * far)];
                cand = inc.clone();
                for p in &mut cand[5..7] {
                    p.iter_mut().zip(c.iter().zip(&mid)).for_each(|(p, (c, m))| *p += c - m);
                }
            }
            let oracle = Balls { n, dims, balls, gradient: true };
            let (own, checks) = (certify(&oracle, &inc), certify(&oracle, &cand));
            if own.iter().any(|c| c.witness.is_some()) {
                continue;
            }
            let ends = Boundary::at_rest(&bezier(&inc, 0)[0], &bezier(&inc, 6)[3], 7);
            let run = |arm: Arm| {
                let mut cuts = vec![];
                let hits = reject(&oracle, arm, &ends, &inc, &cand, &checks, &mut cuts);
                (hits, cuts)
            };
            let ((plain, plain_cuts), (hits, cuts)) = (run(Arm::Plain), run(Arm::StallSplit));
            assert_eq!(one.install(|| run(Arm::StallSplit)).1, cuts);
            for (p, h) in plain.iter().zip(&hits) {
                let find = |cuts: &[Cut]| cuts.iter().find(|c| c.w == h.hit.w).cloned();
                if p.no_cut.is_none() {
                    assert_eq!(find(&plain_cuts), find(&cuts));
                    assert!(h.width == 1.0);
                    continue;
                }
                inside += (p.no_cut == Some(NoCut::NoDirection)) as usize;
                assert!(p.normal.no_cut.is_some() && p.width == 1.0);
                if let Some(cut) = find(&cuts) {
                    split += 1;
                    assert!(SPLITS.contains(&h.width) && cut.part != [0.0, 1.0]);
                    assert!(cut.part[0] <= h.hit.lam && h.hit.lam <= cut.part[1]);
                }
            }
            for cut in &cuts {
                assert!((dot(&cut.a, &cut.a) - 1.0).abs() < 1e-12 && cut.a[dims] == 0.0);
                assert!(cut.slack(&inc) >= -TOL, "{}", cut.slack(&inc));
                let hit = hits.iter().find(|h| h.hit.w == cut.w).unwrap();
                assert!(margin(&cut.a, &cut.w, &hit.hit.q_col) <= 1e-12);
                // The core holds on its part, in between its rows as well.
                let (plane, [u0, u1]) = (cut.plane(), cut.part);
                for i in 0..=20 {
                    let q = point(&inc, cut.segment, u0 + (u1 - u0) * i as f64 / 20.0);
                    assert!(dot(&plane.a, &q) + plane.b <= -cut.eps + 1e-12);
                }
                blends += (cut.normal == Kind::Blend) as usize;
                made += 1;
            }
            wings += hits.iter().flat_map(|h| &h.wings).filter(|w| w.edges > 0).count();
            assert!(rows(&cuts).iter().all(|r| r.margin(&inc) >= r.eps - 2.0 * TOL));
            // The same candidate again adds nothing.
            let mut again = cuts.clone();
            let hits = reject(&oracle, Arm::StallSplit, &ends, &inc, &cand, &checks, &mut again);
            assert!(again.len() == cuts.len() && hits.iter().all(|h| h.no_cut.is_some()));
        }
        assert!(
            made > 1500 && wings > 500 && blends > 100 && split > 100 && inside > 50,
            "{made} {wings} {blends} {split} {inside}"
        );
    }
}
