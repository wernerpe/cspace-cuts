//! Cutting planes from a rejected path.
//!
//! A path has `N` edges and `N + 1` knots; the first and the last knot are fixed. [`Cutter::step`]
//! checks a candidate edge by edge. Each maximal run of edges that are not free gives one hit
//! (`witness`), one normal (`normal`) and at most one cut: a plane through the witness, with rows
//! on a window of the path (`window`) or on the hit edge and two rotating wings (`lerp`).

mod lerp;
pub(crate) mod lifecycle;
pub(crate) mod normal;
mod window;
pub(crate) mod witness;

use std::time::Instant;

use rayon::prelude::*;

use crate::certify::{EdgeCheck, Verdict};
use crate::oracle::ConstraintOracle;

pub use normal::{Kind, Normal};
pub use witness::Hit;

/// A cut is made only when its reference margin is at least this.
pub(crate) const M_MIN: f64 = 2e-7;
/// The largest offset of a cut.
pub(crate) const EPS_CAP: f64 = 1e-4;
/// The optimizer's feasibility tolerance: a point resting on a row counts as satisfying it.
pub(crate) const TOL: f64 = 1e-8;
/// A solve that shortens the duration by less than this, relative, ends a run.
pub(crate) const REL_TOL: f64 = 1e-3;

pub type Path = [Vec<f64>];

pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

pub(crate) fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

pub(crate) fn sub(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(a, b)| a - b).collect()
}

/// `(1 - s) a + s b`.
pub(crate) fn mix(s: f64, a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(a, b)| (1.0 - s) * a + s * b).collect()
}

/// `v` at unit length; zero when it is too short to have a direction.
pub(crate) fn unit(v: Vec<f64>) -> Vec<f64> {
    let len = norm(&v);
    v.iter().map(|x| if len > 1e-9 { x / len } else { 0.0 }).collect()
}

/// `a . (w - x)`: how far `x` lies on the free side of the plane through `w` with normal `a`.
pub(crate) fn margin(a: &[f64], w: &[f64], x: &[f64]) -> f64 {
    a.iter().zip(w).zip(x).map(|((a, w), x)| (w - x) * a).sum()
}

/// The point at fraction `s` of edge `k`; `s = 0` is the knot itself.
fn point(q: &Path, k: usize, s: f64) -> Vec<f64> {
    if s == 0.0 {
        q[k].clone()
    } else {
        mix(s, &q[k], &q[k + 1])
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Placement {
    /// Rows within this distance of the hit, in path parameter.
    Window(f64),
    /// A wing whose normal has a smaller product with the core's than `opposed` (or an equal one
    /// if `strict`) is left out. An edge whose two planes agree to `same_plane` has no cross row.
    Lerp { opposed: f64, strict: bool, same_plane: f64 },
}

/// How cuts are placed.
#[derive(Clone, Copy, Debug)]
pub struct Arm(Placement);

impl Arm {
    pub fn parse(name: &str) -> Result<Arm, String> {
        Ok(Arm(match name {
            "Grad-W_0.5" => Placement::Window(0.5),
            "Grad-W_1.5" => Placement::Window(1.5),
            "Grad-W_3.0" => Placement::Window(3.0),
            "Grad-W_6.0" => Placement::Window(6.0),
            "Grad-W_inf" => Placement::Window(f64::INFINITY),
            "TV_lerp-h3" => Placement::Lerp { opposed: 0.0, strict: true, same_plane: 0.0 },
            "TV_lerp-h3-ref" => Placement::Lerp { opposed: -0.5, strict: false, same_plane: 1e-6 },
            _ => return Err(format!("there is no arm called {name:?}")),
        }))
    }
}

/// `a . q_knot + b <= -eps` on the outer knot of a wing's edge; `a` is not a unit vector.
#[derive(Clone, Debug, PartialEq)]
pub struct KnotRow {
    pub knot: usize,
    pub a: Vec<f64>,
    pub b: f64,
}

/// `left . q_edge + right . q_{edge + 1} + d <= -eps`.
#[derive(Clone, Debug, PartialEq)]
pub struct CrossRow {
    pub edge: usize,
    pub left: Vec<f64>,
    pub right: Vec<f64>,
    pub d: f64,
}

/// The plane `a . (q - w) <= -eps` on the points `(edge, fraction)` of the path, and its wings.
#[derive(Clone, Debug, PartialEq)]
pub struct Cut {
    pub edge: usize,
    pub w: Vec<f64>,
    /// Unit, from the free side to the constraint.
    pub a: Vec<f64>,
    pub eps: f64,
    pub normal: Kind,
    pub points: Vec<(usize, f64)>,
    pub knot_rows: Vec<KnotRow>,
    pub cross_rows: Vec<CrossRow>,
}

impl Cut {
    pub fn b(&self) -> f64 {
        -dot(&self.a, &self.w)
    }

    /// The smallest slack of its rows at a path; negative when one is violated.
    pub fn slack(&self, q: &Path) -> f64 {
        let points = self.points.iter().map(|&(k, s)| margin(&self.a, &self.w, &point(q, k, s)));
        let knots = self.knot_rows.iter().map(|r| r.margin(q));
        let cross = self.cross_rows.iter().map(|r| r.margin(q));
        points.chain(knots).chain(cross).fold(f64::INFINITY, f64::min) - self.eps
    }
}

impl KnotRow {
    fn margin(&self, q: &Path) -> f64 {
        -(dot(&self.a, &q[self.knot]) + self.b)
    }
}

impl CrossRow {
    fn margin(&self, q: &Path) -> f64 {
        -(dot(&self.left, &q[self.edge]) + dot(&self.right, &q[self.edge + 1]) + self.d)
    }
}

/// Why a hit, or a wing, got no cut.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoCut {
    /// The reference does not differ from the witness in any active coordinate.
    NoDirection,
    /// The fallback normal's margin is too small.
    Fallback,
    /// The final normal's margin is too small.
    Reference,
    /// An equal cut is in force.
    Duplicate,
    /// A wing that spans no edge.
    End,
    /// A wing whose normal opposes the core's.
    Opposed,
}

/// One wing of a rotating cut.
#[derive(Clone, Debug)]
pub struct Wing {
    pub knots: [usize; 2],
    pub skip: Option<NoCut>,
    pub normal: Option<Kind>,
    /// Edges that got rows, and those of them without a cross row.
    pub edges: usize,
    pub cross_omitted: usize,
}

/// What became of one run of edges that are not free.
#[derive(Clone, Debug)]
pub struct Handled {
    pub hit: Hit,
    pub normal: Normal,
    /// The width of the part of the hit piece the cut is made on; 1 for all of it.
    pub width: f64,
    /// The smallest margin of the hit edge's knots under the normal.
    pub m_ref: Option<f64>,
    pub no_cut: Option<NoCut>,
    pub wings: Vec<Wing>,
    /// Whether it added a cut that the candidate violates.
    pub retracted: bool,
}

/// The outcome of one candidate.
#[derive(Clone, Debug)]
pub struct Step {
    pub edges: Vec<EdgeCheck>,
    pub free: bool,
    /// The candidate hardly improves on the incumbent. If it is not free, no cut was built.
    pub converged: bool,
    pub hits: Vec<Handled>,
    pub added: usize,
    pub dropped: usize,
    /// Wall time of the edge checks and of the rest (s).
    pub seconds: [f64; 2],
}

/// The point rows of the cuts in force, one entry per row.
#[derive(Clone, Debug, Default)]
pub struct Rows {
    pub k: Vec<usize>,
    pub lam: Vec<f64>,
    pub a: Vec<Vec<f64>>,
    pub b: Vec<f64>,
    pub eps: Vec<f64>,
}

/// The two-knot rows of the cuts in force, one entry per row.
#[derive(Clone, Debug, Default)]
pub struct Pairs {
    pub k: Vec<usize>,
    pub left: Vec<Vec<f64>>,
    pub right: Vec<Vec<f64>>,
    pub d: Vec<f64>,
    pub eps: Vec<f64>,
}

/// The cuts of one run of the outer loop.
#[derive(Clone, Debug)]
pub struct Cutter {
    arm: Arm,
    pub cuts: Vec<Cut>,
}

impl Cutter {
    pub fn new(arm: Arm) -> Cutter {
        Cutter { arm, cuts: vec![] }
    }

    /// Check `cand` against the incumbent `inc`, which must be free. A free candidate is the new
    /// incumbent, and the cuts it rests on are dropped; any other gets cuts, unless its duration
    /// is within the tolerance of the incumbent's.
    pub fn step(
        &mut self,
        oracle: &impl ConstraintOracle,
        inc: &Path,
        cand: &Path,
        t_inc: f64,
        t_cand: f64,
    ) -> Step {
        let start = Instant::now();
        let edges = oracle.certify_path(cand);
        let checked = start.elapsed().as_secs_f64();
        let free = edges.iter().all(|e| e.verdict == Verdict::Free);
        let converged = t_inc - t_cand < REL_TOL * t_inc;
        let before = self.cuts.len();
        let mut hits = vec![];
        let mut dropped = 0;
        if free {
            dropped = lifecycle::on_accept(&mut self.cuts, |c| c.slack(cand));
        } else if !converged {
            hits = self.reject(oracle, inc, cand, &edges);
        }
        let added = (self.cuts.len() + dropped).saturating_sub(before);
        let seconds = [checked, start.elapsed().as_secs_f64() - checked];
        Step { edges, free, converged, hits, added, dropped, seconds }
    }

    /// One hit per run. They depend on nothing but the two paths, so they are built side by side;
    /// their cuts go in one by one, in path order.
    fn reject(
        &mut self,
        oracle: &impl ConstraintOracle,
        inc: &Path,
        cand: &Path,
        edges: &[EdgeCheck],
    ) -> Vec<Handled> {
        let arm = self.arm;
        let runs = witness::runs(edges);
        let built: Vec<_> =
            runs.par_iter().with_max_len(1).map(|&r| build(oracle, arm, inc, edges, r)).collect();
        let add = |(mut handled, cut): (Handled, Option<Cut>)| {
            if let Some(cut) = cut {
                if self.cuts.contains(&cut) {
                    handled.no_cut = Some(NoCut::Duplicate);
                } else {
                    handled.retracted = cut.slack(cand) < 0.0;
                    self.cuts.push(cut);
                }
            }
            handled
        };
        built.into_iter().map(add).collect()
    }

    /// Every distinct point row, in the lexicographic order of `(k, lam, a, b, eps)`.
    pub fn rows(&self) -> Rows {
        let mut all = vec![];
        for c in &self.cuts {
            all.extend(c.points.iter().map(|&(k, s)| row(k, &[&[s], &c.a, &[c.b(), c.eps]])));
            all.extend(c.knot_rows.iter().map(|r| row(r.knot, &[&[0.0], &r.a, &[r.b, c.eps]])));
        }
        let mut out = Rows::default();
        for r in distinct(all) {
            let n = r.len() - 4;
            out.k.push(r[0] as usize);
            out.lam.push(r[1]);
            out.a.push(r[2..2 + n].to_vec());
            out.b.push(r[2 + n]);
            out.eps.push(r[3 + n]);
        }
        out
    }

    /// Every distinct two-knot row, in the lexicographic order of `(k, left, right, d, eps)`.
    pub fn pairs(&self) -> Pairs {
        let of = |c: &Cut, r: &CrossRow| row(r.edge, &[&r.left, &r.right, &[r.d, c.eps]]);
        let all = self.cuts.iter().flat_map(|c| c.cross_rows.iter().map(move |r| of(c, r)));
        let mut out = Pairs::default();
        for r in distinct(all.collect()) {
            let n = (r.len() - 3) / 2;
            out.k.push(r[0] as usize);
            out.left.push(r[1..1 + n].to_vec());
            out.right.push(r[1 + n..1 + 2 * n].to_vec());
            out.d.push(r[1 + 2 * n]);
            out.eps.push(r[2 + 2 * n]);
        }
        out
    }
}

fn row(k: usize, parts: &[&[f64]]) -> Vec<f64> {
    let mut out = vec![k as f64];
    parts.iter().for_each(|p| out.extend_from_slice(p));
    out
}

pub(crate) fn distinct(mut rows: Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    rows.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    rows.dedup();
    rows
}

/// The hit of a run and its cut, if one can be made.
fn build(
    oracle: &impl ConstraintOracle,
    arm: Arm,
    inc: &Path,
    edges: &[EdgeCheck],
    run: [usize; 2],
) -> (Handled, Option<Cut>) {
    let at_inc = |k: usize, s: f64| mix(s, &inc[k], &inc[k + 1]);
    let hit = witness::hit(oracle, run, at_inc, edges);
    let k = hit.edge;
    let gradient = normal::minus_gradient(oracle, &hit.w);
    let normal = normal::choose(gradient, &hit.w, &inc[k..=k + 1]);
    let mut handled = Handled {
        hit,
        no_cut: normal.no_cut,
        normal,
        width: 1.0,
        m_ref: None,
        wings: vec![],
        retracted: false,
    };
    let Some(a) = handled.normal.a.clone() else {
        return (handled, None);
    };
    let w = handled.hit.w.clone();
    let m_ref = margin(&a, &w, &inc[k]).min(margin(&a, &w, &inc[k + 1]));
    handled.m_ref = Some(m_ref);
    if m_ref.is_nan() || m_ref < M_MIN {
        handled.no_cut = Some(NoCut::Reference);
        return (handled, None);
    }
    let mut cut = Cut {
        edge: k,
        w,
        a,
        eps: EPS_CAP.min(0.5 * m_ref),
        normal: handled.normal.kind,
        points: vec![],
        knot_rows: vec![],
        cross_rows: vec![],
    };
    match arm.0 {
        Placement::Window(half) => cut.points = window::points(half, &cut, handled.hit.lam, inc),
        Placement::Lerp { opposed, strict, same_plane } => {
            let last = inc.len() - 1;
            cut.points =
                [k, k + 1].iter().filter(|&&j| 0 < j && j < last).map(|&j| (j, 0.0)).collect();
            let guard = |c: f64| if strict { c > opposed } else { c >= opposed };
            handled.wings = lerp::add_wings(oracle, &handled.hit, inc, &mut cut, guard, same_plane);
        }
    }
    (handled, Some(cut))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::oracle::Witness;
    use crate::testing::Rng;

    /// Stay out of balls in the first `dims` coordinates; the others are idle. Checked by dense
    /// sampling, which the cuts do not mind.
    pub struct Balls {
        pub n: usize,
        pub dims: usize,
        pub balls: Vec<(Vec<f64>, f64)>,
        pub gradient: bool,
    }

    impl Balls {
        fn deepest(&self, q: &[f64]) -> (f64, &[f64]) {
            let d = |b: &(Vec<f64>, f64)| norm(&sub(&q[..self.dims], &b.0)) - b.1;
            let all = self.balls.iter().map(|b| (d(b), &b.0[..]));
            all.min_by(|a, b| a.0.total_cmp(&b.0)).unwrap()
        }
    }

    impl ConstraintOracle for Balls {
        fn dim(&self) -> usize {
            self.n
        }

        fn value(&self, q: &[f64]) -> f64 {
            self.deepest(q).0
        }

        fn eval_witness(&self, q: &[f64]) -> Witness {
            let (value, c) = self.deepest(q);
            let mut g = unit(sub(&q[..self.dims], c));
            g.resize(self.n, 0.0);
            let active_mask = (1 << self.dims) - 1;
            Witness { value, gradient: self.gradient.then_some(g), active_mask }
        }

        fn certify_curve(&self, points: &[Vec<f64>]) -> EdgeCheck {
            let samples = (0..=200).map(|i| i as f64 / 200.0);
            let hit =
                samples.map(|s| (s, curve_point(points, s))).find(|(_, q)| self.value(q) < 0.0);
            let verdict = if hit.is_some() { Verdict::Colliding } else { Verdict::Free };
            EdgeCheck { verdict, witness: hit, nodes: 0 }
        }
    }

    /// De Casteljau.
    pub fn curve_point(points: &[Vec<f64>], s: f64) -> Vec<f64> {
        let mut p = points.to_vec();
        while p.len() > 1 {
            p = p.windows(2).map(|w| mix(s, &w[0], &w[1])).collect();
        }
        p.remove(0)
    }

    fn path(rng: &mut Rng, n: usize, knots: usize, spread: f64) -> Vec<Vec<f64>> {
        let (a, b): (Vec<f64>, Vec<f64>) =
            (0..n).map(|_| (rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0))).unzip();
        let mut knot = |i: usize| {
            let mut q = mix(i as f64 / (knots - 1) as f64, &a, &b);
            q.iter_mut().for_each(|x| *x += rng.uniform(-spread, spread));
            q
        };
        (0..knots).map(&mut knot).collect()
    }

    const ARMS: [&str; 7] = [
        "Grad-W_0.5",
        "Grad-W_1.5",
        "Grad-W_3.0",
        "Grad-W_6.0",
        "Grad-W_inf",
        "TV_lerp-h3",
        "TV_lerp-h3-ref",
    ];

    /// Whatever the paths: the incumbent satisfies every row, a cut excludes the hit, the witness
    /// is free and at the boundary, and nothing depends on the number of threads.
    #[test]
    fn cuts_keep_the_incumbent_and_exclude_the_hit() {
        let mut rng = Rng::new(7);
        let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let (mut cuts, mut wings, mut blends, mut retracted) = (0, 0, 0, 0);
        for trial in 0..3000 {
            let (n, dims) = (4, 2 + trial % 3);
            let ball = |rng: &mut Rng| {
                ((0..dims).map(|_| rng.uniform(-1.0, 1.0)).collect(), rng.uniform(0.05, 0.3))
            };
            let balls = (0..4).map(|_| ball(&mut rng)).collect();
            let oracle = Balls { n, dims, balls, gradient: trial % 5 != 0 };
            let (inc, cand) = (path(&mut rng, n, 9, 0.05), path(&mut rng, n, 9, 0.05));
            let free = |q: &Path| oracle.certify_path(q).iter().all(|e| e.witness.is_none());
            if !free(&inc) || free(&cand) {
                continue;
            }
            for name in ARMS {
                let mut cutter = Cutter::new(Arm::parse(name).unwrap());
                let step = cutter.step(&oracle, &inc, &cand, 1.0, 0.5);
                assert!(!step.free && !step.converged && step.added == cutter.cuts.len());
                for h in &step.hits {
                    let value = oracle.value(&h.hit.w);
                    assert!(value > 0.0 && value < 1.01e-7, "{value}");
                    wings += h.wings.iter().filter(|w| w.edges > 0).count();
                    blends += (h.normal.kind == Kind::Blend && h.no_cut.is_none()) as usize;
                    retracted += h.retracted as usize;
                }
                for c in &cutter.cuts {
                    assert!((norm(&c.a) - 1.0).abs() < 1e-12);
                    assert!(
                        c.a[dims..].iter().all(|x| *x == 0.0),
                        "idle coordinates are left alone"
                    );
                    assert!(c.slack(&inc) >= -TOL, "{name} {}", c.slack(&inc));
                    let hit = step.hits.iter().find(|h| h.hit.w == c.w).unwrap();
                    assert!(margin(&c.a, &c.w, &hit.hit.q_col) <= 1e-12);
                    cuts += 1;
                }
                let mut again = Cutter::new(Arm::parse(name).unwrap());
                one.install(|| again.step(&oracle, &inc, &cand, 1.0, 0.5));
                assert_eq!(cutter.cuts, again.cuts);
                // The same candidate again gives the same cuts, and they are not added twice.
                let step = cutter.step(&oracle, &inc, &cand, 1.0, 0.5);
                assert_eq!(step.added, 0);
                assert!(step.hits.iter().all(|h| h.no_cut.is_some() && !h.retracted));
                // Hardly shorter: no cut is built.
                let step = cutter.step(&oracle, &inc, &cand, 1.0, 0.9995);
                assert!(step.converged && step.hits.is_empty());
                // Back at the incumbent, only what it does not rest on is kept.
                let step = cutter.step(&oracle, &inc, &inc, 1.0, 0.5);
                assert!(step.free && step.dropped + cutter.cuts.len() == again.cuts.len());
                assert!(cutter.cuts.iter().all(|c| c.slack(&inc) > 1e-4));
            }
        }
        assert!(
            cuts > 2000 && wings > 500 && blends > 500 && retracted > 1500,
            "{cuts} {wings} {blends} {retracted}"
        );
    }

    /// The three rows of a wing's edge hold the interpolated plane everywhere on it.
    #[test]
    fn wing_rows_hold_between_the_knots() {
        let mut rng = Rng::new(8);
        for _ in 0..1000 {
            let mut v = || -> Vec<f64> { (0..3).map(|_| rng.uniform(-1.0, 1.0)).collect() };
            let (a0, a1, q0, q1, b) = (v(), v(), v(), v(), v());
            let half = |a: &[f64]| a.iter().map(|x| 0.5 * x).collect();
            let q = [q0, q1];
            let cross =
                CrossRow { edge: 0, left: half(&a1), right: half(&a0), d: 0.5 * (b[0] + b[1]) };
            let ends = [
                KnotRow { knot: 0, a: a0.clone(), b: b[0] },
                KnotRow { knot: 1, a: a1.clone(), b: b[1] },
            ];
            let least = cross.margin(&q).min(ends[0].margin(&q)).min(ends[1].margin(&q));
            for i in 0..=20 {
                let s = i as f64 / 20.0;
                let at =
                    -(dot(&mix(s, &a0, &a1), &mix(s, &q[0], &q[1])) + (1.0 - s) * b[0] + s * b[1]);
                assert!(at >= least - 1e-12);
            }
        }
    }

    #[test]
    fn rows_are_distinct_and_sorted() {
        let cut = |edge, a: [f64; 2]| Cut {
            edge,
            w: vec![0.0; 2],
            a: a.to_vec(),
            eps: 1e-4,
            normal: Kind::Gradient,
            points: vec![(3, 0.0), (1, 0.5), (1, 0.0)],
            knot_rows: vec![],
            cross_rows: vec![],
        };
        let cuts = vec![cut(1, [1.0, 0.0]), cut(2, [1.0, 0.0]), cut(1, [0.0, 1.0])];
        let rows = Cutter { arm: Arm::parse("Grad-W_inf").unwrap(), cuts }.rows();
        assert_eq!(rows.k, [1, 1, 1, 1, 3, 3]);
        assert_eq!(rows.lam, [0.0, 0.0, 0.5, 0.5, 0.0, 0.0]);
        assert_eq!(rows.a[..2], [[0.0, 1.0], [1.0, 0.0]]);
    }
}
