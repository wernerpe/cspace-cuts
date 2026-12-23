//! The hit of a run of edges that are not free, and its witness: a free configuration at the
//! constraint's boundary.

use super::{norm, sub};
use crate::certify::{EdgeCheck, Verdict};
use crate::oracle::ConstraintOracle;

/// Interior points of a chord looked at before bisecting.
const SCAN: usize = 8;
/// Bisect until the bracket is shorter than this, in configuration space.
const BRACKET: f64 = 1e-7;

#[derive(Clone, Debug)]
pub struct Hit {
    /// The first and the last edge of the run.
    pub run: [usize; 2],
    /// The edge that stands for the run, and where on it the candidate is at `q_col`.
    pub edge: usize,
    pub lam: f64,
    pub verdict: Verdict,
    pub q_col: Vec<f64>,
    pub w: Vec<f64>,
    /// `q_col` is itself free (the edge only grazes), and is the witness.
    pub w_is_q_col: bool,
}

/// The maximal runs of edges that are not free.
pub fn runs(edges: &[EdgeCheck]) -> Vec<[usize; 2]> {
    let mut out: Vec<[usize; 2]> = vec![];
    for k in (0..edges.len()).filter(|&k| edges[k].verdict != Verdict::Free) {
        match out.last_mut() {
            Some(run) if run[1] + 1 == k => run[1] = k,
            _ => out.push([k, k]),
        }
    }
    out
}

/// The piece of the run whose witness is deepest, the first on a tie, and that witness.
pub fn deepest(
    oracle: &impl ConstraintOracle,
    run: [usize; 2],
    edges: &[EdgeCheck],
) -> (usize, f64, Vec<f64>) {
    let at = |k: usize| edges[k].witness.as_ref().expect("an edge that is not free has a witness");
    let mut edge = run[0];
    if run[1] > run[0] {
        let mut deepest = oracle.value(&at(edge).1);
        for k in run[0] + 1..=run[1] {
            let d = oracle.value(&at(k).1);
            if d < deepest {
                (edge, deepest) = (k, d);
            }
        }
    }
    let (lam, q_col) = at(edge).clone();
    (edge, lam, q_col)
}

/// The hit of a run ([`deepest`]) and the crossing nearest the
/// incumbent on the chord from the incumbent's point at the same place, `inc(edge, lam)`, to that
/// witness.
pub fn hit(
    oracle: &impl ConstraintOracle,
    run: [usize; 2],
    inc: impl Fn(usize, f64) -> Vec<f64>,
    edges: &[EdgeCheck],
) -> Hit {
    let (edge, lam, q_col) = deepest(oracle, run, edges);
    let verdict = edges[edge].verdict;
    let w_is_q_col = verdict != Verdict::Colliding && oracle.is_free(&q_col);
    let mut hit = Hit { run, edge, lam, verdict, w: q_col.clone(), q_col, w_is_q_col };
    hit.w = crossing(oracle, &inc(edge, lam), &hit);
    hit
}

/// The free end of the first bracket from free to not free on the chord from the free `p` to the
/// hit's `q_col`; `q_col` itself if that is free.
pub fn crossing(oracle: &impl ConstraintOracle, p: &[f64], hit: &Hit) -> Vec<f64> {
    if hit.w_is_q_col {
        return hit.q_col.clone();
    }
    let v = sub(&hit.q_col, p);
    let at = |s: f64| -> Vec<f64> { p.iter().zip(&v).map(|(p, v)| p + s * v).collect() };
    let scan = |i: usize| if i > SCAN { 1.0 } else { i as f64 * (1.0 / (SCAN + 1) as f64) };
    let first = (1..=SCAN).find(|&i| !oracle.is_free(&at(scan(i)))).unwrap_or(SCAN + 1);
    let (mut lo, mut hi) = (scan(first - 1), scan(first));
    let len = norm(&v);
    while (hi - lo) * len >= BRACKET {
        let mid = 0.5 * (lo + hi);
        if oracle.is_free(&at(mid)) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    at(lo)
}
