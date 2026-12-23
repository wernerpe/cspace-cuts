//! The points of the path that carry the rows of a cut: those near the hit.

use super::{margin, point, Cut, Path, TOL};

/// The points `(edge, fraction)` within `half` of the hit in path parameter, where knot `j` is at
/// `j` and the hit at `cut.edge + lam`. Two walks leave the hit edge, left and right. Each takes
/// every knot up to its end and stops at the first one that is fixed or at which the incumbent
/// does not satisfy the row. A walk that gets to an end between two knots takes that point too, if
/// the incumbent satisfies the row there. So the incumbent satisfies every row, and between two
/// rows the plane holds on the whole path.
pub fn points(half: f64, cut: &Cut, lam: f64, inc: &Path) -> Vec<(usize, f64)> {
    let (k, last) = (cut.edge, inc.len() - 1);
    let safe = |j: usize, s: f64| margin(&cut.a, &cut.w, &point(inc, j, s)) >= cut.eps - TOL;
    let hit = k as f64 + lam;
    let (lo, hi) = ((hit - half).max(0.0), (hit + half).min(last as f64));
    let mut out = vec![];
    let mut walk = |end: f64, knots: &mut dyn Iterator<Item = usize>| {
        for j in knots {
            if j == 0 || j == last || !safe(j, 0.0) {
                return;
            }
            out.push((j, 0.0));
        }
        let (edge, s) = (end.floor() as usize, end - end.floor());
        if s != 0.0 && safe(edge, s) {
            out.push((edge, s));
        }
    };
    walk(lo, &mut (lo.ceil() as usize..=k).rev());
    walk(hi, &mut (k + 1..=hi.floor() as usize));
    out.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    out
}
