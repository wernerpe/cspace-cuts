//! The rotating wings of a cut: from the hit edge outward the plane turns, linearly in the knot
//! index, into one built for a knot further along the path.
//!
//! On an edge whose ends carry the planes `(a_0, b_0)` and `(a_1, b_1)`, the interpolated plane at
//! the path's own point is the quadratic with Bernstein coefficients `a_0 . q_0 + b_0`,
//! `(a_1 . q_0 + a_0 . q_1 + b_0 + b_1) / 2` and `a_1 . q_1 + b_1`. Rows that hold all three at most
//! `-eps` hold the plane on the whole edge.

use super::{
    dot, mix, norm, normal, sub, witness, CrossRow, Cut, Hit, KnotRow, NoCut, Path, Wing, TOL,
};
use crate::oracle::ConstraintOracle;

/// The most edges a wing spans.
const REACH: usize = 3;

/// Add the left and the right wing to the cut on the hit edge. `guard` decides from the product of
/// a wing's normal and the cut's whether the wing is used.
pub fn add_wings(
    oracle: &impl ConstraintOracle,
    hit: &Hit,
    inc: &Path,
    cut: &mut Cut,
    guard: impl Fn(f64) -> bool,
    same_plane: f64,
) -> Vec<Wing> {
    let (k, last) = (cut.edge, inc.len() - 1);
    [(k, k.saturating_sub(REACH)), (k + 1, last.min(k + 1 + REACH))]
        .map(|(inner, outer)| add_wing(oracle, hit, inc, cut, inner, outer, &guard, same_plane))
        .into()
}

#[allow(clippy::too_many_arguments)]
fn add_wing(
    oracle: &impl ConstraintOracle,
    hit: &Hit,
    inc: &Path,
    cut: &mut Cut,
    inner: usize,
    outer: usize,
    guard: &impl Fn(f64) -> bool,
    same_plane: f64,
) -> Wing {
    let knots = [inner.min(outer), inner.max(outer)];
    let mut wing = Wing { knots, skip: None, normal: None, edges: 0, cross_omitted: 0 };
    if inner == outer {
        wing.skip = Some(NoCut::End);
        return wing;
    }
    // The outer plane: through the crossing on the chord from the outer knot, for that knot alone.
    let w = witness::crossing(oracle, &inc[outer], hit);
    let normal = normal::choose(normal::minus_gradient(oracle, &w), &w, &[&inc[outer]]);
    let Some(a_w) = normal.a else {
        wing.skip = normal.no_cut;
        return wing;
    };
    wing.normal = Some(normal.kind);
    if !guard(dot(&a_w, &cut.a)) {
        wing.skip = Some(NoCut::Opposed);
        return wing;
    }
    let (b_w, b_c) = (-dot(&a_w, &w), cut.b());
    let plane = |j: usize| -> KnotRow {
        let u = j.abs_diff(outer) as f64 / inner.abs_diff(outer) as f64;
        KnotRow { knot: j, a: mix(u, &a_w, &cut.a), b: (1.0 - u) * b_w + u * b_c }
    };
    let (mut knot_rows, mut cross_rows) = (vec![], vec![]);
    let mut j = inner;
    while j != outer {
        let next = if outer > inner { j + 1 } else { j - 1 };
        let (lo, hi) = (plane(j.min(next)), plane(j.max(next)));
        let half = |a: &[f64]| a.iter().map(|x| 0.5 * x).collect();
        let cross = CrossRow {
            edge: lo.knot,
            left: half(&hi.a),
            right: half(&lo.a),
            d: 0.5 * (lo.b + hi.b),
        };
        // The incumbent must satisfy all three rows, or the wing ends here.
        let room = lo.margin(inc).min(hi.margin(inc)).min(cross.margin(inc));
        if room - cut.eps < -TOL {
            break;
        }
        wing.edges += 1;
        // With equal planes the cross row is the mean of the knot rows.
        if norm(&sub(&lo.a, &hi.a)) < same_plane && (lo.b - hi.b).abs() < same_plane {
            wing.cross_omitted += 1;
        } else {
            cross_rows.push(cross);
        }
        if 0 < next && next < inc.len() - 1 {
            knot_rows.push(if next < j { lo } else { hi });
        }
        j = next;
    }
    cut.knot_rows.extend(knot_rows);
    cut.cross_rows.extend(cross_rows);
    wing
}
