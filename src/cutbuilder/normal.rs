//! The normal of a cut: against the constraint's gradient at the witness, or as little tilted
//! from there as the reference points need.

use super::{dot, margin, mix, norm, sub, unit, NoCut, M_MIN};
use crate::oracle::ConstraintOracle;

/// The largest margin the tilt asks for.
const TAU_CAP: f64 = 2e-5;
/// A tilted vector shorter than this has no direction; the fallback is used.
const SHORT: f64 = 1e-12;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Gradient,
    Blend,
}

#[derive(Clone, Debug)]
pub struct Normal {
    /// The unit normal; `None` when none can be made, for the reason `no_cut`.
    pub a: Option<Vec<f64>>,
    pub no_cut: Option<NoCut>,
    pub kind: Kind,
    /// The smallest margin of a reference point under the negative gradient.
    pub m_g: f64,
    /// For a blend: its share of the fallback, the margin asked for, and the fallback's.
    pub theta: Option<f64>,
    pub tau: Option<f64>,
    pub m_fb: Option<f64>,
    pub active_mask: u64,
}

/// Minus the unit gradient at `w` (zero if there is none), and the active coordinates.
pub fn minus_gradient(oracle: &impl ConstraintOracle, w: &[f64]) -> (Vec<f64>, u64) {
    let at = oracle.eval_witness(w);
    let minus_g = match at.gradient {
        Some(g) => unit(g).into_iter().map(|x| -x).collect(),
        None => vec![0.0; w.len()],
    };
    (minus_g, at.active_mask)
}

/// The normal at `w` for the reference points `refs`, which it must leave on the free side: the
/// control points of a piece of the path, or one point.
///
/// The negative unit gradient `-g`, if every point has margin `M_MIN` under it. Otherwise the
/// normalised `(1 - theta) (-g) + theta n`, `n` the fallback ([`projection`]), with the smallest
/// `theta` that gives every point the margin `tau`: at most the fallback's own, so it exists.
pub fn choose<P: AsRef<[f64]>>(
    (minus_g, active_mask): (Vec<f64>, u64),
    w: &[f64],
    refs: &[P],
) -> Normal {
    let refs: Vec<&[f64]> = refs.iter().map(AsRef::as_ref).collect();
    let margins = |n: &[f64]| -> Vec<f64> { refs.iter().map(|x| margin(n, w, x)).collect() };
    let smallest = |m: &[f64]| m.iter().copied().fold(f64::INFINITY, f64::min);
    let d_g = margins(&minus_g);
    let mut out = Normal {
        a: None,
        no_cut: None,
        kind: Kind::Gradient,
        m_g: smallest(&d_g),
        theta: None,
        tau: None,
        m_fb: None,
        active_mask,
    };
    if out.m_g >= M_MIN {
        out.a = Some(minus_g);
        return out;
    }
    out.kind = Kind::Blend;
    let n = projection(w, &refs, active_mask);
    if n.iter().all(|x| *x == 0.0) {
        out.no_cut = Some(NoCut::NoDirection);
        return out;
    }
    let d_fb = margins(&n);
    let m_fb = smallest(&d_fb);
    out.m_fb = Some(m_fb);
    if m_fb < M_MIN {
        out.no_cut = Some(NoCut::Fallback);
        return out;
    }
    let tau = M_MIN.max(TAU_CAP.min(0.5 * m_fb));
    let needs = d_g.iter().zip(&d_fb).filter(|(g, _)| **g < tau);
    let theta = needs.map(|(g, fb)| (tau - g) / (fb - g)).fold(0.0, f64::max).min(1.0);
    let v = mix(theta, &minus_g, &n);
    let len = norm(&v);
    out.a = Some(if len >= SHORT { v.iter().map(|x| x / len).collect() } else { n });
    (out.theta, out.tau) = (Some(theta), Some(tau));
    out
}

/// The unit direction to `w` from the nearest point of the reference points' convex hull, in the
/// active coordinates only; zero if there is none.
fn projection(w: &[f64], refs: &[&[f64]], active: u64) -> Vec<f64> {
    let masked = |x: &[f64]| -> Vec<f64> {
        x.iter().enumerate().map(|(j, x)| if active >> j & 1 == 1 { *x } else { 0.0 }).collect()
    };
    if refs.len() > 2 {
        let (w, points) = (masked(w), refs.iter().map(|x| masked(x)).collect::<Vec<_>>());
        return unit(sub(&w, &hull_point(&w, &points)));
    }
    let (w, p, q) = (masked(w), masked(refs[0]), masked(refs[refs.len() - 1]));
    let d = sub(&q, &p);
    let dd = dot(&d, &d);
    let t = if dd > 0.0 { (dot(&sub(&w, &p), &d) / dd).clamp(0.0, 1.0) } else { 0.0 };
    unit(w.iter().zip(&p).zip(&d).map(|((w, p), d)| w - (p + t * d)).collect())
}

/// The point of the convex hull of a few points nearest to `w`: over every subset of them, the
/// nearest point of its affine hull, if that has no negative weight; the nearest of those. The
/// nearest point of the hull is inside a face with independent corners, so it is among them.
fn hull_point(w: &[f64], points: &[Vec<f64>]) -> Vec<f64> {
    let mut best = (f64::INFINITY, points[0].clone());
    let mut faces: Vec<u32> = (1..1 << points.len()).collect();
    // By size, then in the order of the corners: the first wins a tie.
    faces.sort_by_key(|f| (f.count_ones(), std::cmp::Reverse(f.reverse_bits())));
    for face in faces {
        let corners: Vec<&Vec<f64>> =
            points.iter().enumerate().filter(|(i, _)| face >> i & 1 == 1).map(|(_, p)| p).collect();
        let edges: Vec<Vec<f64>> = corners[1..].iter().map(|p| sub(p, corners[0])).collect();
        let mu = least_squares(edges.clone(), &sub(w, corners[0]));
        if mu.iter().sum::<f64>() > 1.0 || mu.iter().any(|m| *m < 0.0) {
            continue;
        }
        let mut p = corners[0].clone();
        for (m, e) in mu.iter().zip(&edges) {
            p.iter_mut().zip(e).for_each(|(p, e)| *p += m * e);
        }
        let d = norm(&sub(w, &p));
        if d < best.0 {
            best = (d, p);
        }
    }
    best.1
}

/// The shortest `x` that minimises `|sum_i x_i columns_i - b|`, by the singular value decomposition
/// (one-sided Jacobi), so that dependent columns do no harm.
fn least_squares(mut columns: Vec<Vec<f64>>, b: &[f64]) -> Vec<f64> {
    let k = columns.len();
    let mut v: Vec<Vec<f64>> =
        (0..k).map(|i| (0..k).map(|j| f64::from(i == j)).collect()).collect();
    for _ in 0..30 {
        let mut rotated = false;
        for i in 0..k {
            for j in i + 1..k {
                let (a, d) = (dot(&columns[i], &columns[i]), dot(&columns[j], &columns[j]));
                let c = dot(&columns[i], &columns[j]);
                if c.abs() <= f64::EPSILON * (a * d).sqrt() {
                    continue;
                }
                rotated = true;
                let z = (d - a) / (2.0 * c);
                let t = 1f64.copysign(z) / (z.abs() + (1.0 + z * z).sqrt());
                let cos = 1.0 / (1.0 + t * t).sqrt();
                for m in [&mut columns, &mut v] {
                    let (head, tail) = m.split_at_mut(j);
                    for (x, y) in head[i].iter_mut().zip(&mut tail[0]) {
                        (*x, *y) = (cos * (*x - t * *y), cos * (*y + t * *x));
                    }
                }
            }
        }
        if !rotated {
            break;
        }
    }
    let largest = columns.iter().map(|c| norm(c)).fold(0.0, f64::max);
    let cutoff = largest * f64::EPSILON * b.len().max(k) as f64;
    let mut x = vec![0.0; k];
    for (u, v) in columns.iter().zip(&v) {
        let s = norm(u);
        if s > cutoff {
            let share = dot(u, b) / (s * s);
            x.iter_mut().zip(v).for_each(|(x, v)| *x += share * v);
        }
    }
    x
}
