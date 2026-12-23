//! The algebra of a uniform cubic B-spline: its Bezier segments, and linear rows on its control
//! points that hold a point, or a moving plane, on a segment.

use crate::cutbuilder::{dot, mix, norm, sub};

/// The control points `B_0 .. B_{N+2}`.
pub type Spline = [Vec<f64>];
/// Weights of four points on four points.
pub type Weights = [[f64; 4]; 4];

/// A segment's B-spline control points to its Bezier control points.
pub const TO_BEZIER: Weights = [
    [1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0, 0.0],
    [0.0, 4.0 / 6.0, 2.0 / 6.0, 0.0],
    [0.0, 2.0 / 6.0, 4.0 / 6.0, 0.0],
    [0.0, 1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0],
];
/// Planes that agree to this, in `a` and in `b`, are one.
const SAME_PLANE: f64 = 1e-6;

pub fn segments(b: &Spline) -> usize {
    b.len() - 3
}

fn combine(weights: &[f64; 4], points: &[Vec<f64>]) -> Vec<f64> {
    let mut out = vec![0.0; points[0].len()];
    for (w, p) in weights.iter().zip(points) {
        out.iter_mut().zip(p).for_each(|(x, p)| *x += w * p);
    }
    out
}

/// The points `weights` gives of segment `k`'s B-spline control points.
pub fn points(b: &Spline, k: usize, weights: &Weights) -> Vec<Vec<f64>> {
    weights.iter().map(|w| combine(w, &b[k..k + 4])).collect()
}

/// The Bezier control points of segment `k`.
pub fn bezier(b: &Spline, k: usize) -> Vec<Vec<f64>> {
    points(b, k, &TO_BEZIER)
}

/// The point of segment `k` at `u`.
pub fn point(b: &Spline, k: usize, u: f64) -> Vec<f64> {
    let v = 1.0 - u;
    combine(&[v * v * v, 3.0 * u * (v * v), 3.0 * (u * u) * v, u * u * u], &bezier(b, k))
}

/// The point where segment `j` starts, or the end of the curve.
pub fn junction(b: &Spline, j: usize) -> Vec<f64> {
    let p = |i: usize| b[j + i].iter();
    p(0).zip(p(1)).zip(p(2)).map(|((x, y), z)| (x + 4.0 * y + z) / 6.0).collect()
}

/// The control points of a cubic Bezier restricted to `[u0, u1]`, as weights on its own: number `i`
/// is de Casteljau with `u0` in the first `3 - i` steps and `u1` in the others.
pub fn restriction([u0, u1]: [f64; 2]) -> Weights {
    std::array::from_fn(|i| {
        let mut w: Vec<Vec<f64>> =
            (0..4).map(|r| (0..4).map(|c| f64::from(r == c)).collect()).collect();
        for step in 0..3 {
            let t = if step < 3 - i { u0 } else { u1 };
            w = w.windows(2).map(|p| mix(t, &p[0], &p[1])).collect();
        }
        std::array::from_fn(|c| w[0][c])
    })
}

/// The control points of the part `[u0, u1]` of a segment as weights on its B-spline control points.
pub fn part_weights(part: [f64; 2]) -> Weights {
    if part == [0.0, 1.0] {
        return TO_BEZIER;
    }
    restriction(part)
        .map(|row| std::array::from_fn(|c| (0..4).map(|i| row[i] * TO_BEZIER[i][c]).sum()))
}

/// Whether a combination of the Bezier control points of segment `k` that uses those in `on` is a
/// fixed end of the curve: the start and the goal are the first and the last two.
pub fn fixed(k: usize, on: [bool; 4], segments: usize) -> bool {
    k == 0 && !on[2] && !on[3] || k == segments - 1 && !on[0] && !on[1]
}

/// `sum_j c_j . B_{k + j} + d <= -eps`, `c` the four `c_j` one after the other. The first of them is
/// not zero, so that a row on a point that two segments share is one row.
#[derive(Clone, Debug, PartialEq, PartialOrd)]
pub struct Row {
    pub k: usize,
    pub c: Vec<f64>,
    pub d: f64,
    pub eps: f64,
}

impl Row {
    pub fn new(k: usize, mut c: Vec<f64>, d: f64, eps: f64) -> Row {
        let n = c.len() / 4;
        let first = c.iter().position(|x| *x != 0.0).map_or(0, |i| i / n);
        c.drain(..first * n);
        c.resize(4 * n, 0.0);
        Row { k: k + first, c, d, eps }
    }

    /// `-(sum_j c_j . B_{k + j} + d)`; no less than `eps` where the row holds.
    pub fn margin(&self, b: &Spline) -> f64 {
        let blocks = self.c.chunks_exact(b[0].len()).zip(&b[self.k..]);
        -(blocks.map(|(c, p)| dot(c, p)).sum::<f64>() + self.d)
    }
}

/// The distinct rows, sorted by `(k, c, d, eps)`.
pub fn distinct(mut rows: Vec<Row>) -> Vec<Row> {
    rows.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    rows.dedup();
    rows
}

/// The plane `a . q + b = 0`.
#[derive(Clone, Debug)]
pub struct Plane {
    pub a: Vec<f64>,
    pub b: f64,
}

/// `a . p + b <= -eps` for the point `p` that is `weights` of segment `k`'s control points.
pub fn point_row(k: usize, weights: &[f64; 4], plane: &Plane, eps: f64) -> Row {
    let c = weights.iter().flat_map(|w| plane.a.iter().map(move |a| w * a)).collect();
    Row::new(k, c, plane.b, eps)
}

pub fn same_plane(p: &Plane, q: &Plane) -> bool {
    norm(&sub(&p.a, &q.a)) < SAME_PLANE && (p.b - q.b).abs() < SAME_PLANE
}

/// The rows that hold the plane turning linearly from `start` to `end` on the whole of segment `k`,
/// each with whether it rests on fixed points alone.
///
/// `a(u) . q(u) + b(u)` is a quartic; its five Bernstein coefficients
/// `((4 - r) (a_0 . Q_r + b_0) + r (a_1 . Q_{r-1} + b_1)) / 4` bound it. When the planes are one, the
/// four control points `Q_i` have to be behind it.
pub fn moving(k: usize, start: &Plane, end: &Plane, eps: f64, segments: usize) -> Vec<(Row, bool)> {
    if same_plane(start, end) {
        let row = |i: usize| {
            let on = std::array::from_fn(|c| c == i);
            (point_row(k, &TO_BEZIER[i], start, eps), fixed(k, on, segments))
        };
        return (0..4).map(row).collect();
    }
    let row = |r: usize| {
        let (mut c, mut d, mut on) = (vec![0.0; 4 * start.a.len()], 0.0, [false; 4]);
        let mut add = |w: f64, i: usize, plane: &Plane| {
            let entries = TO_BEZIER[i].iter().flat_map(|t| plane.a.iter().map(move |a| w * t * a));
            c.iter_mut().zip(entries).for_each(|(c, x)| *c += x);
            d += w * plane.b;
            on[i] = true;
        };
        if r < 4 {
            add((4 - r) as f64 / 4.0, r, start);
        }
        if r > 0 {
            add(r as f64 / 4.0, r - 1, end);
        }
        (Row::new(k, c, d, eps), fixed(k, on, segments))
    };
    (0..5).map(row).collect()
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::testing::Rng;

    pub fn vector(rng: &mut Rng, n: usize) -> Vec<f64> {
        (0..n).map(|_| rng.uniform(-1.0, 1.0)).collect()
    }

    /// The quartic Bernstein polynomial number `r`.
    fn quartic(r: usize, u: f64) -> f64 {
        [1.0, 4.0, 6.0, 4.0, 1.0][r] * u.powi(r as i32) * (1.0 - u).powi(4 - r as i32)
    }

    #[test]
    fn segments_join_smoothly() {
        let mut rng = Rng::new(20);
        let b: Vec<Vec<f64>> = (0..9).map(|_| vector(&mut rng, 3)).collect();
        for k in 1..segments(&b) {
            let (p, q) = (bezier(&b, k - 1), bezier(&b, k));
            for l in 0..3 {
                let (p, q) = (|i: usize| p[i][l], |i: usize| q[i][l]);
                assert!((p(3) - q(0)).abs() < 1e-15);
                assert!((p(3) - p(2) - q(1) + q(0)).abs() < 1e-15);
                let bend = p(3) - 2.0 * p(2) + p(1) - q(2) + 2.0 * q(1) - q(0);
                assert!(bend.abs() < 1e-14);
                assert!((junction(&b, k)[l] - q(0)).abs() < 1e-15);
            }
        }
    }

    #[test]
    fn a_part_is_the_same_curve() {
        let mut rng = Rng::new(21);
        for _ in 0..200 {
            let b: Vec<Vec<f64>> = (0..4).map(|_| vector(&mut rng, 5)).collect();
            let u0 = rng.uniform(0.0, 0.9);
            let part = [u0, rng.uniform(u0, 1.0)];
            let q = points(&b, 0, &part_weights(part));
            for i in 0..=10 {
                let t = i as f64 / 10.0;
                let mut p = q.clone();
                while p.len() > 1 {
                    p = p.windows(2).map(|w| mix(t, &w[0], &w[1])).collect();
                }
                let want = point(&b, 0, part[0] + t * (part[1] - part[0]));
                assert!(norm(&sub(&p[0], &want)) < 1e-14);
            }
        }
        assert_eq!(
            restriction([0.0, 1.0]),
            std::array::from_fn(|i| { std::array::from_fn(|j| f64::from(i == j)) })
        );
    }

    /// The five rows are the coefficients of the quartic, exactly, and so hold it when they hold.
    #[test]
    fn five_rows_are_the_moving_plane() {
        let mut rng = Rng::new(22);
        for trial in 0..500 {
            let b: Vec<Vec<f64>> = (0..8).map(|_| vector(&mut rng, 4)).collect();
            let mut plane = || Plane { a: vector(&mut rng, 4), b: 0.3 };
            let (start, mut end) = (plane(), plane());
            if trial % 5 == 0 {
                end = Plane { a: start.a.clone(), b: start.b + 1e-7 };
            }
            let k = trial % 5;
            let rows = moving(k, &start, &end, 0.0, 5);
            assert_eq!(rows.len(), if trial % 5 == 0 { 4 } else { 5 });
            let margins: Vec<f64> = rows.iter().map(|r| r.0.margin(&b)).collect();
            let least = margins.iter().copied().fold(f64::INFINITY, f64::min);
            for i in 0..=100 {
                let u = i as f64 / 100.0;
                let at = dot(&mix(u, &start.a, &end.a), &point(&b, k, u));
                let value = at + (1.0 - u) * start.b + u * end.b;
                assert!(-value >= least - 2e-7);
                if rows.len() == 5 {
                    let sum: f64 = margins.iter().enumerate().map(|(r, m)| quartic(r, u) * m).sum();
                    assert!((value + sum).abs() < 1e-14, "{value} {sum}");
                }
            }
            // Fixed: the first two control points of the curve, and its last two.
            let count = rows.iter().filter(|r| r.1).count();
            assert_eq!(count, if k == 0 || k == 4 { 2 } else { 0 });
        }
    }

    #[test]
    fn a_shared_point_is_one_row() {
        let plane = Plane { a: vec![1.0, -2.0], b: 0.5 };
        let end = point_row(3, &TO_BEZIER[3], &plane, 1e-4);
        let start = point_row(4, &TO_BEZIER[0], &plane, 1e-4);
        assert_eq!(end, start);
        assert_eq!(distinct(vec![end.clone(), start]), vec![end]);
    }
}
