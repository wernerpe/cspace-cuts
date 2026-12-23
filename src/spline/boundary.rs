//! The two ends of a curve: which control points they fix, and how the others and the time enter.
//!
//! A control point that is not free is an affine function of the free ones and of `t1, t2`, the
//! timestep and its square. So is every row on the control points; nothing else knows of the ends.

use super::curve::Row;

/// A coefficient this small, relative to the terms it is the sum of, is rounding.
const CANCELLED: f64 = 1e-14;

/// The acceleration at the ends.
#[derive(Clone, Debug, PartialEq)]
pub enum BoundaryAccelMode {
    /// Whatever is fastest; the velocity is zero. `B_0 = B_2` and `B_1 = 1.5 q - 0.5 B_2`, and the
    /// same at the goal; `B_2 .. B_N` are free.
    Free,
    /// As given, like the velocities. `B_0, B_2 = q -+ t1 v + t2 a / 3` and `B_1 = q - t2 a / 6`, and
    /// the same for the last three; `B_3 .. B_{N-1}` are free. The curve has the velocity `v` where
    /// `t1` is its timestep.
    Prescribed { a_start: Vec<f64>, a_goal: Vec<f64> },
}

#[derive(Clone, Debug)]
pub struct Boundary {
    pub segments: usize,
    /// At the start and at the goal.
    pub q: [Vec<f64>; 2],
    /// Zero if the acceleration is free.
    pub v: [Vec<f64>; 2],
    pub accel: BoundaryAccelMode,
}

/// A weighted sum of control points in one coordinate: coefficients by free point, of `t1` and `t2`,
/// and a constant.
#[derive(Clone, Debug, Default)]
pub struct Affine {
    pub free: Vec<(usize, f64)>,
    pub time: [f64; 2],
    pub constant: f64,
}

impl Boundary {
    /// At rest at both ends, the acceleration free.
    pub fn at_rest(start: &[f64], goal: &[f64], segments: usize) -> Boundary {
        let (q, zero) = ([start.to_vec(), goal.to_vec()], vec![0.0; start.len()]);
        Boundary { segments, q, v: [zero.clone(), zero], accel: BoundaryAccelMode::Free }
    }

    /// With the given velocities, and no acceleration.
    pub fn moving(q: [Vec<f64>; 2], v: [Vec<f64>; 2], segments: usize) -> Boundary {
        let zero = vec![0.0; q[0].len()];
        let accel = BoundaryAccelMode::Prescribed { a_start: zero.clone(), a_goal: zero };
        Boundary { segments, q, v, accel }
    }

    pub fn dim(&self) -> usize {
        self.q[0].len()
    }

    pub fn is_free(&self) -> bool {
        self.accel == BoundaryAccelMode::Free
    }

    /// Whether an end has a velocity.
    pub fn moves(&self) -> bool {
        self.v.iter().flatten().any(|v| *v != 0.0)
    }

    /// Whether the start and the goal have an acceleration prescribed that is not zero.
    pub fn accelerates(&self) -> [bool; 2] {
        match &self.accel {
            BoundaryAccelMode::Free => [false; 2],
            BoundaryAccelMode::Prescribed { a_start, a_goal } => {
                [a_start, a_goal].map(|a| a.iter().any(|a| *a != 0.0))
            }
        }
    }

    /// The index of the first free control point, and how many there are.
    pub fn free_points(&self) -> (usize, usize) {
        if self.is_free() {
            (2, self.segments - 1)
        } else {
            (3, self.segments - 3)
        }
    }

    /// Control point `j` in coordinate `l`: `(free point, its coefficient)`, those of `t1` and `t2`, and
    /// the constant.
    fn point(&self, j: usize, l: usize) -> (Option<(usize, f64)>, [f64; 2], f64) {
        let (first, count) = self.free_points();
        if (first..first + count).contains(&j) {
            return (Some((j - first, 1.0)), [0.0; 2], 0.0);
        }
        // The end it belongs to, and its place there: outermost, middle, innermost.
        let (end, place) = if j < first { (0, j) } else { (1, self.segments + 2 - j) };
        match &self.accel {
            BoundaryAccelMode::Free => {
                let i = if end == 0 { 0 } else { count - 1 };
                match place {
                    0 => (Some((i, 1.0)), [0.0; 2], 0.0),
                    _ => (Some((i, -0.5)), [0.0; 2], 1.5 * self.q[end][l]),
                }
            }
            BoundaryAccelMode::Prescribed { a_start, a_goal } => {
                let (v, a) = (self.v[end][l], [a_start, a_goal][end][l]);
                // Before the end's own junction, on it, or after it, in time.
                let time = match (end, place) {
                    (_, 1) => [0.0, -a / 6.0],
                    (0, 0) | (1, 2) => [-v, a / 3.0],
                    _ => [v, a / 3.0],
                };
                (None, time, self.q[end][l])
            }
        }
    }

    /// `sum_j weights_j B_{first + j}` in coordinate `l`.
    pub fn combine(&self, first: usize, weights: &[f64], l: usize) -> Affine {
        let (mut out, mut size) = (Affine::default(), [0.0; 2]);
        for (j, &w) in weights.iter().enumerate().filter(|(_, w)| **w != 0.0) {
            let (free, time, constant) = self.point(first + j, l);
            out.constant += w * constant;
            for s in 0..2 {
                out.time[s] += w * time[s];
                size[s] += (w * time[s]).abs();
            }
            if let Some((i, c)) = free {
                match out.free.iter_mut().find(|o| o.0 == i) {
                    Some(o) => o.1 += w * c,
                    None => out.free.push((i, w * c)),
                }
            }
        }
        out.free.retain(|o| o.1 != 0.0);
        for (t, size) in out.time.iter_mut().zip(size) {
            if t.abs() <= CANCELLED * size {
                *t = 0.0;
            }
        }
        out
    }

    /// The weights of a row in coordinate `l`.
    fn weights(row: &Row, n: usize, l: usize) -> Vec<f64> {
        (0..4).map(|j| row.c[j * n + l]).collect()
    }

    /// A row as coefficients `(free point, coordinate, value)`, those of `t1` and `t2`, and what is
    /// constant in it, without its own `d`.
    pub fn row(&self, row: &Row) -> (Vec<(usize, usize, f64)>, [f64; 2], f64) {
        let (mut free, mut time, mut constant) = (vec![], [0.0; 2], 0.0);
        for l in 0..self.dim() {
            let part = self.combine(row.k, &Self::weights(row, self.dim(), l), l);
            constant += part.constant;
            time = [time[0] + part.time[0], time[1] + part.time[1]];
            free.extend(part.free.into_iter().map(|(i, c)| (i, l, c)));
        }
        (free, time, constant)
    }

    /// Whether nothing a solve may change enters the row: it rests on fixed points alone.
    pub fn is_constant(&self, row: &Row) -> bool {
        let n = self.dim();
        let largest = row.c.iter().fold(0.0f64, |m, c| m.max(c.abs()));
        let speed = |s: usize| {
            let all = (0..n).flat_map(|l| (0..4).map(move |j| (j, l)));
            let used = all.filter(|&(j, l)| row.c[j * n + l] != 0.0);
            used.map(|(j, l)| (row.c[j * n + l] * self.point(row.k + j, l).1[s]).abs()).sum::<f64>()
        };
        let (free, time, _) = self.row(row);
        free.iter().all(|(_, _, c)| c.abs() <= CANCELLED * largest)
            && (0..2).all(|s| time[s] == 0.0 || time[s].abs() <= CANCELLED * speed(s))
    }
}
