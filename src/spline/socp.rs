//! The spline optimizer: a second-order cone problem in the free control points `x = B_2 .. B_N` and
//! the time ladder `t1, t2`, solved with Clarabel.
//!
//! The ends are eliminated: `B_0 = B_2`, `B_1 = 1.5 start - 0.5 B_2`, and the same at the goal, so that
//! the curve starts and ends at rest with its acceleration free. With `D_k = B_{k+2} - B_{k+1}` and
//! `A_k = B_k - 2 B_{k+1} + B_{k+2}`:
//!
//! ```text
//! minimise    t2 / h_ref^2 + ETA sum_k |D_k|^2 / path_ref
//! subject to  t1^2 <= t2,   |D_k| <= v_max t1,   |A_k| <= a_max t2     componentwise
//!             q_min <= every Bezier control point that is not a fixed end <= q_max
//!             the rows of the cuts
//! ```
//!
//! The solver works in `t1 / h_ref` and `t2 / h_ref^2`, each limit row divided by its limit at `h_ref`.

use std::time::Instant;

use clarabel::algebra::CscMatrix;
use clarabel::solver::{
    DefaultSettings, DefaultSettingsBuilder, DefaultSolver, IPSolver, NonnegativeConeT,
    SecondOrderConeT, SolverStatus,
};

use super::curve::{fixed, Row, Spline, TO_BEZIER};
use crate::cutbuilder::{dot, sub, TOL};

/// The weight of the path length, which breaks ties between curves of equal duration.
const ETA: f64 = 1e-4;

/// Symmetric limits on velocity and acceleration, a box on the position.
#[derive(Clone, Debug)]
pub struct Limits {
    pub q_min: Vec<f64>,
    pub q_max: Vec<f64>,
    pub v_max: Vec<f64>,
    pub a_max: Vec<f64>,
}

/// The references that make the objective dimensionless, one pair for a whole run.
#[derive(Clone, Copy, Debug)]
pub struct Scale {
    pub h: f64,
    pub path: f64,
}

fn path_energy(b: &Spline) -> f64 {
    b[1..b.len() - 1].windows(2).map(|w| sub(&w[1], &w[0])).map(|d| dot(&d, &d)).sum()
}

impl Scale {
    pub fn of(b: &Spline, h: f64) -> Scale {
        Scale { h, path: path_energy(b) }
    }

    /// The objective of a curve; at timestep `h`, `t2 = h^2`.
    pub fn objective(&self, b: &Spline, t2: f64) -> f64 {
        t2 / (self.h * self.h) + ETA * path_energy(b) / self.path
    }
}

#[derive(Clone, Debug)]
pub struct Solution {
    /// `solved`, or Clarabel's status in snake case.
    pub status: String,
    /// Only if solved.
    pub b: Option<Vec<Vec<f64>>>,
    pub t1: f64,
    pub t2: f64,
    pub objective: f64,
    /// The largest violation of a row at the answer.
    pub violation: f64,
    pub iterations: u32,
    /// Wall time to build the matrices, and in Clarabel (s).
    pub seconds: [f64; 2],
}

/// The problem without its cuts, built once.
pub struct Problem {
    n: usize,
    segments: usize,
    ends: [Vec<f64>; 2],
    scale: Scale,
    p: CscMatrix<f64>,
    q: Vec<f64>,
    /// The entries `(row, value)` of every column, and the right-hand sides.
    columns: Vec<Vec<(usize, f64)>>,
    b: Vec<f64>,
}

/// `sum_j weights_j B_{first + j}` of one coordinate, on the free points: `(coefficients, constant)`,
/// the coefficients by free point, zeros left out.
type Free = (Vec<(usize, f64)>, f64);

impl Problem {
    pub fn new(
        start: &[f64],
        goal: &[f64],
        segments: usize,
        limits: &Limits,
        scale: Scale,
    ) -> Problem {
        let n = start.len();
        let mut out = Problem {
            n,
            segments,
            ends: [start.to_vec(), goal.to_vec()],
            scale,
            p: CscMatrix::zeros((0, 0)),
            q: vec![],
            columns: vec![vec![]; (segments - 1) * n + 2],
            b: vec![],
        };
        let time = (segments - 1) * n;
        let velocity: Vec<(usize, Vec<f64>)> =
            (0..segments).map(|k| (k + 1, vec![-1.0, 1.0])).collect();
        let acceleration: Vec<(usize, Vec<f64>)> =
            (0..=segments).map(|k| (k, vec![1.0, -2.0, 1.0])).collect();
        let v: Vec<f64> = limits.v_max.iter().map(|v| v * scale.h).collect();
        let a: Vec<f64> = limits.a_max.iter().map(|a| a * (scale.h * scale.h)).collect();
        for (stencils, limit, column) in [(&velocity, v, time), (&acceleration, a, time + 1)] {
            for sign in [1.0, -1.0] {
                for (first, weights) in stencils {
                    for (l, limit) in limit.iter().enumerate() {
                        let (free, constant) = out.free(*first, weights, l);
                        let s = sign / limit;
                        let mut entries: Vec<(usize, f64)> =
                            free.iter().map(|&(i, c)| (i * n + l, s * c)).collect();
                        entries.push((column, -1.0));
                        out.add(&entries, -s * constant);
                    }
                }
            }
        }
        let points: Vec<(usize, Vec<f64>)> = (0..segments)
            .flat_map(|k| (1..4).map(move |i| (k, i)))
            .filter(|&(k, i)| !fixed(k, std::array::from_fn(|c| c == i), segments))
            .map(|(k, i)| (k, TO_BEZIER[i].to_vec()))
            .collect();
        for (sign, bound) in [(1.0, &limits.q_max), (-1.0, &limits.q_min)] {
            for (first, weights) in &points {
                for (l, bound) in bound.iter().enumerate() {
                    let (free, constant) = out.free(*first, weights, l);
                    let entries: Vec<(usize, f64)> =
                        free.iter().map(|&(i, c)| (i * n + l, sign * c)).collect();
                    out.add(&entries, sign * (bound - constant));
                }
            }
        }
        out.set_objective(&velocity);
        out
    }

    fn free(&self, first: usize, weights: &[f64], l: usize) -> Free {
        let last = self.segments - 2;
        let (mut out, mut constant): Free = (vec![], 0.0);
        for (j, &w) in weights.iter().enumerate() {
            if w == 0.0 {
                continue;
            }
            // B_j = c x_i + e.
            let j = first + j;
            let (i, c, e) = match j {
                0 => (0, 1.0, 0.0),
                1 => (0, -0.5, 1.5 * self.ends[0][l]),
                _ if j <= self.segments => (j - 2, 1.0, 0.0),
                _ if j == self.segments + 1 => (last, -0.5, 1.5 * self.ends[1][l]),
                _ => (last, 1.0, 0.0),
            };
            constant += w * e;
            match out.iter_mut().find(|o| o.0 == i) {
                Some(o) => o.1 += w * c,
                None => out.push((i, w * c)),
            }
        }
        out.retain(|o| o.1 != 0.0);
        (out, constant)
    }

    fn add(&mut self, entries: &[(usize, f64)], rhs: f64) {
        for &(column, value) in entries {
            self.columns[column].push((self.b.len(), value));
        }
        self.b.push(rhs);
    }

    /// The path length `|G x + g|^2` as `x' P x / 2 + q' x`; `P` is given by its upper triangle.
    fn set_objective(&mut self, steps: &[(usize, Vec<f64>)]) {
        let (n, free) = (self.n, self.segments - 1);
        let w = 2.0 * ETA / self.scale.path;
        // The same for every coordinate, but for the constants.
        let mut p = vec![vec![0.0; free]; free];
        self.q = vec![0.0; free * n + 2];
        self.q[free * n + 1] = 1.0;
        for (first, weights) in steps {
            for l in 0..n {
                let (row, constant) = self.free(*first, weights, l);
                for &(i, c) in &row {
                    self.q[i * n + l] += w * (c * constant);
                    for &(j, d) in row.iter().filter(|_| l == 0) {
                        p[i][j] += w * (c * d);
                    }
                }
            }
        }
        let (mut colptr, mut rowval, mut nzval) = (vec![0], vec![], vec![]);
        for j in 0..free * n {
            for i in (0..=j / n).filter(|&i| p[i][j / n] != 0.0) {
                rowval.push(i * n + j % n);
                nzval.push(p[i][j / n]);
            }
            colptr.push(rowval.len());
        }
        colptr.extend([rowval.len(); 2]);
        self.p = CscMatrix::new(free * n + 2, free * n + 2, colptr, rowval, nzval);
    }

    /// Solve with the rows of the cuts. An error only for a row that weighs no free point.
    pub fn solve(&self, cuts: &[Row]) -> Result<Solution, String> {
        let start = Instant::now();
        let (n, time) = (self.n, (self.segments - 1) * self.n);
        let fixed_rows = self.b.len();
        let mut b = self.b.clone();
        let mut added: Vec<Vec<(usize, f64)>> = vec![vec![]; time + 2];
        for row in cuts {
            let (mut constant, mut empty) = (0.0, true);
            for l in 0..n {
                let weights: Vec<f64> = (0..4).map(|j| row.c[j * n + l]).collect();
                let (free, e) = self.free(row.k, &weights, l);
                constant += e;
                for (i, c) in free {
                    added[i * n + l].push((b.len(), c));
                    empty = false;
                }
            }
            if empty {
                return Err("a cut row must weigh a free control point".into());
            }
            b.push(-row.d - row.eps - constant);
        }
        let linear = b.len();
        debug_assert_eq!(linear, fixed_rows + cuts.len());
        // t1^2 <= t2 as |(2 t1, t2 - 1)| <= t2 + 1.
        added[time].push((linear + 1, -2.0));
        added[time + 1].extend([(linear, -1.0), (linear + 2, -1.0)]);
        b.extend([1.0, 0.0, -1.0]);
        let entries = |c: usize| self.columns[c].iter().chain(&added[c]);
        let (mut colptr, mut rowval, mut nzval) = (vec![0], vec![], vec![]);
        for c in 0..time + 2 {
            rowval.extend(entries(c).map(|e| e.0));
            nzval.extend(entries(c).map(|e| e.1));
            colptr.push(rowval.len());
        }
        let a = CscMatrix::new(b.len(), time + 2, colptr, rowval, nzval);
        let settings: DefaultSettings<f64> = DefaultSettingsBuilder::default()
            .verbose(false)
            .direct_solve_method("qdldl".into())
            .tol_feas(TOL)
            .tol_gap_abs(TOL)
            .tol_gap_rel(TOL)
            // Many nearly equal rows make the system ill-conditioned; the default is 1e-13.
            .iterative_refinement_reltol(1e-14)
            .build()
            .map_err(|e| e.to_string())?;
        let assembled = start.elapsed().as_secs_f64();
        let cones = [NonnegativeConeT(linear), SecondOrderConeT(3)];
        let mut solver = DefaultSolver::new(&self.p, &self.q, &a, &b, &cones, settings)
            .map_err(|e| e.to_string())?;
        solver.solve();
        let seconds = [assembled, start.elapsed().as_secs_f64() - assembled];
        let answer = &solver.solution;
        let nan = f64::NAN;
        let mut out = Solution {
            status: snake(&format!("{:?}", answer.status)),
            b: None,
            t1: nan,
            t2: nan,
            objective: nan,
            violation: nan,
            iterations: answer.iterations,
            seconds,
        };
        if answer.status != SolverStatus::Solved {
            return Ok(out);
        }
        let x = &answer.x;
        let points = self.spline(x);
        (out.t1, out.t2) = (x[time] * self.scale.h, x[time + 1] * (self.scale.h * self.scale.h));
        out.objective = self.scale.objective(&points, out.t2);
        let mut lhs = vec![0.0; b.len()];
        for (c, x) in x.iter().enumerate() {
            entries(c).for_each(|&(row, value)| lhs[row] += value * x);
        }
        let over = lhs.iter().zip(&b).take(linear).map(|(l, b)| l - b);
        out.violation = over.fold(x[time] * x[time] - x[time + 1], f64::max).max(0.0);
        out.b = Some(points);
        Ok(out)
    }

    /// All control points from the free ones.
    fn spline(&self, x: &[f64]) -> Vec<Vec<f64>> {
        let point = |j: usize| {
            let coordinate = |l: usize| {
                let (free, constant) = self.free(j, &[1.0], l);
                free.iter().map(|&(i, c)| c * x[i * self.n + l]).sum::<f64>() + constant
            };
            (0..self.n).map(coordinate).collect()
        };
        (0..self.segments + 3).map(point).collect()
    }
}

/// `"PrimalInfeasible"` to `"primal_infeasible"`.
fn snake(name: &str) -> String {
    let mut out = String::new();
    for c in name.chars() {
        if c.is_uppercase() && !out.is_empty() {
            out.push('_');
        }
        out.push(c.to_ascii_lowercase());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spline::curve::tests::vector;
    use crate::spline::curve::{bezier, point_row, Plane};
    use crate::testing::Rng;

    fn limits(n: usize) -> Limits {
        let all = |x: f64| vec![x; n];
        Limits { q_min: all(-2.0), q_max: all(2.0), v_max: all(1.5), a_max: all(4.0) }
    }

    /// The largest velocity and acceleration, over their limits at timestep `h`, on `steps` points of
    /// each segment.
    fn sampled(b: &Spline, h: f64, lim: &Limits, steps: usize) -> [f64; 2] {
        let mut out = [0.0f64; 2];
        for k in 0..b.len() - 3 {
            let q = bezier(b, k);
            for i in 0..=steps {
                let (u, l) = (i as f64 / steps as f64, 0..lim.v_max.len());
                let v = 1.0 - u;
                for l in l {
                    let d = |i: usize| q[i + 1][l] - q[i][l];
                    let speed = 3.0 * (v * v * d(0) + 2.0 * u * v * d(1) + u * u * d(2)) / h;
                    let bend = 6.0 * (v * (d(1) - d(0)) + u * (d(2) - d(1))) / (h * h);
                    out[0] = out[0].max(speed.abs() / lim.v_max[l]);
                    out[1] = out[1].max(bend.abs() / lim.a_max[l]);
                }
            }
        }
        out
    }

    /// Rest at both ends whatever the free points, C2, and the answer meets every limit: its
    /// acceleration row is attained by the curve, its velocity rows bound it.
    #[test]
    fn answers_are_curves_at_rest_within_the_limits() {
        let mut rng = Rng::new(23);
        for trial in 0..60 {
            let (n, segments) = (1 + trial % 4, 3 + trial % 9);
            let (start, goal) = (vector(&mut rng, n), vector(&mut rng, n));
            let scale = Scale { h: rng.uniform(0.1, 0.5), path: 0.3 };
            let lim = limits(n);
            let problem = Problem::new(&start, &goal, segments, &lim, scale);
            let x: Vec<f64> = vector(&mut rng, (segments - 1) * n);
            for b in [problem.spline(&x), problem.solve(&[]).unwrap().b.unwrap()] {
                let (first, last) = (bezier(&b, 0), bezier(&b, segments - 1));
                for l in 0..n {
                    for q in [&first[0], &first[1]] {
                        assert!((q[l] - start[l]).abs() < 1e-14);
                    }
                    for q in [&last[2], &last[3]] {
                        assert!((q[l] - goal[l]).abs() < 1e-14);
                    }
                    let bend = 6.0 * (first[2][l] - first[1][l]);
                    assert!((bend - 3.0 * (b[2][l] - start[l])).abs() < 1e-13);
                }
            }
            let s = problem.solve(&[]).unwrap();
            let b = s.b.as_ref().unwrap();
            let h = s.t1.max(s.t2.sqrt());
            assert!(s.violation < 1e-7, "{}", s.violation);
            let [v, a] = sampled(b, h, &lim, 200);
            assert!(v < 1.0 + 1e-7 && a < 1.0 + 1e-7, "{v} {a}");
            assert!(v > 0.7 || a > 1.0 - 1e-6, "some limit is what stops it: {v} {a}");
            assert!(b.iter().flatten().all(|x| x.abs() < 3.0));
        }
    }

    /// No feasible neighbour is better, with rows that bind.
    #[test]
    fn answers_are_optimal() {
        let mut rng = Rng::new(24);
        let mut binding = 0;
        for _ in 0..40 {
            let (n, segments) = (2, 6);
            let (start, goal) = (vec![-0.8, 0.0], vec![0.8, 0.1]);
            let scale = Scale { h: 0.3, path: 0.5 };
            let problem = Problem::new(&start, &goal, segments, &limits(n), scale);
            let plane = Plane { a: vec![0.0, -1.0], b: rng.uniform(0.1, 0.4) };
            let cuts: Vec<Row> =
                (0..4).map(|i| point_row(3, &TO_BEZIER[i], &plane, 1e-4)).collect();
            let s = problem.solve(&cuts).unwrap();
            assert_eq!(s.status, "solved");
            let b = s.b.unwrap();
            assert!(cuts.iter().all(|r| r.margin(&b) >= r.eps - 1e-8));
            binding += cuts.iter().any(|r| r.margin(&b) < r.eps + 1e-6) as usize;
            // Any point between the answer and another feasible curve is feasible.
            let other = problem.solve(&[]).unwrap();
            assert!(other.objective <= s.objective + 1e-9);
            let tighter: Vec<Row> = cuts.iter().map(|r| Row { eps: 0.05, ..r.clone() }).collect();
            assert!(problem.solve(&tighter).unwrap().objective >= s.objective - 1e-8);
            // The objective reported is that of the curve reported.
            assert!((scale.objective(&b, s.t2) - s.objective).abs() < 1e-14);
        }
        assert!(binding > 30);
        let problem = Problem::new(&[0.0], &[1.0], 4, &limits(1), Scale { h: 0.3, path: 0.5 });
        let wall = |b: f64, a: f64| point_row(1, &TO_BEZIER[2], &Plane { a: vec![a], b }, 1e-4);
        let status = problem.solve(&[wall(0.5, 1.0), wall(0.5, -1.0)]).unwrap().status;
        assert_eq!(status, "primal_infeasible");
        // On a fixed point there is nothing to solve for.
        assert!(problem
            .solve(&[point_row(0, &TO_BEZIER[1], &Plane { a: vec![1.0], b: 0.0 }, 0.0)])
            .is_err());
    }
}
