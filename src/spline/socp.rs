//! The spline optimizer: a second-order cone problem in the free control points `x` and the time
//! ladder `t1, t2`, solved with Clarabel.
//!
//! The ends are eliminated ([`super::boundary`]), so there are no equality rows. With
//! `D_k = B_{k+2} - B_{k+1}` and `A_k = B_k - 2 B_{k+1} + B_{k+2}`:
//!
//! ```text
//! minimise    t2 / h_ref^2 + ETA sum_k |D_k|^2 / path_ref
//! subject to  t1^2 <= t2,   |D_k| <= v_max t1,   |A_k| <= a_max t2     componentwise
//!             q_min <= every Bezier control point that is not fixed <= q_max
//!             the rows of the cuts
//!             t1 above a chord of sqrt(t2), if asked
//! ```
//!
//! The solver works in `t1 / h_ref` and `t2 / h_ref^2`, each limit row divided by its limit at `h_ref`.

use std::time::Instant;

use clarabel::algebra::CscMatrix;
use clarabel::solver::{
    DefaultSettings, DefaultSettingsBuilder, DefaultSolver, IPSolver, NonnegativeConeT,
    SecondOrderConeT, SolverStatus,
};

use super::active_set::{Cost, Rows};
use super::boundary::{Affine, Boundary};
use super::curve::{Row, Spline, TO_BEZIER};
use crate::cutbuilder::{dot, sub};

/// The weight of the path length, which breaks ties between curves of equal duration.
const ETA: f64 = 1e-4;
/// How far (rad or m) a point that is fixed may be outside its limits.
const FIXED_TOL: f64 = 1e-9;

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

/// The steps `D_k` that depend on more than the ends: all of them, or all but the first and the last.
fn steps(ends: &Boundary) -> std::ops::Range<usize> {
    let skip = usize::from(!ends.is_free());
    skip..ends.segments - skip
}

fn path_energy(b: &Spline, ends: &Boundary) -> f64 {
    steps(ends).map(|k| sub(&b[k + 2], &b[k + 1])).map(|d| dot(&d, &d)).sum()
}

impl Scale {
    pub fn of(b: &Spline, h: f64, ends: &Boundary) -> Scale {
        Scale { h, path: path_energy(b, ends) }
    }

    /// The objective of a curve; at timestep `h`, `t2 = h^2`.
    pub fn objective(&self, b: &Spline, t2: f64, ends: &Boundary) -> f64 {
        t2 / (self.h * self.h) + ETA * path_energy(b, ends) / self.path
    }
}

/// `t1 >= share (sqrt(low) + (t2 - low) / (sqrt(high) + sqrt(low)))`: above `share` of the chord of the
/// square root between two values of `t2`. It leaves in every curve with `t1 = sqrt(t2)` between them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Secant {
    pub low: f64,
    pub high: f64,
    pub share: f64,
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
    pub iterations: usize,
    /// Wall time to build the matrices, and in the solver (s).
    pub seconds: [f64; 2],
}

/// A row `sum value x[column] <= bound` on the variables: the free points, then `t1` and `t2`, scaled.
pub type Linear = (Vec<(usize, f64)>, f64);

/// The problem without its cuts, built once.
pub struct Problem {
    n: usize,
    ends: Boundary,
    scale: Scale,
    p: CscMatrix<f64>,
    q: Vec<f64>,
    /// The same cost by its blocks: between free points in any one coordinate, between them and the
    /// times, and between those.
    blocks: Cost,
    /// The entries `(row, value)` of every column, and the right-hand sides.
    columns: Vec<Vec<(usize, f64)>>,
    b: Vec<f64>,
}

impl Problem {
    /// An error if an end is outside the position limits. The velocities at the ends must be within
    /// theirs, as the rows that only say so are left out.
    pub fn new(ends: Boundary, limits: &Limits, scale: Scale) -> Result<Problem, String> {
        let (n, segments) = (ends.dim(), ends.segments);
        let time = ends.free_points().1 * n;
        let steps = steps(&ends);
        let [first, last] = ends.accelerates();
        let mut out = Problem {
            n,
            ends,
            scale,
            p: CscMatrix::zeros((0, 0)),
            q: vec![],
            blocks: Cost {
                n,
                points: vec![],
                mixed: [vec![], vec![]],
                times: [[0.0; 2]; 2],
                q: vec![],
            },
            columns: vec![vec![]; time + 2],
            b: vec![],
        };
        // Without an acceleration, the first and the last step and bend say nothing but `v <= v_max`.
        let (from, to) =
            (if first { 0 } else { steps.start }, if last { segments } else { steps.end });
        let velocity: Vec<(usize, Vec<f64>)> =
            (from..to).map(|k| (k + 1, vec![-1.0, 1.0])).collect();
        let acceleration: Vec<(usize, Vec<f64>)> =
            (from..=to).map(|k| (k, vec![1.0, -2.0, 1.0])).collect();
        let v: Vec<f64> = limits.v_max.iter().map(|v| v * scale.h).collect();
        let a: Vec<f64> = limits.a_max.iter().map(|a| a * (scale.h * scale.h)).collect();
        for (stencils, limit, own) in [(&velocity, v, 0), (&acceleration, a, 1)] {
            for sign in [1.0, -1.0] {
                for (first, weights) in stencils {
                    for (l, limit) in limit.iter().enumerate() {
                        let row = out.ends.combine(*first, weights, l);
                        out.add(&row, l, sign / limit, Some(own), 0.0)?;
                    }
                }
            }
        }
        // Each once: a segment starts where the one before it ends.
        let own = |k: usize| TO_BEZIER[usize::from(k > 0)..].iter().map(move |w| (k, w));
        let points: Vec<(usize, &[f64; 4])> = (0..segments).flat_map(own).collect();
        for (sign, bound) in [(1.0, &limits.q_max), (-1.0, &limits.q_min)] {
            for (first, weights) in &points {
                for (l, bound) in bound.iter().enumerate() {
                    let row = out.ends.combine(*first, &weights[..], l);
                    out.add(&row, l, sign, None, *bound)?;
                }
            }
        }
        out.set_objective(steps);
        Ok(out)
    }

    /// The row `sign row <= sign bound`, with `-1` on its own time column if it has one. One that
    /// nothing can change is left out, if it holds.
    fn add(
        &mut self,
        row: &Affine,
        l: usize,
        sign: f64,
        own: Option<usize>,
        bound: f64,
    ) -> Result<(), String> {
        let time = self.columns.len() - 2;
        let units = [self.scale.h, self.scale.h * self.scale.h];
        let mut entries: Vec<(usize, f64)> =
            row.free.iter().map(|&(i, c)| (i * self.n + l, sign * c)).collect();
        for s in 0..2 {
            let value = sign * row.time[s] * units[s] - f64::from(u8::from(own == Some(s)));
            if value != 0.0 {
                entries.push((time + s, value));
            }
        }
        let rhs = if own.is_some() { -sign * row.constant } else { sign * (bound - row.constant) };
        if entries.is_empty() {
            if rhs < -FIXED_TOL {
                return Err(format!("an end is outside the position limits in coordinate {l}"));
            }
            return Ok(());
        }
        for (column, value) in entries {
            self.columns[column].push((self.b.len(), value));
        }
        self.b.push(rhs);
        Ok(())
    }

    /// The path length `|G x + g|^2` as `x' P x / 2 + q' x`, `x` with the two times; `P` is given by its
    /// upper triangle.
    fn set_objective(&mut self, steps: std::ops::Range<usize>) {
        let (n, free) = (self.n, self.ends.free_points().1);
        let time = free * n;
        let w = 2.0 * ETA / self.scale.path;
        let units = [self.scale.h, self.scale.h * self.scale.h];
        // Between free points the same for every coordinate.
        let mut p = vec![vec![0.0; free]; free];
        // With the times, by time and row; the rows are the free points' and the times'.
        let mut with_time = [vec![0.0; time + 2], vec![0.0; time + 2]];
        self.q = vec![0.0; time + 2];
        self.q[time + 1] = 1.0;
        for k in steps {
            for l in 0..n {
                let row = self.ends.combine(k + 1, &[-1.0, 1.0], l);
                let own = [row.time[0] * units[0], row.time[1] * units[1]];
                for &(i, c) in &row.free {
                    self.q[i * n + l] += w * (c * row.constant);
                    for &(j, d) in row.free.iter().filter(|_| l == 0) {
                        p[i][j] += w * (c * d);
                    }
                    for s in 0..2 {
                        with_time[s][i * n + l] += w * (c * own[s]);
                    }
                }
                for s in 0..2 {
                    self.q[time + s] += w * (own[s] * row.constant);
                    for r in 0..=s {
                        with_time[s][time + r] += w * (own[r] * own[s]);
                    }
                }
            }
        }
        let (mut colptr, mut rowval, mut nzval) = (vec![0], vec![], vec![]);
        for j in 0..time {
            for i in (0..=j / n).filter(|&i| p[i][j / n] != 0.0) {
                rowval.push(i * n + j % n);
                nzval.push(p[i][j / n]);
            }
            colptr.push(rowval.len());
        }
        for column in &with_time {
            for (i, value) in column.iter().enumerate().filter(|(_, v)| **v != 0.0) {
                rowval.push(i);
                nzval.push(*value);
            }
            colptr.push(rowval.len());
        }
        self.p = CscMatrix::new(time + 2, time + 2, colptr, rowval, nzval);
        let cross = with_time[1][time];
        self.blocks = Cost {
            n,
            points: p,
            times: [[with_time[0][time], cross], [cross, with_time[1][time + 1]]],
            mixed: with_time.map(|mut column| {
                column.truncate(time);
                column
            }),
            q: self.q.clone(),
        };
    }

    pub fn objective(&self, b: &Spline, t2: f64) -> f64 {
        self.scale.objective(b, t2, &self.ends)
    }

    /// A timestep as the solver has it.
    pub fn scaled(&self, t: f64) -> f64 {
        t / self.scale.h
    }

    /// The columns of `t1` and `t2`.
    pub fn time_columns(&self) -> [usize; 2] {
        [self.columns.len() - 2, self.columns.len() - 1]
    }

    /// The cost, and the rows that are always there.
    pub fn quadratic(&self) -> (Cost, Rows) {
        let mut rows = vec![vec![]; self.b.len()];
        for (c, entries) in self.columns.iter().enumerate() {
            entries.iter().for_each(|&(row, value)| rows[row].push((c, value)));
        }
        let mut out = Rows::default();
        rows.iter().zip(&self.b).for_each(|(row, b)| out.push(row, *b));
        (self.blocks.clone(), out)
    }

    /// The row of a cut on the variables. An error if nothing can change it.
    pub fn cut_row(&self, row: &Row) -> Result<Linear, String> {
        let (first, count) = self.ends.free_points();
        if first <= row.k && row.k + 4 <= first + count {
            // Away from the ends its control points are the variables.
            let from = (row.k - first) * self.n;
            let used = row.c.iter().enumerate().filter(|(_, c)| **c != 0.0);
            let entries: Vec<_> = used.map(|(i, &c)| (from + i, c)).collect();
            return Ok((entries, -row.d - row.eps));
        }
        let [t1, t2] = self.time_columns();
        let (free, own, constant) = self.ends.row(row);
        if free.is_empty() && own == [0.0; 2] {
            return Err("a cut row must weigh a free control point".into());
        }
        let units = [self.scale.h, self.scale.h * self.scale.h];
        let mut entries: Vec<(usize, f64)> =
            free.into_iter().map(|(i, l, c)| (i * self.n + l, c)).collect();
        for (s, column) in [t1, t2].into_iter().enumerate().filter(|&(s, _)| own[s] != 0.0) {
            entries.push((column, own[s] * units[s]));
        }
        entries.sort_by_key(|e| e.0);
        Ok((entries, -row.d - row.eps - constant))
    }

    pub fn chord_row(&self, Secant { low, high, share }: Secant) -> Linear {
        let ([t1, t2], h) = (self.time_columns(), self.scale.h);
        let slope = 1.0 / (high.sqrt() + low.sqrt());
        let entries = vec![(t1, -1.0), (t2, share * slope * (h * h) / h)];
        (entries, -share * (low.sqrt() - low * slope) / h)
    }

    /// Solve with more rows by Clarabel to the tolerance `tol`, with the cone `t1^2 <= t2` or without it.
    pub fn clarabel(&self, more: &[Linear], cone: bool, tol: f64) -> Result<Solution, String> {
        let start = Instant::now();
        let [time, _] = self.time_columns();
        let mut b = self.b.clone();
        let mut added: Vec<Vec<(usize, f64)>> = vec![vec![]; time + 2];
        for (entries, rhs) in more {
            entries.iter().for_each(|&(c, value)| added[c].push((b.len(), value)));
            b.push(*rhs);
        }
        let linear = b.len();
        let mut cones = vec![NonnegativeConeT(linear)];
        if cone {
            // t1^2 <= t2 as |(2 t1, t2 - 1)| <= t2 + 1.
            added[time].push((linear + 1, -2.0));
            added[time + 1].extend([(linear, -1.0), (linear + 2, -1.0)]);
            b.extend([1.0, 0.0, -1.0]);
            cones.push(SecondOrderConeT(3));
        }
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
            .tol_feas(tol)
            .tol_gap_abs(tol)
            .tol_gap_rel(tol)
            // Many nearly equal rows make the system ill-conditioned; the default is 1e-13.
            .iterative_refinement_reltol(1e-14)
            .build()
            .map_err(|e| e.to_string())?;
        let assembled = start.elapsed().as_secs_f64();
        let mut solver = DefaultSolver::new(&self.p, &self.q, &a, &b, &cones, settings)
            .map_err(|e| e.to_string())?;
        solver.solve();
        let seconds = [assembled, start.elapsed().as_secs_f64() - assembled];
        let answer = &solver.solution;
        let status = snake(&format!("{:?}", answer.status));
        let x = (answer.status == SolverStatus::Solved).then_some(&answer.x[..]);
        Ok(self.solution(status, x, more, cone, answer.iterations as usize, seconds))
    }

    /// The solution at the variables `x`, if there is one. How far it breaks the time ladder is only
    /// counted if it had the cone.
    pub fn solution(
        &self,
        status: String,
        x: Option<&[f64]>,
        more: &[Linear],
        cone: bool,
        iterations: usize,
        seconds: [f64; 2],
    ) -> Solution {
        let nan = f64::NAN;
        let mut out = Solution {
            status,
            b: None,
            t1: nan,
            t2: nan,
            objective: nan,
            violation: nan,
            iterations,
            seconds,
        };
        let Some(x) = x else { return out };
        let ([time, _], h) = (self.time_columns(), self.scale.h);
        (out.t1, out.t2) = (x[time] * h, x[time + 1] * (h * h));
        let points = self.spline(x, [out.t1, out.t2]);
        out.objective = self.scale.objective(&points, out.t2, &self.ends);
        let mut lhs = vec![0.0; self.b.len()];
        for (c, x) in x.iter().enumerate() {
            self.columns[c].iter().for_each(|&(row, value)| lhs[row] += value * x);
        }
        let over = lhs.iter().zip(&self.b).map(|(l, b)| l - b);
        let more = more.iter().map(|(row, b)| row.iter().map(|(c, v)| v * x[*c]).sum::<f64>() - b);
        let ladder = if cone { x[time] * x[time] - x[time + 1] } else { 0.0 };
        out.violation = over.chain(more).fold(ladder, f64::max).max(0.0);
        out.b = Some(points);
        out
    }

    /// All control points from the free ones and the times.
    fn spline(&self, x: &[f64], time: [f64; 2]) -> Vec<Vec<f64>> {
        let point = |j: usize| {
            let coordinate = |l: usize| {
                let p = self.ends.combine(j, &[1.0], l);
                let free = p.free.iter().map(|&(i, c)| c * x[i * self.n + l]).sum::<f64>();
                free + p.constant + (p.time[0] * time[0] + p.time[1] * time[1])
            };
            (0..self.n).map(coordinate).collect()
        };
        (0..self.ends.segments + 3).map(point).collect()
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
    use crate::cutbuilder::TOL;

    impl Problem {
        fn solve(&self, cuts: &[Row], secant: Option<Secant>) -> Result<Solution, String> {
            let mut more = cuts.iter().map(|c| self.cut_row(c)).collect::<Result<Vec<_>, _>>()?;
            more.extend(secant.map(|s| self.chord_row(s)));
            self.clarabel(&more, true, TOL)
        }
    }

    use crate::spline::boundary::BoundaryAccelMode;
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
            let ends = Boundary::at_rest(&start, &goal, segments);
            let problem = Problem::new(ends, &lim, scale).unwrap();
            let x: Vec<f64> = vector(&mut rng, (segments - 1) * n);
            for b in [problem.spline(&x, [0.0; 2]), problem.solve(&[], None).unwrap().b.unwrap()] {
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
            let s = problem.solve(&[], None).unwrap();
            let b = s.b.as_ref().unwrap();
            let h = s.t1.max(s.t2.sqrt());
            assert!(s.violation < 1e-7, "{}", s.violation);
            let [v, a] = sampled(b, h, &lim, 200);
            assert!(v < 1.0 + 1e-7 && a < 1.0 + 1e-7, "{v} {a}");
            assert!(v > 0.7 || a > 1.0 - 1e-6, "some limit is what stops it: {v} {a}");
            assert!(b.iter().flatten().all(|x| x.abs() < 3.0));
        }
    }

    fn random_ends(rng: &mut Rng, n: usize, segments: usize, bends: bool) -> Boundary {
        let mut pair =
            |size: f64| [0, 1].map(|_| vector(rng, n).iter().map(|x| size * x).collect());
        let (q, v, a): ([_; 2], [_; 2], [Vec<f64>; 2]) = (pair(1.0), pair(1.4), pair(3.9));
        let mut ends = Boundary::moving(q, v, segments);
        // A coordinate at rest, whose points at the ends are fixed.
        ends.v[0][0] = 0.0;
        if bends {
            let [a_start, a_goal] = a;
            ends.accel = BoundaryAccelMode::Prescribed { a_start, a_goal };
        }
        ends
    }

    /// Whatever the free points: the curve has the position, velocity and acceleration at its ends.
    #[test]
    fn ends_are_as_prescribed() {
        let mut rng = Rng::new(31);
        for trial in 0..200 {
            let (n, segments, h) = (1 + trial % 3, 4 + trial % 6, rng.uniform(0.05, 0.5));
            let ends = random_ends(&mut rng, n, segments, trial % 2 == 0);
            let (first, count) = ends.free_points();
            assert_eq!((first, count), (3, segments - 3));
            let problem =
                Problem::new(ends.clone(), &limits(n), Scale { h: 0.3, path: 0.4 }).unwrap();
            let b = problem.spline(&vector(&mut rng, count * n), [h, h * h]);
            let BoundaryAccelMode::Prescribed { a_start, a_goal } = &ends.accel else { panic!() };
            let q = [bezier(&b, 0), bezier(&b, segments - 1)];
            for l in 0..n {
                // From the Bezier control points of the first and the last segment.
                let (p, r) = (|i: usize| q[0][i][l], |i: usize| q[1][3 - i][l]);
                for (at, sign, e, a) in
                    [(&p as &dyn Fn(usize) -> f64, 1.0, 0, a_start), (&r, -1.0, 1, a_goal)]
                {
                    assert!((at(0) - ends.q[e][l]).abs() < 1e-14);
                    assert!((sign * 3.0 * (at(1) - at(0)) / h - ends.v[e][l]).abs() < 1e-12);
                    let bend = 6.0 * (at(2) - 2.0 * at(1) + at(0)) / (h * h);
                    assert!((bend - a[l]).abs() < 1e-10, "{bend} {}", a[l]);
                }
            }
        }
    }

    /// The matrices say of any point what the curve itself says, and hold no row without a coefficient.
    #[test]
    fn the_problem_is_that_of_the_curve() {
        let mut rng = Rng::new(32);
        for trial in 0..200 {
            let (n, segments) = (1 + trial % 3, 4 + trial % 6);
            let bends = trial % 2 == 0;
            let mut ends = random_ends(&mut rng, n, segments, bends);
            if trial % 5 == 0 {
                ends = Boundary::at_rest(&ends.q[0], &ends.q[1], segments);
            }
            let (scale, lim) = (Scale { h: rng.uniform(0.1, 0.5), path: 0.4 }, limits(n));
            let problem = Problem::new(ends.clone(), &lim, scale).unwrap();
            let time = ends.free_points().1 * n;
            let mut x = vector(&mut rng, time);
            x.extend([rng.uniform(0.1, 2.0), rng.uniform(0.1, 3.0)]);
            let (t1, t2) = (x[time] * scale.h, x[time + 1] * scale.h * scale.h);
            let b = problem.spline(&x, [t1, t2]);
            let mut slack = problem.b.clone();
            let mut filled = vec![false; slack.len()];
            for (column, x) in problem.columns.iter().zip(&x) {
                for &(row, value) in column {
                    assert!(value != 0.0);
                    slack[row] -= value * x;
                    filled[row] = true;
                }
            }
            assert!(filled.iter().all(|f| *f), "no row is empty");
            // Every limit, from the curve; those of fixed quantities are not among the rows.
            let mut want = vec![];
            for l in 0..n {
                for k in 0..=segments {
                    if k < segments {
                        let d = b[k + 2][l] - b[k + 1][l];
                        want.extend(
                            [1.0, -1.0].map(|s| t1 / scale.h - s * d / (lim.v_max[l] * scale.h)),
                        );
                        want.extend(bezier(&b, k).iter().flat_map(|p| [2.0 - p[l], p[l] + 2.0]));
                    }
                    let a = b[k][l] - 2.0 * b[k + 1][l] + b[k + 2][l];
                    let unit = scale.h * scale.h;
                    want.extend([1.0, -1.0].map(|s| t2 / unit - s * a / (lim.a_max[l] * unit)));
                }
            }
            let found = |s: &f64| want.iter().any(|w| (w - s).abs() < 1e-11);
            assert!(slack.iter().all(found));
            // Unless an acceleration is given, a step and a bend less at each end.
            let steps = if ends.is_free() || bends { segments } else { segments - 2 };
            assert!(problem.b.len() >= 2 * n * (2 * steps + 1));
            // The objective, up to a constant and the terms of the given velocity alone.
            let p = &problem.p;
            let value = |x: &[f64]| {
                let mut v = dot(&problem.q, x);
                for c in 0..x.len() {
                    for e in p.colptr[c]..p.colptr[c + 1] {
                        let r = p.rowval[e];
                        assert!(r <= c, "the upper triangle");
                        v += p.nzval[e] * x[r] * x[c] * if r == c { 0.5 } else { 1.0 };
                    }
                }
                v
            };
            let mut y = vector(&mut rng, time);
            y.extend([rng.uniform(0.1, 2.0), rng.uniform(0.1, 3.0)]);
            let times = [y[time] * scale.h, y[time + 1] * scale.h * scale.h];
            let other = scale.objective(&problem.spline(&y, times), times[1], &ends);
            let gap = scale.objective(&b, t2, &ends) - other;
            assert!((value(&x) - value(&y) - gap).abs() < 1e-11);
            // Convex: without the linear part it is a sum of squares.
            let z: Vec<f64> = x.iter().zip(&y).map(|(x, y)| x - y).collect();
            assert!(value(&z) - dot(&problem.q, &z) >= -1e-15);
        }
    }

    /// Without a chord the cone lets `t1` fall short of `sqrt(t2)` where that shortens the way to the first
    /// free point. The chord takes that away, and leaves in what it passes through.
    #[test]
    fn the_chord_closes_the_ladder() {
        // Away from the goal at speed, so that turning round takes all the acceleration there is.
        let ends = Boundary::moving([vec![0.0], vec![1.0]], [vec![-1.4], vec![0.0]], 12);
        let problem = Problem::new(ends, &limits(1), Scale { h: 0.2, path: 0.1 }).unwrap();
        let first = problem.solve(&[], None).unwrap();
        assert!(first.t1 < 0.99 * first.t2.sqrt(), "{} {}", first.t1, first.t2.sqrt());
        let high = 0.04;
        let (mut low, mut last) = (first.t2, first);
        for _ in 0..20 {
            let s = problem.solve(&[], Some(Secant { low, high, share: 1.0 })).unwrap();
            assert!(s.t2 >= last.t2 * (1.0 - 1e-7));
            (low, last) = (s.t2, s);
        }
        assert!((last.t1 / last.t2.sqrt() - 1.0).abs() < 1e-6);
        // Curves with their timestep in the ladder are what the chord is for: it cuts none off.
        for i in 0..=10 {
            let t2: f64 = low + (high - low) * f64::from(i) / 10.0;
            let chord = low.sqrt() + (t2 - low) / (high.sqrt() + low.sqrt());
            assert!(t2.sqrt() >= chord - 1e-15);
        }
    }

    #[test]
    fn an_end_outside_the_limits_is_an_error() {
        for (q, v) in
            [([2.5, 0.0], [0.0, 0.0]), ([2.5, 0.0], [1.0, 0.0]), ([0.0, -2.5], [0.0, 0.0])]
        {
            let ends = Boundary::moving(q.map(|q| vec![q]), v.map(|v| vec![v]), 6);
            assert!(Problem::new(ends, &limits(1), Scale { h: 0.3, path: 0.5 }).is_err());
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
            let ends = Boundary::at_rest(&start, &goal, segments);
            let problem = Problem::new(ends.clone(), &limits(n), scale).unwrap();
            let plane = Plane { a: vec![0.0, -1.0], b: rng.uniform(0.1, 0.4) };
            let cuts: Vec<Row> =
                (0..4).map(|i| point_row(3, &TO_BEZIER[i], &plane, 1e-4)).collect();
            let s = problem.solve(&cuts, None).unwrap();
            assert_eq!(s.status, "solved");
            let b = s.b.unwrap();
            assert!(cuts.iter().all(|r| r.margin(&b) >= r.eps - 1e-8));
            binding += cuts.iter().any(|r| r.margin(&b) < r.eps + 1e-6) as usize;
            // Any point between the answer and another feasible curve is feasible.
            let other = problem.solve(&[], None).unwrap();
            assert!(other.objective <= s.objective + 1e-9);
            let tighter: Vec<Row> = cuts.iter().map(|r| Row { eps: 0.05, ..r.clone() }).collect();
            assert!(problem.solve(&tighter, None).unwrap().objective >= s.objective - 1e-8);
            // The objective reported is that of the curve reported.
            assert!((scale.objective(&b, s.t2, &ends) - s.objective).abs() < 1e-14);
        }
        assert!(binding > 30);
        let ends = Boundary::at_rest(&[0.0], &[1.0], 4);
        let problem = Problem::new(ends, &limits(1), Scale { h: 0.3, path: 0.5 }).unwrap();
        let wall = |b: f64, a: f64| point_row(1, &TO_BEZIER[2], &Plane { a: vec![a], b }, 1e-4);
        let status = problem.solve(&[wall(0.5, 1.0), wall(0.5, -1.0)], None).unwrap().status;
        assert_eq!(status, "primal_infeasible");
        // On a fixed point there is nothing to solve for.
        assert!(problem
            .solve(&[point_row(0, &TO_BEZIER[1], &Plane { a: vec![1.0], b: 0.0 }, 0.0)], None)
            .is_err());
    }
}
