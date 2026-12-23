//! The optimizer of one run: which solver it uses, and what it keeps from one solve to the next.

use std::time::Instant;

use super::active_set::ActiveSet;
use super::curve::Row;
use super::socp::{Linear, Problem, Secant, Solution};
use super::tangent::Tangents;
use crate::cutbuilder::TOL;

/// The tolerance of a coarse solve.
pub const COARSE: f64 = 1e-4;
/// The ladder `t1^2 <= t2` may be broken by this much, relative, when it is held by tangents.
const LADDER: f64 = 1e-6;
/// The tangents to begin with, and where, in the seed's timestep.
const TANGENTS: (usize, [f64; 2]) = (6, [0.1, 2.0]);
/// More tangents than this in one solve do not happen; the cone takes over.
const MAX_TANGENTS: usize = 30;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Solver {
    /// Clarabel, the time ladder as a cone.
    ClarabelCone,
    /// Clarabel, the time ladder by tangents.
    ClarabelTangents,
    /// The dual active set method from its last working set, the time ladder by tangents. Clarabel
    /// solves what it cannot.
    ActiveSet,
}

impl Solver {
    pub fn parse(name: &str) -> Result<Solver, String> {
        match name {
            "clarabel-socp" => Ok(Solver::ClarabelCone),
            "clarabel-qp" => Ok(Solver::ClarabelTangents),
            "active-set" => Ok(Solver::ActiveSet),
            _ => Err(format!("there is no solver called {name:?}")),
        }
    }
}

/// What the solves of a run took.
#[derive(Clone, Copy, Debug, Default)]
pub struct Work {
    /// Solves made only because the one before broke the time ladder.
    pub tangent_solves: usize,
    /// The largest number of tangents one solve needed, and the largest gap left, relative.
    pub tangents_max: usize,
    pub tangent_violation_max: f64,
    /// Solves to the full tolerance.
    pub fine_solves: usize,
    /// Solves the active set method left to Clarabel.
    pub fallbacks: usize,
}

pub struct Optimizer {
    pub problem: Problem,
    solver: Solver,
    tangents: Tangents,
    active: Option<ActiveSet>,
    pub work: Work,
}

impl Optimizer {
    pub fn new(problem: Problem, solver: Solver) -> Optimizer {
        let active = (solver == Solver::ActiveSet).then(|| {
            let (cost, rows) = problem.quadratic();
            ActiveSet::new(cost, rows)
        });
        let tangents = Tangents::new(2, TANGENTS.0, TANGENTS.1);
        Optimizer { problem, solver, tangents, active: active.flatten(), work: Work::default() }
    }

    /// Solve with the rows of the cuts, and a chord if given, to the tolerance `tol` of Clarabel (the active
    /// set method has its own) or, for `None`, the full one. An error only for a row that nothing can change.
    pub fn solve(
        &mut self,
        cuts: &[Row],
        secant: Option<Secant>,
        tol: Option<f64>,
    ) -> Result<Solution, String> {
        let start = Instant::now();
        let mut more =
            cuts.iter().map(|c| self.problem.cut_row(c)).collect::<Result<Vec<_>, _>>()?;
        more.extend(secant.map(|s| self.problem.chord_row(s)));
        let assembled = start.elapsed().as_secs_f64();
        self.work.fine_solves += usize::from(tol.is_none());
        let tol = tol.unwrap_or(TOL);
        let mut out = if self.solver == Solver::ClarabelCone {
            self.problem.clarabel(&more, true, tol)?
        } else {
            self.with_tangents(more, tol)?
        };
        out.seconds[0] += assembled;
        Ok(out)
    }

    fn with_tangents(&mut self, more: Vec<Linear>, tol: f64) -> Result<Solution, String> {
        let [t1, t2] = self.problem.time_columns();
        let count = more.len();
        let mut rows = more;
        rows.extend([(vec![(t1, -1.0)], 0.0), (vec![(t2, -1.0)], 0.0)]);
        rows.extend(self.tangents.rows().map(|[a, b, c]| (vec![(t1, a), (t2, b)], c)));
        let (mut iterations, mut seconds) = (0, [0.0; 2]);
        for added in 0..MAX_TANGENTS {
            let mut out = self.relaxed(&rows, tol)?;
            iterations += out.iterations;
            seconds = [seconds[0] + out.seconds[0], seconds[1] + out.seconds[1]];
            (out.iterations, out.seconds) = (iterations, seconds);
            if out.b.is_none() {
                return Ok(out);
            }
            let gap = self.tangents.gap(out.t1, out.t2);
            // Coarse answers are no closer to each other than their own tolerance.
            if gap <= LADDER.max(10.0 * tol) {
                self.work.tangents_max = self.work.tangents_max.max(added);
                self.work.tangent_violation_max = self.work.tangent_violation_max.max(gap);
                // On the ladder, so that the curve is within its limits at `sqrt(t2)`. What is left out
                // is less than the ladder's own tolerance.
                out.t2 = out.t2.max(out.t1 * out.t1);
                if let Some(b) = &out.b {
                    out.objective = self.problem.objective(b, out.t2);
                }
                return Ok(out);
            }
            self.work.tangent_solves += 1;
            self.tangents.add(self.problem.scaled(out.t1));
            let [a, b, c] = self.tangents.rows().last().expect("one was just added");
            rows.push((vec![(t1, a), (t2, b)], c));
        }
        self.work.fallbacks += 1;
        rows.truncate(count);
        self.problem.clarabel(&rows, true, tol)
    }

    fn relaxed(&mut self, rows: &[Linear], tol: f64) -> Result<Solution, String> {
        if let Some(active) = &mut self.active {
            let start = Instant::now();
            active.set_rows(rows);
            let assembled = start.elapsed().as_secs_f64();
            if let Some(answer) = active.solve() {
                let seconds = [assembled, start.elapsed().as_secs_f64() - assembled];
                let status = "solved".to_string();
                return Ok(self.problem.solution(
                    status,
                    Some(&answer.x),
                    rows,
                    false,
                    answer.iterations,
                    seconds,
                ));
            }
        }
        self.work.fallbacks += usize::from(self.solver == Solver::ActiveSet);
        self.problem.clarabel(rows, false, tol)
    }
}
