//! The outer loop: solve, check the candidate, accept it or cut it off.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use super::curve::{bezier, segments, Row, Spline};
use super::cuts::{certify, reject, rows, Arm, Cut};
use super::socp::{Limits, Problem, Scale, Solution};
use crate::certify::{EdgeCheck, Verdict};
use crate::cutbuilder::lifecycle::on_accept;
use crate::cutbuilder::{Handled, REL_TOL};
use crate::oracle::{ConstraintOracle, Witness};

/// Queries of the constraint in the loop: is it free, its value, its gradient; and the nodes of the
/// checks. The check of the seed is not counted.
#[derive(Clone, Copy, Debug, Default)]
pub struct Queries {
    pub free: usize,
    pub value: usize,
    pub gradient: usize,
    pub nodes: usize,
}

/// Wall time by phase (s).
#[derive(Clone, Copy, Debug, Default)]
pub struct Seconds {
    /// The check of the seed, before the loop; the other checks are in `certify`.
    pub seed_check: f64,
    pub certify: f64,
    pub cut_build: f64,
    pub socp_assemble: f64,
    pub clarabel_solve: f64,
    pub total: f64,
}

/// One solve and what became of its candidate.
#[derive(Clone, Debug)]
pub struct Step {
    pub solution: Solution,
    /// The rows it was solved with.
    pub rows: Vec<Row>,
    pub cuts_in_force: usize,
    /// Empty if there is no candidate.
    pub checks: Vec<EdgeCheck>,
    pub accepted: bool,
    pub hits: Vec<Handled>,
    pub added: usize,
    pub dropped: usize,
}

#[derive(Clone, Debug)]
pub struct Run {
    pub b: Vec<Vec<f64>>,
    pub h: f64,
    pub exit: &'static str,
    pub solves: usize,
    /// The solve and the duration of every accept.
    pub accepts: Vec<(usize, f64)>,
    /// The largest relative rise of the objective at an accept; 0 when it never rose.
    pub j_rise_max: f64,
    pub peak_rows: usize,
    pub peak_cuts: usize,
    pub iterations: usize,
    pub queries: Queries,
    pub seconds: Seconds,
    pub trace: Vec<Step>,
}

/// Solve from a free spline at timestep `h`. It is the first incumbent; every incumbent after it is
/// certified free, so whatever the exit, the answer is.
///
/// A run ends when a solve shortens the duration by less than `REL_TOL`, relative: with an accept
/// (`converged_accept`), or, the candidate not being free, before any cut is made
/// (`converged_lower_bound`: no curve that satisfies the cuts in force does better).
pub fn solve(
    oracle: &impl ConstraintOracle,
    seed: &Spline,
    h: f64,
    limits: &Limits,
    arm: Arm,
    max_solves: usize,
    trace: bool,
) -> Result<Run, String> {
    let begin = Instant::now();
    let count = segments(seed);
    let blocked = certify(oracle, seed).iter().position(|c| c.verdict != Verdict::Free);
    if let Some(k) = blocked {
        return Err(format!("the seed is not certified free on segment {k}"));
    }
    let scale = Scale::of(seed, h);
    if scale.path <= 0.0 {
        return Err("the seed does not move".into());
    }
    let ends = [bezier(seed, 0).remove(0), bezier(seed, count - 1).remove(3)];
    let mut seconds = Seconds { seed_check: begin.elapsed().as_secs_f64(), ..Default::default() };
    let oracle = &Counted::new(oracle);
    let assemble = Instant::now();
    let problem = Problem::new(&ends[0], &ends[1], count, limits, scale);
    seconds.socp_assemble = assemble.elapsed().as_secs_f64();

    let mut objective = scale.objective(seed, h * h);
    let mut cuts: Vec<Cut> = vec![];
    let mut run = Run {
        b: seed.to_vec(),
        h,
        exit: "max_solves",
        solves: 0,
        accepts: vec![],
        j_rise_max: 0.0,
        peak_rows: 0,
        peak_cuts: 0,
        iterations: 0,
        queries: Queries::default(),
        seconds,
        trace: vec![],
    };
    let duration = |h: f64| count as f64 * h;
    while run.solves < max_solves {
        run.solves += 1;
        let clock = Instant::now();
        let force = rows(&cuts);
        run.seconds.cut_build += clock.elapsed().as_secs_f64();
        run.peak_rows = run.peak_rows.max(force.len());
        run.peak_cuts = run.peak_cuts.max(cuts.len());
        let solution = problem.solve(&force)?;
        run.seconds.socp_assemble += solution.seconds[0];
        run.seconds.clarabel_solve += solution.seconds[1];
        run.iterations += solution.iterations as usize;
        let mut step = Step {
            solution,
            rows: if trace { force } else { vec![] },
            cuts_in_force: cuts.len(),
            checks: vec![],
            accepted: false,
            hits: vec![],
            added: 0,
            dropped: 0,
        };
        let mut exit = None;
        if let Some(cand) = &step.solution.b {
            let clock = Instant::now();
            step.checks = certify(oracle, cand);
            run.seconds.certify += clock.elapsed().as_secs_f64();
            let h = step.solution.t1.max(step.solution.t2.sqrt());
            let (t_inc, t) = (duration(run.h), duration(h));
            let converged = t_inc - t < REL_TOL * t_inc;
            step.accepted = step.checks.iter().all(|c| c.verdict == Verdict::Free);
            let clock = Instant::now();
            if step.accepted {
                let j = step.solution.objective;
                run.j_rise_max = run.j_rise_max.max((j - objective) / objective);
                (run.b, run.h, objective) = (cand.clone(), h, j);
                run.accepts.push((run.solves, t));
                step.dropped = on_accept(&mut cuts, |c| c.slack(cand));
                exit = converged.then_some("converged_accept");
            } else if converged {
                exit = Some("converged_lower_bound");
            } else {
                step.hits = reject(oracle, arm, &run.b, cand, &step.checks, &mut cuts);
                step.added = cuts.len() - step.cuts_in_force;
                exit = (!step.hits.iter().any(|x| x.retracted)).then_some("stalled");
            }
            run.seconds.cut_build += clock.elapsed().as_secs_f64();
        } else {
            exit = exit.or(Some("solver_failure"));
        }
        if trace {
            run.trace.push(step);
        }
        if let Some(exit) = exit {
            run.exit = exit;
            break;
        }
    }
    run.queries = oracle.queries();
    run.seconds.total = begin.elapsed().as_secs_f64();
    Ok(run)
}

/// An oracle that counts what it is asked.
struct Counted<'a, O> {
    oracle: &'a O,
    counts: [AtomicUsize; 4],
}

impl<'a, O: ConstraintOracle> Counted<'a, O> {
    fn new(oracle: &'a O) -> Self {
        Counted { oracle, counts: Default::default() }
    }

    fn count(&self, kind: usize, by: usize) {
        self.counts[kind].fetch_add(by, Ordering::Relaxed);
    }

    fn queries(&self) -> Queries {
        let [free, value, gradient, nodes] =
            std::array::from_fn(|i| self.counts[i].load(Ordering::Relaxed));
        Queries { free, value, gradient, nodes }
    }
}

impl<O: ConstraintOracle> ConstraintOracle for Counted<'_, O> {
    fn dim(&self) -> usize {
        self.oracle.dim()
    }

    fn value(&self, q: &[f64]) -> f64 {
        self.count(1, 1);
        self.oracle.value(q)
    }

    fn is_free(&self, q: &[f64]) -> bool {
        self.count(0, 1);
        self.oracle.is_free(q)
    }

    fn eval_witness(&self, q: &[f64]) -> Witness {
        self.count(2, 1);
        self.oracle.eval_witness(q)
    }

    fn certify_curve(&self, points: &[Vec<f64>]) -> EdgeCheck {
        let check = self.oracle.certify_curve(points);
        self.count(3, check.nodes);
        check
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cutbuilder::tests::Balls;
    use crate::testing::Rng;

    /// Along a detour that stops at its corners, from one side of the balls to the other.
    fn detour(up: f64) -> Vec<Vec<f64>> {
        let corners = [[-1.0, 0.0], [-1.0, up], [1.0, up], [1.0, 0.1]];
        let mut b = vec![corners[0].to_vec(); 3];
        for w in corners.windows(2) {
            for i in 1..=5 {
                let s = f64::from(i.min(4)) / 4.0;
                b.push((0..2).map(|l| w[0][l] + s * (w[1][l] - w[0][l])).collect());
            }
            b.push(w[1].to_vec());
        }
        b
    }

    #[test]
    fn a_run_only_improves_and_stays_free() {
        let mut rng = Rng::new(26);
        let all = |x: f64| vec![x; 2];
        let limits = Limits { q_min: all(-2.0), q_max: all(2.0), v_max: all(2.0), a_max: all(6.0) };
        let (mut exits, mut accepts) = (vec![], 0);
        for _ in 0..40 {
            let balls = (0..3)
                .map(|_| {
                    let c = vec![rng.uniform(-0.6, 0.6), rng.uniform(-0.3, 0.6)];
                    (c, rng.uniform(0.05, 0.3))
                })
                .collect();
            let oracle = Balls { n: 2, dims: 2, balls, gradient: true };
            let seed = detour(1.2);
            let bounds = [1, 2].map(|order| {
                let steps = seed[2 - order..seed.len() + order - 2].windows(order + 1);
                let size = |w: &[Vec<f64>]| {
                    let d = |l: usize| match order {
                        1 => w[1][l] - w[0][l],
                        _ => w[2][l] - 2.0 * w[1][l] + w[0][l],
                    };
                    d(0).abs().max(d(1).abs())
                };
                steps.map(size).fold(0.0, f64::max)
            });
            let h = (bounds[0] / 2.0).max((bounds[1] / 6.0f64).sqrt());
            let run =
                |trace| solve(&oracle, &seed, h, &limits, Arm::StallSplit, 60, trace).unwrap();
            let r = run(true);
            assert!(certify(&oracle, &r.b).iter().all(|c| c.verdict == Verdict::Free));
            assert!(r.j_rise_max <= 1e-6 && r.h <= h * (1.0 + 1e-9), "{} {h}", r.h);
            assert!(r.accepts.windows(2).all(|w| w[1].1 <= w[0].1 * (1.0 + 1e-9)));
            assert_eq!(
                (r.trace.len(), r.accepts.len()),
                (r.solves, { r.trace.iter().filter(|s| s.accepted).count() })
            );
            let start = &bezier(&r.b, 0)[0];
            assert!(start.iter().zip(&seed[0]).all(|(a, b)| (a - b).abs() < 1e-14));
            let again = run(false);
            assert!(again.b == r.b && again.exit == r.exit && again.trace.is_empty());
            exits.push(r.exit);
            accepts += r.accepts.len();
        }
        let converged = exits.iter().filter(|e| e.starts_with("converged")).count();
        assert!(converged >= 35 && accepts > 40, "{exits:?}");
        let oracle = Balls { n: 2, dims: 2, balls: vec![(vec![0.0, 1.2], 0.1)], gradient: true };
        assert!(solve(&oracle, &detour(1.2), 1.0, &limits, Arm::Plain, 5, false).is_err());
    }
}
