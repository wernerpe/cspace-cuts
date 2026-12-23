//! The outer loop: solve, check the candidate, accept it or cut it off.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use super::boundary::Boundary;
use super::curve::{bezier, segments, Row, Spline};
use super::cuts::{certify, reject, rows, Arm, Cut};
use super::optimizer::{Optimizer, Solver, Work, COARSE};
use super::socp::{Limits, Problem, Scale, Secant, Solution};
use crate::certify::{EdgeCheck, Verdict};
use crate::cutbuilder::lifecycle::on_accept;
use crate::cutbuilder::{norm, sub, Handled, REL_TOL};
use crate::oracle::{ConstraintOracle, Witness};

/// A curve with velocities at its ends has them where `t1` is its timestep `sqrt(t2)`: to this, relative.
const LADDER_TOL: f64 = 1e-4;
/// This many solves in a row that neither close the gap between the two nor raise the bound on `t2`
/// end a run.
const LADDER_STALL: usize = 15;
/// How far the seed's ends may be from the given ones: position and velocity, and acceleration times
/// the timestep squared.
const SEED_TOL: f64 = 1e-9;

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

#[derive(Clone, Debug)]
pub struct Options {
    pub velocities: Option<[Vec<f64>; 2]>,
    pub arm: Arm,
    pub max_solves: usize,
    pub trace: bool,
    pub solver: Solver,
    pub coarse: bool,
}

/// One solve and what became of its candidate.
#[derive(Clone, Debug)]
pub struct Step {
    pub solution: Solution,
    /// The rows it was solved with.
    pub rows: Vec<Row>,
    pub secant: Option<Secant>,
    /// Its `t1` was short of `sqrt(t2)`, so the candidate was not looked at.
    pub leomanni: bool,
    /// Solved to the full tolerance.
    pub fine: bool,
    /// The solves it took to hold the time ladder by tangents, beyond the first.
    pub tangents: usize,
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
    /// Solves whose `t1` was short of `sqrt(t2)`, and the largest relative shortfall of any solve.
    pub leomanni_solves: usize,
    pub leomanni_gap_max: f64,
    /// The largest distance of the answer's velocity at an end from the given one, relative to the
    /// latter if that is more than 1.
    pub boundary_velocity_error: f64,
    pub peak_rows: usize,
    pub peak_cuts: usize,
    pub iterations: usize,
    pub work: Work,
    pub queries: Queries,
    pub seconds: Seconds,
    pub trace: Vec<Step>,
}

/// The velocities of a curve at its ends.
fn end_velocities(b: &Spline, h: f64) -> [Vec<f64>; 2] {
    [0, b.len() - 3].map(|j| (0..b[0].len()).map(|l| (b[j + 2][l] - b[j][l]) / (2.0 * h)).collect())
}

/// An error unless the seed has the velocities given and no acceleration at its ends.
fn check_ends(b: &Spline, h: f64, ends: &Boundary) -> Result<(), String> {
    let velocities = end_velocities(b, h);
    for (e, name) in ["start", "goal"].iter().enumerate() {
        let j = [0, b.len() - 3][e];
        for l in 0..ends.dim() {
            let bend = b[j][l] - 2.0 * b[j + 1][l] + b[j + 2][l];
            if (velocities[e][l] - ends.v[e][l]).abs() > SEED_TOL * (1.0 + ends.v[e][l].abs()) {
                return Err(format!("the seed does not have the given velocity at the {name}"));
            }
            if bend.abs() > SEED_TOL {
                return Err(format!("the seed has an acceleration at the {name}"));
            }
        }
    }
    Ok(())
}

/// Solve from a free spline at timestep `h`. It is the first incumbent; every incumbent after it is
/// certified free, so whatever the exit, the answer is.
///
/// A run ends when a solve shortens the duration by less than `REL_TOL`, relative: with an accept
/// (`converged_accept`), or, the candidate not being free, before any cut is made
/// (`converged_lower_bound`: no curve that satisfies the cuts in force does better).
///
/// `velocities` prescribes the curve's velocity at its ends, and no acceleration there; `None` is at
/// rest with the acceleration free. If one is not zero the curve has them only where `t1 = sqrt(t2)`,
/// and the cone gives `t1 <= sqrt(t2)`. While a candidate is short of that it is not looked at: its
/// `t2`, a lower bound, gives a tighter chord that `t1` has to be above. The chord is scaled to pass
/// through the incumbent, which so stays feasible. Such a run ends on the duration as soon as a solve
/// gains too little, before anything else, or when the bound is that close to the incumbent.
///
/// `t2` is a lower bound only up to the weight of the path length in the objective. Where the seed is
/// many times slower than the answer, the chord can cut off curves a few percent shorter.
///
/// With `coarse` a solve is first made to a low tolerance, which is enough to find where a candidate
/// collides. What such an answer cannot decide is decided by solving again to the full tolerance:
/// whether a free candidate is the new incumbent, and whether the run ends.
pub fn solve(
    oracle: &impl ConstraintOracle,
    seed: &Spline,
    h: f64,
    limits: &Limits,
    options: Options,
) -> Result<Run, String> {
    let Options { velocities, arm, max_solves, trace, solver, coarse } = options;
    let begin = Instant::now();
    let count = segments(seed);
    let blocked = certify(oracle, seed).iter().position(|c| c.verdict != Verdict::Free);
    if let Some(k) = blocked {
        return Err(format!("the seed is not certified free on segment {k}"));
    }
    let q = [bezier(seed, 0).remove(0), bezier(seed, count - 1).remove(3)];
    let ends = match velocities {
        None => Boundary::at_rest(&q[0], &q[1], count),
        Some(v) => {
            if count < 4 {
                return Err("prescribed velocities need at least 4 segments".into());
            }
            let fast = |v: &Vec<f64>| v.iter().zip(&limits.v_max).any(|(v, max)| v.abs() > *max);
            if v.iter().any(fast) {
                return Err("a velocity at an end is above v_max".into());
            }
            let ends = Boundary::moving(q, v, count);
            check_ends(seed, h, &ends)?;
            ends
        }
    };
    let moving = ends.moves();
    let scale = Scale::of(seed, h, &ends);
    if scale.path <= 0.0 {
        return Err("the seed does not move".into());
    }
    let mut seconds = Seconds { seed_check: begin.elapsed().as_secs_f64(), ..Default::default() };
    let oracle = &Counted::new(oracle);
    let assemble = Instant::now();
    let mut optimizer = Optimizer::new(Problem::new(ends.clone(), limits, scale)?, solver);
    seconds.socp_assemble = assemble.elapsed().as_secs_f64();

    let mut objective = scale.objective(seed, h * h, &ends);
    let mut cuts: Vec<Cut> = vec![];
    // The incumbent's times, the bound on `t2`, and the solves since it last rose.
    let (mut time, mut low, mut idle) = ([h, h * h], None::<f64>, 0);
    let mut run = Run {
        b: seed.to_vec(),
        h,
        exit: "max_solves",
        solves: 0,
        accepts: vec![],
        j_rise_max: 0.0,
        leomanni_solves: 0,
        leomanni_gap_max: 0.0,
        boundary_velocity_error: 0.0,
        peak_rows: 0,
        peak_cuts: 0,
        iterations: 0,
        work: Work::default(),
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
        let secant = low.map(|low| Secant {
            low,
            high: time[1],
            share: (time[0] / time[1].sqrt()).min(1.0),
        });
        let mut fine = !coarse;
        let (step, mut exit) = loop {
            let before = optimizer.work.tangent_solves;
            let solution = optimizer.solve(&force, secant, (!fine).then_some(COARSE))?;
            run.seconds.socp_assemble += solution.seconds[0];
            run.seconds.clarabel_solve += solution.seconds[1];
            run.iterations += solution.iterations;
            let mut step = Step {
                solution,
                rows: if trace { force.clone() } else { vec![] },
                secant,
                leomanni: false,
                fine,
                tangents: optimizer.work.tangent_solves - before,
                cuts_in_force: cuts.len(),
                checks: vec![],
                accepted: false,
                hits: vec![],
                added: 0,
                dropped: 0,
            };
            let mut exit = None;
            let [t1, t2] = [step.solution.t1, step.solution.t2];
            let h = t1.max(t2.sqrt());
            let (t_inc, t) = (duration(run.h), duration(h));
            let converged = t_inc - t < REL_TOL * t_inc;
            let short = moving && !converged && t1 < t2.sqrt() * (1.0 - LADDER_TOL);
            if !fine && (step.solution.b.is_none() || converged || short) {
                fine = true;
                continue;
            }
            if moving && step.solution.b.is_some() {
                run.leomanni_gap_max = run.leomanni_gap_max.max(1.0 - t1 / t2.sqrt());
                step.leomanni = short;
            }
            if step.solution.b.is_none() {
                exit = Some("solver_failure");
            } else if moving && converged {
                exit = Some("converged_lower_bound");
            } else if step.leomanni {
                run.leomanni_solves += 1;
                let bound = low.unwrap_or(0.0).max(t2).min(time[1]);
                let rose = low.is_none_or(|low| bound > low * (1.0 + 1e-9));
                idle = if rose { 0 } else { idle + 1 };
                low = Some(bound);
                exit = (idle >= LADDER_STALL).then_some("leomanni_stall");
            } else if let Some(cand) = &step.solution.b {
                idle = 0;
                let clock = Instant::now();
                step.checks = certify(oracle, cand);
                run.seconds.certify += clock.elapsed().as_secs_f64();
                step.accepted = step.checks.iter().all(|c| c.verdict == Verdict::Free);
                if step.accepted && !fine {
                    fine = true;
                    continue;
                }
                let clock = Instant::now();
                if step.accepted {
                    let j = step.solution.objective;
                    run.j_rise_max = run.j_rise_max.max((j - objective) / objective);
                    (run.b, run.h, objective, time) = (cand.clone(), h, j, [t1, t2]);
                    run.accepts.push((run.solves, t));
                    step.dropped = on_accept(&mut cuts, |c| c.slack(cand));
                    // Without the dropped cuts `t2` may be smaller than the bound.
                    low = if step.dropped > 0 { None } else { low.map(|low| low.min(t2)) };
                    exit = converged.then_some("converged_accept");
                } else if converged {
                    exit = Some("converged_lower_bound");
                } else {
                    step.hits = reject(oracle, arm, &ends, &run.b, cand, &step.checks, &mut cuts);
                    step.added = cuts.len() - step.cuts_in_force;
                    let stalled = !step.hits.iter().any(|x| x.retracted);
                    if stalled && !fine {
                        // A coarse candidate can break a cut in force, and meet it again.
                        cuts.truncate(step.cuts_in_force);
                        run.seconds.cut_build += clock.elapsed().as_secs_f64();
                        fine = true;
                        continue;
                    }
                    exit = stalled.then_some("stalled");
                }
                run.seconds.cut_build += clock.elapsed().as_secs_f64();
            }
            break (step, exit);
        };
        // The bound can meet a new incumbent. Then the chord would leave next to nothing to solve for.
        let t_inc = duration(run.h);
        if low.is_some_and(|low| t_inc - duration(low.sqrt()) < REL_TOL * t_inc) {
            exit = exit.or(Some("converged_lower_bound"));
        }
        if trace {
            run.trace.push(step);
        }
        if let Some(exit) = exit {
            run.exit = exit;
            break;
        }
    }
    for (v, given) in end_velocities(&run.b, run.h).iter().zip(&ends.v) {
        let error = norm(&sub(v, given)) / norm(given).max(1.0);
        run.boundary_velocity_error = run.boundary_velocity_error.max(error);
    }
    run.work = optimizer.work;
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

    fn options(velocities: Option<[Vec<f64>; 2]>, max_solves: usize, trace: bool) -> Options {
        Options {
            velocities,
            arm: Arm::StallSplit,
            max_solves,
            trace,
            solver: Solver::ClarabelCone,
            coarse: false,
        }
    }
    use crate::cutbuilder::tests::Balls;
    use crate::spline::seed::{build, timestep};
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

    /// With velocities: the answer has them, the ladder is closed at every accept, and candidates short
    /// of that are not looked at.
    #[test]
    fn a_run_with_velocities_keeps_them() {
        let mut rng = Rng::new(33);
        let all = |x: f64| vec![x; 2];
        let limits = Limits { q_min: all(-3.0), q_max: all(3.0), v_max: all(2.0), a_max: all(6.0) };
        let line = [[-1.0, 0.0], [-1.0, 1.2], [1.0, 1.2], [1.0, 0.1]].map(|p| p.to_vec());
        let (mut runs, mut secants, mut resets, mut converged) = (0, 0, 0, 0);
        for trial in 0..120 {
            let balls = (0..3)
                .map(|_| {
                    let c = vec![rng.uniform(-0.6, 0.6), rng.uniform(-0.3, 0.6)];
                    (c, rng.uniform(0.05, 0.3))
                })
                .collect();
            let oracle = Balls { n: 2, dims: 2, balls, gradient: true };
            let mut v = [0, 1].map(|_| vec![rng.uniform(-1.9, 1.9), rng.uniform(-1.9, 1.9)]);
            if trial % 4 == 0 {
                v[trial / 4 % 2] = vec![0.0; 2];
            }
            let Ok(seed) = build(&oracle, &line, &v, &limits, 24) else { continue };
            let r = solve(&oracle, &seed.b, seed.h, &limits, options(Some(v.clone()), 80, true))
                .unwrap();
            runs += 1;
            assert!(r.exit != "solver_failure");
            converged += usize::from(r.exit.starts_with("converged"));
            assert!(r.boundary_velocity_error <= 1.0001e-4, "{}", r.boundary_velocity_error);
            assert!(certify(&oracle, &r.b).iter().all(|c| c.verdict == Verdict::Free));
            assert!(r.j_rise_max <= 1e-6 && r.h <= seed.h * (1.0 + 1e-12), "{}", r.j_rise_max);
            assert_eq!(r.leomanni_solves, r.trace.iter().filter(|s| s.leomanni).count());
            assert!(timestep(&r.b, &limits) <= r.h * (1.0 + 1e-7));
            secants += r.leomanni_solves;
            let mut held = false;
            for s in &r.trace {
                assert_eq!(held, s.secant.is_some());
                let share = s.secant.map_or(1.0, |s| s.share);
                assert!(
                    (1.0 - LADDER_TOL - 1e-12..=1.0).contains(&share),
                    "the incumbent is on it"
                );
                let short = s.solution.t1 < s.solution.t2.sqrt() * (1.0 - LADDER_TOL);
                if s.leomanni {
                    assert!(short && s.checks.is_empty() && !s.accepted);
                    held = true;
                } else if s.accepted {
                    assert!(!short);
                    // The bound falls with the cuts it rests on.
                    resets += usize::from(held && s.dropped > 0);
                    held &= s.dropped == 0;
                }
            }
        }
        assert!(runs > 60 && converged >= runs - 1, "{runs} {converged}");
        assert!(secants > 100 && resets > 5, "{secants} {resets}");
    }

    #[test]
    fn a_seed_with_other_ends_is_refused() {
        let all = |x: f64| vec![x; 2];
        let limits = Limits { q_min: all(-3.0), q_max: all(3.0), v_max: all(2.0), a_max: all(6.0) };
        let oracle = Balls { n: 2, dims: 2, balls: vec![(all(9.0), 0.1)], gradient: true };
        let solve = |v: [f64; 2]| {
            let v = [v.to_vec(), all(0.0)];
            solve(&oracle, &detour(1.2), 0.5, &limits, options(Some(v), 5, false))
        };
        assert!(
            solve([0.0, 0.0]).is_ok() && solve([0.5, 0.0]).is_err() && solve([2.1, 0.0]).is_err()
        );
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
            let run = |trace| solve(&oracle, &seed, h, &limits, options(None, 60, trace)).unwrap();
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
        assert!(solve(&oracle, &detour(1.2), 1.0, &limits, options(None, 5, false)).is_err());
    }
}
