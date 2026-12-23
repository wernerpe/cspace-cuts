//! The Python functions on splines (`docs/snapshot.md`).

use numpy::{IntoPyArray, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::cutbuilder::witness;
use crate::py::{hit_dict, ints, kind, matrix, value_error, Array, PyScene};
use crate::spline::boundary::Boundary;
use crate::spline::curve::{bezier, Row};
use crate::spline::cuts::{certify, reject, rows, Arm, Cut};
use crate::spline::optimizer::{Optimizer, Solver};
use crate::spline::seed::{build, SeedError};
use crate::spline::socp::{Limits, Problem, Scale, Secant};
use crate::spline::solve::{solve, Options};

pyo3::create_exception!(
    cspace_cuts,
    SeedStubCollision,
    PyValueError,
    "No seed: the straight way out of the start or into the goal at the given velocity is blocked."
);

pub fn add_to(m: &Bound<PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(certify_c2_bspline, m)?)?;
    m.add_function(wrap_pyfunction!(build_c2_cuts, m)?)?;
    m.add_class::<C2Optimizer>()?;
    m.add_function(wrap_pyfunction!(solve_c2_socp, m)?)?;
    m.add_function(wrap_pyfunction!(build_c2_velocity_seed, m)?)?;
    m.add("SeedStubCollision", m.py().get_type::<SeedStubCollision>())?;
    m.add_function(wrap_pyfunction!(solve_c2_bspline, m)?)
}

/// The control points `[N + 3, n]` of at least 3 segments.
fn spline(scene: &PyScene, b: &Array) -> PyResult<Vec<Vec<f64>>> {
    let b = scene.batch(b)?;
    if b.len() < 6 {
        return Err(value_error(format!(
            "a spline of N >= 3 segments has N + 3 control points, got {}",
            b.len()
        )));
    }
    Ok(b)
}

fn positive(name: &str, x: f64) -> PyResult<f64> {
    if x.is_finite() && x > 0.0 {
        Ok(x)
    } else {
        Err(value_error(format!("{name} must be finite and positive, got {x}")))
    }
}

/// A finite vector of `n` entries (any length for `None`).
fn vector(name: &str, x: &Array, n: Option<usize>) -> PyResult<Vec<f64>> {
    let x = x.as_array();
    if x.ndim() != 1 || n.is_some_and(|n| x.len() != n) || !x.iter().all(|x| x.is_finite()) {
        let n = n.map_or("some".into(), |n| n.to_string());
        return Err(value_error(format!("{name} must be a vector of {n} finite entries")));
    }
    Ok(x.iter().copied().collect())
}

/// The velocities at the two ends; `None` if neither is given, one that is not is zero.
fn velocities(
    start: Option<Array>,
    goal: Option<Array>,
    n: usize,
) -> PyResult<Option<[Vec<f64>; 2]>> {
    if start.is_none() && goal.is_none() {
        return Ok(None);
    }
    let read = |name, v: Option<Array>| v.map_or(Ok(vec![0.0; n]), |v| vector(name, &v, Some(n)));
    Ok(Some([read("v_start", start)?, read("v_goal", goal)?]))
}

fn boundary(q: [Vec<f64>; 2], v: Option<[Vec<f64>; 2]>, segments: usize) -> Boundary {
    match v {
        None => Boundary::at_rest(&q[0], &q[1], segments),
        Some(v) => Boundary::moving(q, v, segments),
    }
}

/// `{q_min, q_max, v_max, a_max}`.
fn limits(given: &Bound<PyDict>, n: usize) -> PyResult<Limits> {
    let read = |name: &str| -> PyResult<Vec<f64>> {
        let value = given.get_item(name)?;
        let value = value.ok_or_else(|| value_error(format!("limits has no {name:?}")))?;
        vector(name, &value.extract()?, Some(n))
    };
    let (q_min, q_max) = (read("q_min")?, read("q_max")?);
    if q_min.iter().zip(&q_max).any(|(a, b)| a >= b) {
        return Err(value_error("q_min must be below q_max"));
    }
    let (v_max, a_max) = (read("v_max")?, read("a_max")?);
    v_max.iter().try_for_each(|&v| positive("v_max", v).map(drop))?;
    a_max.iter().try_for_each(|&a| positive("a_max", a).map(drop))?;
    Ok(Limits { q_min, q_max, v_max, a_max })
}

/// `(k[m], C[m, 4, n], d[m], eps[m])`.
fn rows_tuple<'py>(py: Python<'py>, rows: &[Row], n: usize) -> PyResult<Bound<'py, PyTuple>> {
    let k: Vec<usize> = rows.iter().map(|r| r.k).collect();
    let c: Vec<f64> = rows.iter().flat_map(|r| r.c.iter().copied()).collect();
    let c = c.into_pyarray(py).reshape([rows.len(), 4, n])?;
    let of = |f: fn(&Row) -> f64| rows.iter().map(f).collect::<Vec<_>>().into_pyarray(py);
    (ints(py, &k), c, of(|r| r.d), of(|r| r.eps)).into_pyobject(py)
}

fn read_rows(rows: &Bound<PyAny>, segments: usize, n: usize) -> PyResult<Vec<Row>> {
    let (k, c, d, eps): (Vec<usize>, Array, Array, Array) = rows.extract()?;
    let c = c.as_array();
    if c.shape() != [k.len(), 4, n] {
        return Err(value_error(format!(
            "the rows' C must have shape ({}, 4, {n}), got {:?}",
            k.len(),
            c.shape()
        )));
    }
    if !c.iter().all(|x| x.is_finite()) {
        return Err(value_error("a row has an entry that is not finite"));
    }
    let c: Vec<f64> = c.iter().copied().collect();
    let (d, eps) = (vector("d", &d, Some(k.len()))?, vector("eps", &eps, Some(k.len()))?);
    let read = |i: usize| {
        let c = c[4 * n * i..4 * n * (i + 1)].to_vec();
        let used = c.iter().rposition(|x| *x != 0.0).map_or(0, |last| last / n);
        if k[i].saturating_add(used) > segments + 2 {
            return Err(value_error("a row weighs a control point beyond the last"));
        }
        Ok(Row::new(k[i], c, d[i], eps[i]))
    };
    (0..k.len()).map(read).collect()
}

fn cut_dict<'py>(py: Python<'py>, c: &Cut) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("edge", c.segment)?;
    out.set_item("w", c.w.clone().into_pyarray(py))?;
    out.set_item("a", c.a.clone().into_pyarray(py))?;
    out.set_item("eps", c.eps)?;
    out.set_item("normal", kind(c.normal))?;
    let [u0, u1] = c.part;
    let points: Vec<_> = c.points.iter().map(|&i| (c.segment, u0, u1, i)).collect();
    out.set_item("points", points)?;
    out.set_item("wings", rows_tuple(py, &c.wings, c.w.len())?)?;
    Ok(out)
}

/// Check every segment of a spline, and pick one hit per run of segments that are not free.
#[pyfunction]
#[pyo3(signature = (scene, B, threads = 0))]
#[allow(non_snake_case)]
fn certify_c2_bspline<'py>(
    py: Python<'py>,
    scene: PyRef<'py, PyScene>,
    B: Array<'py>,
    threads: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let (b, n) = (spline(&scene, &B)?, scene.scene.robot.n);
    let shared: &PyScene = &scene;
    let (checks, hits) = py.detach(|| {
        shared.on_threads(threads, || {
            let checks = certify(&shared.scene, &b);
            let runs = witness::runs(&checks);
            let hits: Vec<_> =
                runs.iter().map(|&r| (r, witness::deepest(&shared.scene, r, &checks))).collect();
            (checks, hits)
        })
    })?;
    let out = PyDict::new(py);
    let codes: Vec<u8> = checks.iter().map(|c| c.verdict as u8).collect();
    out.set_item("verdict", codes.into_pyarray(py))?;
    let nodes: Vec<usize> = checks.iter().map(|c| c.nodes).collect();
    out.set_item("nodes", ints(py, &nodes))?;
    let (u, q): (Vec<f64>, Vec<Vec<f64>>) =
        checks.into_iter().map(|c| c.witness.unwrap_or((f64::NAN, vec![f64::NAN; n]))).unzip();
    out.set_item("u", u.into_pyarray(py))?;
    out.set_item("q", matrix(py, &q, n)?)?;
    let hit = |(run, (segment, u, q)): ([usize; 2], (usize, f64, Vec<f64>))| {
        let out = PyDict::new(py);
        out.set_item("run", run)?;
        out.set_item("segment", segment)?;
        out.set_item("u", u)?;
        out.set_item("q", q.into_pyarray(py))?;
        Ok(out)
    };
    out.set_item("hits", hits.into_iter().map(hit).collect::<PyResult<Vec<_>>>()?)?;
    Ok(out)
}

/// The cuts of a candidate against a free incumbent, none being in force.
#[pyfunction]
#[pyo3(signature = (scene, B_inc, B_cand, arm = "C2-TV_lerp-h3-stallsplit", threads = 0,
                    v_start = None, v_goal = None))]
#[allow(non_snake_case, clippy::too_many_arguments)]
fn build_c2_cuts<'py>(
    py: Python<'py>,
    scene: PyRef<'py, PyScene>,
    B_inc: Array<'py>,
    B_cand: Array<'py>,
    arm: &str,
    threads: usize,
    v_start: Option<Array<'py>>,
    v_goal: Option<Array<'py>>,
) -> PyResult<Bound<'py, PyDict>> {
    let (inc, cand) = (spline(&scene, &B_inc)?, spline(&scene, &B_cand)?);
    if inc.len() != cand.len() {
        return Err(value_error("B_inc and B_cand need the same number of control points"));
    }
    let (arm, n) = (Arm::parse(arm).map_err(value_error)?, scene.scene.robot.n);
    let count = inc.len() - 3;
    let ends = boundary(
        [bezier(&inc, 0).remove(0), bezier(&inc, count - 1).remove(3)],
        velocities(v_start, v_goal, n)?,
        count,
    );
    let shared: &PyScene = &scene;
    let (hits, cuts) = py.detach(|| {
        shared.on_threads(threads, || {
            let checks = certify(&shared.scene, &cand);
            let mut cuts = vec![];
            (reject(&shared.scene, arm, &ends, &inc, &cand, &checks, &mut cuts), cuts)
        })
    })?;
    let out = PyDict::new(py);
    let hits: PyResult<Vec<_>> = hits.into_iter().map(|h| hit_dict(py, h)).collect();
    out.set_item("hits", hits?)?;
    out.set_item("rows", rows_tuple(py, &rows(&cuts), n)?)?;
    let cuts: PyResult<Vec<_>> = cuts.iter().map(|c| cut_dict(py, c)).collect();
    out.set_item("cuts", cuts?)?;
    Ok(out)
}

/// The optimizer alone, kept from one solve to the next as in a run: its tangents and, for
/// `active-set`, its working set.
#[pyclass(module = "cspace_cuts")]
struct C2Optimizer {
    optimizer: Optimizer,
    segments: usize,
    n: usize,
}

#[pymethods]
impl C2Optimizer {
    #[new]
    #[pyo3(signature = (start, goal, N, limits, h_ref, path_ref, v_start = None, v_goal = None,
                        solver = "clarabel-socp"))]
    #[allow(non_snake_case, clippy::too_many_arguments)]
    fn new(
        start: Array,
        goal: Array,
        N: usize,
        limits: &Bound<PyDict>,
        h_ref: f64,
        path_ref: f64,
        v_start: Option<Array>,
        v_goal: Option<Array>,
        solver: &str,
    ) -> PyResult<C2Optimizer> {
        let start = vector("start", &start, None)?;
        let n = start.len();
        let goal = vector("goal", &goal, Some(n))?;
        if N < 3 || n == 0 {
            return Err(value_error("a spline needs N >= 3 segments and a coordinate"));
        }
        let (limits, v) = (self::limits(limits, n)?, velocities(v_start, v_goal, n)?);
        if v.is_some() && N < 4 {
            return Err(value_error("prescribed velocities need N >= 4 segments"));
        }
        let ends = boundary([start, goal], v, N);
        let scale = Scale { h: positive("h_ref", h_ref)?, path: positive("path_ref", path_ref)? };
        let problem = Problem::new(ends, &limits, scale).map_err(value_error)?;
        let optimizer = Optimizer::new(problem, Solver::parse(solver).map_err(value_error)?);
        Ok(C2Optimizer { optimizer, segments: N, n })
    }

    #[pyo3(signature = (rows, secant = None, tol = None))]
    fn solve<'py>(
        &mut self,
        py: Python<'py>,
        rows: &Bound<'py, PyAny>,
        secant: Option<(f64, f64, f64)>,
        tol: Option<f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let secant = secant.map(|(low, high, share)| Secant { low, high, share });
        if secant
            .is_some_and(|s| !(s.low >= 0.0 && s.high >= s.low && s.high > 0.0 && s.share > 0.0))
        {
            return Err(value_error(
                "secant is (t2_lb, t2_inc, rho) with 0 <= t2_lb <= t2_inc, rho > 0",
            ));
        }
        let rows = read_rows(rows, self.segments, self.n)?;
        let tol = tol.map(|t| positive("tol", t)).transpose()?;
        let before = self.optimizer.work;
        let optimizer = &mut self.optimizer;
        let answer = py.detach(|| optimizer.solve(&rows, secant, tol)).map_err(value_error)?;
        let work = self.optimizer.work;
        let out = PyDict::new(py);
        out.set_item("status", answer.status)?;
        out.set_item("B", answer.b.map(|b| matrix(py, &b, self.n)).transpose()?)?;
        out.set_item("t1", answer.t1)?;
        out.set_item("t2", answer.t2)?;
        out.set_item("J", answer.objective)?;
        out.set_item("violation", answer.violation)?;
        out.set_item("iterations", answer.iterations)?;
        out.set_item("seconds", answer.seconds)?;
        out.set_item("tangents_added", work.tangent_solves - before.tangent_solves)?;
        out.set_item("fallbacks", work.fallbacks - before.fallbacks)?;
        Ok(out)
    }
}

/// One solve of the optimizer.
#[pyfunction]
#[pyo3(signature = (start, goal, N, limits, h_ref, path_ref, rows, v_start = None, v_goal = None,
                    secant = None, solver = "clarabel-socp", tol = None))]
#[allow(non_snake_case, clippy::too_many_arguments)]
fn solve_c2_socp<'py>(
    py: Python<'py>,
    start: Array<'py>,
    goal: Array<'py>,
    N: usize,
    limits: &Bound<'py, PyDict>,
    h_ref: f64,
    path_ref: f64,
    rows: &Bound<'py, PyAny>,
    v_start: Option<Array<'py>>,
    v_goal: Option<Array<'py>>,
    secant: Option<(f64, f64, f64)>,
    solver: &str,
    tol: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let mut optimizer =
        C2Optimizer::new(start, goal, N, limits, h_ref, path_ref, v_start, v_goal, solver)?;
    optimizer.solve(py, rows, secant, tol)
}

/// The whole outer loop from a free seed at timestep `h_seed`.
#[pyfunction]
#[pyo3(signature = (scene, B_seed, h_seed, limits, arm = "C2-TV_lerp-h3-stallsplit",
                    max_solves = 200, threads = 0, trace = false, v_start = None, v_goal = None,
                    solver = "clarabel-socp", coarse = false))]
#[allow(non_snake_case, clippy::too_many_arguments)]
fn solve_c2_bspline<'py>(
    py: Python<'py>,
    scene: PyRef<'py, PyScene>,
    B_seed: Array<'py>,
    h_seed: f64,
    limits: &Bound<'py, PyDict>,
    arm: &str,
    max_solves: usize,
    threads: usize,
    trace: bool,
    v_start: Option<Array<'py>>,
    v_goal: Option<Array<'py>>,
    solver: &str,
    coarse: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let (seed, n) = (spline(&scene, &B_seed)?, scene.scene.robot.n);
    let (h, limits) = (positive("h_seed", h_seed)?, self::limits(limits, n)?);
    let arm = Arm::parse(arm).map_err(value_error)?;
    let v = velocities(v_start, v_goal, n)?;
    let mode = if v.is_none() { "free" } else { "prescribed" };
    let solver = Solver::parse(solver).map_err(value_error)?;
    if coarse && solver == Solver::ActiveSet {
        return Err(value_error("coarse solves are for Clarabel; the active set method has none"));
    }
    let options = Options { velocities: v, arm, max_solves, trace, solver, coarse };
    let shared: &PyScene = &scene;
    let run = py.detach(|| {
        shared.on_threads(threads, || solve(&shared.scene, &seed, h, &limits, options))
    })?;
    let run = run.map_err(value_error)?;
    let duration = (seed.len() - 3) as f64;
    let out = PyDict::new(py);
    out.set_item("B_final", matrix(py, &run.b, n)?)?;
    out.set_item("T_final", duration * run.h)?;
    out.set_item("h", run.h)?;
    out.set_item("exit_reason", run.exit)?;
    out.set_item("solves", run.solves)?;
    out.set_item("accepts", run.accepts)?;
    out.set_item("J_rise_max", run.j_rise_max)?;
    out.set_item("boundary", mode)?;
    out.set_item("leomanni_solves", run.leomanni_solves)?;
    out.set_item("leomanni_gap_max", run.leomanni_gap_max)?;
    out.set_item("boundary_velocity_error", run.boundary_velocity_error)?;
    out.set_item("peak_rows", run.peak_rows)?;
    out.set_item("peak_cuts", run.peak_cuts)?;
    out.set_item("iterations", run.iterations)?;
    out.set_item("solver_iterations", run.iterations)?;
    out.set_item("tangent_solves", run.work.tangent_solves)?;
    out.set_item("tangents_added", run.work.tangent_solves)?;
    out.set_item("tangents_max", run.work.tangents_max)?;
    out.set_item("tangent_violation_max", run.work.tangent_violation_max)?;
    out.set_item("fine_solves", run.work.fine_solves)?;
    out.set_item("fallbacks", run.work.fallbacks)?;
    let q = run.queries;
    let counts =
        [("free", q.free), ("value", q.value), ("gradient", q.gradient), ("nodes", q.nodes)];
    out.set_item("queries", PyDict::from_sequence(&counts.into_pyobject(py)?)?)?;
    let s = run.seconds;
    let phases = [
        ("seed_check", s.seed_check),
        ("certify", s.certify),
        ("cut_build", s.cut_build),
        ("socp_assemble", s.socp_assemble),
        ("clarabel_solve", s.clarabel_solve),
        ("total", s.total),
    ];
    out.set_item("seconds", PyDict::from_sequence(&phases.into_pyobject(py)?)?)?;
    let mut steps = vec![];
    for step in run.trace {
        let line = PyDict::new(py);
        let answer = step.solution;
        line.set_item("status", answer.status)?;
        line.set_item("candidate", answer.b.map(|b| matrix(py, &b, n)).transpose()?)?;
        line.set_item("t1", answer.t1)?;
        line.set_item("t2", answer.t2)?;
        line.set_item("T", duration * answer.t1.max(answer.t2.sqrt()))?;
        line.set_item("J", answer.objective)?;
        line.set_item("iterations", answer.iterations)?;
        line.set_item("rows", rows_tuple(py, &step.rows, n)?)?;
        line.set_item("secant", step.secant.map(|s| (s.low, s.high, s.share)))?;
        line.set_item("leomanni", step.leomanni)?;
        line.set_item("tangent", step.tangents > 0)?;
        line.set_item("tangents", step.tangents)?;
        line.set_item("fine", step.fine)?;
        line.set_item("cuts_in_force", step.cuts_in_force)?;
        let codes: Vec<u8> = step.checks.iter().map(|c| c.verdict as u8).collect();
        line.set_item("verdict", codes.into_pyarray(py))?;
        line.set_item("accepted", step.accepted)?;
        let hits: PyResult<Vec<_>> = step.hits.into_iter().map(|h| hit_dict(py, h)).collect();
        line.set_item("hits", hits?)?;
        line.set_item("added", step.added)?;
        line.set_item("dropped", step.dropped)?;
        steps.push(line);
    }
    out.set_item("trace", steps)?;
    Ok(out)
}

/// A free spline along the waypoints, stopping at each, with the given velocities at its ends.
#[pyfunction]
#[pyo3(signature = (scene, waypoints, v_start, v_goal, limits, N = 32))]
#[allow(non_snake_case)]
fn build_c2_velocity_seed<'py>(
    py: Python<'py>,
    scene: PyRef<'py, PyScene>,
    waypoints: Array<'py>,
    v_start: Option<Array<'py>>,
    v_goal: Option<Array<'py>>,
    limits: &Bound<'py, PyDict>,
    N: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let (waypoints, n) = (scene.batch(&waypoints)?, scene.scene.robot.n);
    let limits = self::limits(limits, n)?;
    let v = velocities(v_start, v_goal, n)?.unwrap_or_else(|| [vec![0.0; n], vec![0.0; n]]);
    let shared: &PyScene = &scene;
    let seed =
        py.detach(|| shared.on_threads(1, || build(&shared.scene, &waypoints, &v, &limits, N)))?;
    let seed = seed.map_err(|e| match e {
        SeedError::Stub(text) => SeedStubCollision::new_err(text),
        SeedError::Other(text) => value_error(text),
    })?;
    let out = PyDict::new(py);
    out.set_item("N", seed.b.len() - 3)?;
    out.set_item("B", matrix(py, &seed.b, n)?)?;
    out.set_item("h", seed.h)?;
    let [start, goal] = seed.stubs.map(|s| s.map(|s| s.into_pyarray(py)));
    out.set_item("stubs", (start, goal))?;
    out.set_item("shortcuts", (seed.shortcuts[0], seed.shortcuts[1]))?;
    out.set_item("vertices", matrix(py, &seed.vertices, n)?)?;
    out.set_item("segments", seed.segments)?;
    Ok(out)
}
