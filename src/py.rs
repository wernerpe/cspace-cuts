//! The Python module (`docs/snapshot.md`).

use std::collections::HashMap;
use std::sync::Mutex;

use numpy::{AllowTypeChange, IntoPyArray, PyArrayLike2, PyArrayLikeDyn, PyArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::certify::{EdgeCheck, Verdict};
use crate::cutbuilder::{Arm, Cut, Cutter, Handled, Kind, NoCut, Pairs, Rows};
use crate::geometry::Transform;
use crate::model::{Placed, ShapeSpec, Snapshot};
use crate::oracle::ConstraintOracle;
use crate::scene::{Handle, Posed, Scene};

pub(crate) fn value_error(e: impl ToString) -> PyErr {
    PyValueError::new_err(e.to_string())
}

type Matrix<'py> = PyArrayLike2<'py, f64, AllowTypeChange>;
pub(crate) type Array<'py> = PyArrayLikeDyn<'py, f64, AllowTypeChange>;

fn pose(x: &Matrix) -> PyResult<Transform> {
    let x = x.as_array();
    if x.dim() != (4, 4) {
        return Err(value_error(format!("a pose is a 4x4 matrix, got shape {:?}", x.dim())));
    }
    if (0..4).any(|j| x[[3, j]] != if j == 3 { 1.0 } else { 0.0 }) {
        return Err(value_error("the last row of a pose must be 0 0 0 1"));
    }
    Ok(Transform {
        r: std::array::from_fn(|i| std::array::from_fn(|j| x[[i, j]])),
        p: std::array::from_fn(|i| x[[i, 3]]),
    })
}

/// Shapes given as dicts, in the snapshot's form.
fn shapes(py: Python, list: &Bound<PyAny>, owner: &str) -> PyResult<Vec<Placed>> {
    // Through JSON, so that there is one reader; numpy arrays go through `tolist`.
    let kwargs = PyDict::new(py);
    kwargs.set_item("default", py.eval(c"lambda x: x.tolist()", None, None)?)?;
    let text = py.import("json")?.call_method("dumps", (list,), Some(&kwargs))?;
    let specs: Vec<ShapeSpec> =
        serde_json::from_str(&text.extract::<String>()?).map_err(value_error)?;
    Placed::read_all(&specs, owner).map_err(value_error)
}

/// Collision queries over a robot and the objects around it.
#[pyclass(name = "Scene", module = "cspace_cuts")]
pub(crate) struct PyScene {
    pub(crate) scene: Scene,
    /// The pool of the last `threads` asked for.
    pool: Mutex<Option<(usize, std::sync::Arc<rayon::ThreadPool>)>>,
}

impl PyScene {
    /// Configurations of shape `(B, n)`, or one of shape `(n,)`.
    pub(crate) fn batch(&self, q: &Array) -> PyResult<Vec<Vec<f64>>> {
        let (q, n) = (q.as_array(), self.scene.robot.n);
        if q.ndim() == 0 || q.ndim() > 2 || q.shape()[q.ndim() - 1] != n {
            return Err(value_error(format!(
                "expected configurations of shape (B, {n}), got {:?}",
                q.shape()
            )));
        }
        if !q.iter().all(|x| x.is_finite()) {
            return Err(value_error("a configuration has an entry that is not finite"));
        }
        let flat: Vec<f64> = q.iter().copied().collect();
        Ok(flat.chunks_exact(n).map(<[f64]>::to_vec).collect())
    }

    pub(crate) fn on_threads<T: Send>(
        &self,
        threads: usize,
        work: impl FnOnce() -> T + Send,
    ) -> PyResult<T> {
        if threads == 0 {
            return Ok(work());
        }
        let pool = {
            let mut held = self.pool.lock().map_err(value_error)?;
            match &*held {
                Some((k, pool)) if *k == threads => pool.clone(),
                _ => {
                    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build();
                    let pool = std::sync::Arc::new(pool.map_err(value_error)?);
                    *held = Some((threads, pool.clone()));
                    pool
                }
            }
        };
        Ok(pool.install(work))
    }
}

fn mask_rows(masks: &[u64], n: usize) -> Vec<bool> {
    masks.iter().flat_map(|m| (0..n).map(move |j| m >> j & 1 == 1)).collect()
}

#[pymethods]
impl PyScene {
    #[new]
    fn new(snapshot: &str) -> PyResult<PyScene> {
        let snapshot: Snapshot = serde_json::from_str(snapshot).map_err(value_error)?;
        Ok(PyScene { scene: Scene::new(&snapshot).map_err(value_error)?, pool: Mutex::new(None) })
    }

    #[getter]
    fn n(&self) -> usize {
        self.scene.robot.n
    }

    #[getter]
    fn num_pairs(&self) -> usize {
        self.scene.num_pairs
    }

    #[getter]
    fn links(&self) -> Vec<String> {
        self.scene.robot.bodies.iter().map(|b| b.name.clone()).collect()
    }

    /// The handle of every object, by name.
    fn handles(&self) -> HashMap<String, Handle> {
        self.scene.objects().iter().map(|(h, o)| (o.name.clone(), *h)).collect()
    }

    #[pyo3(signature = (shapes, X_WO, ignored_links = vec![], name = None, padding = 0.0))]
    #[allow(non_snake_case)]
    fn add(
        &mut self,
        py: Python,
        shapes: &Bound<PyAny>,
        X_WO: Matrix,
        ignored_links: Vec<String>,
        name: Option<String>,
        padding: f64,
    ) -> PyResult<Handle> {
        let owner = name.clone().unwrap_or_else(|| self.scene.next_name());
        let shapes = self::shapes(py, shapes, &owner)?;
        let ignored = self.scene.link_mask(&ignored_links).map_err(value_error)?;
        self.scene.add(shapes, pose(&X_WO)?, ignored, padding, name).map_err(value_error)
    }

    fn remove(&mut self, handle: Handle) -> PyResult<()> {
        self.scene.remove(handle).map_err(value_error)
    }

    #[allow(non_snake_case)]
    fn set_pose(&mut self, handle: Handle, X_WO: Matrix) -> PyResult<()> {
        self.scene.set_pose(handle, pose(&X_WO)?).map_err(value_error)
    }

    #[pyo3(signature = (handle, link, X_LO, ignored_links = vec![], padding = None))]
    #[allow(non_snake_case)]
    fn attach(
        &mut self,
        handle: Handle,
        link: &str,
        X_LO: Matrix,
        ignored_links: Vec<String>,
        padding: Option<f64>,
    ) -> PyResult<()> {
        let ignored = self.scene.link_mask(&ignored_links).map_err(value_error)?;
        let link = self.scene.robot.link(link).map_err(value_error)?;
        self.scene.attach(handle, link, pose(&X_LO)?, ignored, padding).map_err(value_error)
    }

    #[pyo3(signature = (handle, X_WO, ignored_links = vec![], padding = None))]
    #[allow(non_snake_case)]
    fn detach(
        &mut self,
        handle: Handle,
        X_WO: Matrix,
        ignored_links: Vec<String>,
        padding: Option<f64>,
    ) -> PyResult<()> {
        let ignored = self.scene.link_mask(&ignored_links).map_err(value_error)?;
        self.scene.detach(handle, pose(&X_WO)?, ignored, padding).map_err(value_error)
    }

    #[getter]
    fn world_padding(&self) -> f64 {
        self.scene.world_padding()
    }

    fn set_world_padding(&mut self, padding: f64) -> PyResult<()> {
        self.scene.set_world_padding(padding).map_err(value_error)
    }

    #[getter]
    fn self_padding(&self) -> f64 {
        self.scene.self_padding()
    }

    fn set_self_padding(&mut self, padding: f64) -> PyResult<()> {
        self.scene.set_self_padding(padding).map_err(value_error)
    }

    #[getter]
    fn cross_arm_padding(&self) -> Option<f64> {
        self.scene.cross_arm_padding()
    }

    #[pyo3(signature = (padding = None))]
    fn set_cross_arm_padding(&mut self, padding: Option<f64>) -> PyResult<()> {
        self.scene.set_cross_arm_padding(padding).map_err(value_error)
    }

    fn padding(&self, handle: Handle) -> PyResult<f64> {
        let object = self.scene.objects().get(&handle);
        object.map(|o| o.padding).ok_or_else(|| value_error(format!("no object {handle}")))
    }

    fn set_padding(&mut self, handle: Handle, padding: f64) -> PyResult<()> {
        self.scene.set_padding(handle, padding).map_err(value_error)
    }

    #[allow(non_snake_case)]
    fn is_free<'py>(&self, py: Python<'py>, Q: Array<'py>) -> PyResult<Bound<'py, PyAny>> {
        let q = self.batch(&Q)?;
        let free: Vec<bool> = py.detach(|| q.iter().map(|q| self.scene.is_free(q)).collect());
        Ok(free.into_pyarray(py).into_any())
    }

    /// `(d, pair)`; the pair is -1 (and `d` infinite) when the scene has no candidates.
    #[allow(non_snake_case)]
    fn signed_distance<'py>(
        &self,
        py: Python<'py>,
        Q: Array<'py>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let q = self.batch(&Q)?;
        let (d, pair): (Vec<f64>, Vec<i64>) = py.detach(|| {
            let mut posed = Posed::default();
            let mut one = |q| {
                self.scene
                    .deepest(&mut posed, q)
                    .map_or((f64::INFINITY, -1), |(d, p)| (d, p.index as i64))
            };
            q.iter().map(|q| one(q)).unzip()
        });
        (d.into_pyarray(py), pair.into_pyarray(py)).into_pyobject(py)
    }

    #[allow(non_snake_case)]
    fn distance_and_grad<'py>(
        &self,
        py: Python<'py>,
        Q: Array<'py>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let (q, n) = (self.batch(&Q)?, self.scene.robot.n);
        let w: Vec<_> = py.detach(|| q.iter().map(|q| self.scene.eval_witness(q)).collect());
        let d: Vec<f64> = w.iter().map(|w| w.value).collect();
        let masks: Vec<u64> = w.iter().map(|w| w.active_mask).collect();
        let grad: Vec<f64> =
            w.into_iter().flat_map(|w| w.gradient.unwrap_or_else(|| vec![0.0; n])).collect();
        let grad = grad.into_pyarray(py).reshape([q.len(), n])?;
        let mask = mask_rows(&masks, n).into_pyarray(py).reshape([q.len(), n])?;
        (d.into_pyarray(py), grad, mask).into_pyobject(py)
    }

    /// Every candidate pair at one configuration.
    fn pair_table<'py>(&self, py: Python<'py>, q: Array<'py>) -> PyResult<Bound<'py, PyDict>> {
        let q = self.batch(&q)?;
        let [q] = &q[..] else {
            return Err(value_error("pair_table takes one configuration"));
        };
        let (scene, n) = (&self.scene, self.scene.robot.n);
        let mut posed = Posed::default();
        posed.set(scene, q);
        let (mut a, mut b) = (vec![], vec![]);
        let (mut d, mut unique, mut normal) = (vec![], vec![], vec![]);
        let (mut active, mut xor, mut padding) = (vec![], vec![], vec![]);
        let mut grad = vec![0.0; scene.num_pairs * n];
        for (g, group) in scene.groups.iter().enumerate() {
            for pair in scene.pairs(g) {
                let c = posed.contact(scene, pair);
                let row = pair.index as usize * n;
                scene.add_gradient(&posed, group, &c, &mut grad[row..row + n]);
                a.push(&scene.slots[pair.a as usize].label);
                b.push(&scene.slots[pair.b as usize].label);
                d.push(c.d);
                unique.push(c.unique);
                normal.extend(c.n);
                active.push(group.active);
                xor.push(group.xor);
                padding.push(group.padding);
            }
        }
        let count = d.len();
        let out = PyDict::new(py);
        out.set_item("label_a", a)?;
        out.set_item("label_b", b)?;
        out.set_item("distance", d.into_pyarray(py))?;
        out.set_item("grad", grad.into_pyarray(py).reshape([count, n])?)?;
        out.set_item("active_mask", mask_rows(&active, n).into_pyarray(py).reshape([count, n])?)?;
        out.set_item("xor_mask", mask_rows(&xor, n).into_pyarray(py).reshape([count, n])?)?;
        out.set_item("normal", normal.into_pyarray(py).reshape([count, 3])?)?;
        out.set_item("unique", unique.into_pyarray(py))?;
        out.set_item("padding", padding.into_pyarray(py))?;
        Ok(out)
    }

    /// `(verdict, lam, q, nodes)` per edge of the knots `Q`: 0 free, 1 colliding, 2 inconclusive.
    #[pyo3(signature = (Q, threads = 0))]
    #[allow(non_snake_case)]
    fn certify_path<'py>(
        &self,
        py: Python<'py>,
        Q: Array<'py>,
        threads: usize,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let (q, n) = (self.batch(&Q)?, self.scene.robot.n);
        let edges: Vec<EdgeCheck> = if threads == 1 {
            py.detach(|| q.windows(2).map(|e| self.scene.certify_edge(&e[0], &e[1])).collect())
        } else {
            py.detach(|| self.on_threads(threads, || self.scene.certify_path(&q)))?
        };
        let verdict: Vec<u8> = edges.iter().map(|e| e.verdict as u8).collect();
        let nodes: Vec<i64> = edges.iter().map(|e| e.nodes as i64).collect();
        let (mut lam, mut at) = (vec![], vec![]);
        for e in &edges {
            match &e.witness {
                Some((s, q)) => {
                    lam.push(*s);
                    at.extend(q);
                }
                None => {
                    lam.push(f64::NAN);
                    at.resize(at.len() + n, f64::NAN);
                }
            }
        }
        let at = at.into_pyarray(py).reshape([edges.len(), n])?;
        (verdict.into_pyarray(py), lam.into_pyarray(py), at, nodes.into_pyarray(py))
            .into_pyobject(py)
    }
}

pub(crate) fn matrix<'py>(
    py: Python<'py>,
    rows: &[Vec<f64>],
    n: usize,
) -> PyResult<Bound<'py, PyAny>> {
    Ok(rows.concat().into_pyarray(py).reshape([rows.len(), n])?.into_any())
}

pub(crate) fn ints<'py>(py: Python<'py>, k: &[usize]) -> Bound<'py, PyAny> {
    k.iter().map(|&k| k as i64).collect::<Vec<_>>().into_pyarray(py).into_any()
}

pub(crate) fn kind(k: Kind) -> &'static str {
    match k {
        Kind::Gradient => "grad",
        Kind::Blend => "blend",
    }
}

fn no_cut(reason: NoCut) -> &'static str {
    match reason {
        NoCut::NoDirection => "no_direction",
        NoCut::Fallback => "m_fb",
        NoCut::Reference => "m_ref",
        NoCut::Duplicate => "duplicate",
        NoCut::End => "end",
        NoCut::Opposed => "opposed",
    }
}

fn verdict(v: Verdict) -> &'static str {
    match v {
        Verdict::Free => "free",
        Verdict::Colliding => "colliding",
        Verdict::Inconclusive => "inconclusive",
    }
}

pub(crate) fn hit_dict<'py>(py: Python<'py>, h: Handled) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("run", h.hit.run)?;
    out.set_item("edge", h.hit.edge)?;
    out.set_item("lam", h.hit.lam)?;
    out.set_item("verdict", verdict(h.hit.verdict))?;
    out.set_item("w_is_q_col", h.hit.w_is_q_col)?;
    out.set_item("w", h.hit.w.into_pyarray(py))?;
    out.set_item("normal", h.normal.a.as_ref().map(|_| kind(h.normal.kind)))?;
    out.set_item("mask_size", h.normal.active_mask.count_ones())?;
    out.set_item("m_g", h.normal.m_g)?;
    out.set_item("theta", h.normal.theta)?;
    out.set_item("tau", h.normal.tau)?;
    out.set_item("m_fb", h.normal.m_fb)?;
    out.set_item("m_ref", h.m_ref)?;
    out.set_item("width", h.width)?;
    out.set_item("no_cut", h.no_cut.map(no_cut))?;
    out.set_item("retracted", h.retracted)?;
    let mut wings = vec![];
    for w in h.wings {
        let d = PyDict::new(py);
        d.set_item("knots", w.knots)?;
        d.set_item("skip", w.skip.map(no_cut))?;
        d.set_item("normal", w.normal.map(kind))?;
        d.set_item("edges", w.edges)?;
        d.set_item("cross_omitted", w.cross_omitted)?;
        wings.push(d);
    }
    out.set_item("wings", wings)?;
    Ok(out)
}

fn cut_dict<'py>(py: Python<'py>, c: &Cut) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("edge", c.edge)?;
    out.set_item("w", c.w.clone().into_pyarray(py))?;
    out.set_item("a", c.a.clone().into_pyarray(py))?;
    out.set_item("eps", c.eps)?;
    out.set_item("normal", kind(c.normal))?;
    out.set_item("points", c.points.clone())?;
    let rows = c.knot_rows.iter().map(|r| (r.knot, r.a.clone(), r.b));
    out.set_item("knot_rows", rows.collect::<Vec<_>>())?;
    let rows = c.cross_rows.iter().map(|r| (r.edge, r.left.clone(), r.right.clone(), r.d));
    out.set_item("cross_rows", rows.collect::<Vec<_>>())?;
    Ok(out)
}

/// The cuts of one run of an outer loop, for one state of a scene.
#[pyclass(name = "Cutter", module = "cspace_cuts")]
struct PyCutter {
    scene: Py<PyScene>,
    /// The state of the scene the cuts were made in.
    version: u64,
    cutter: Cutter,
}

#[pymethods]
impl PyCutter {
    #[new]
    fn new(py: Python, scene: Py<PyScene>, arm: &str) -> PyResult<PyCutter> {
        let version = scene.borrow(py).scene.version;
        let cutter = Cutter::new(Arm::parse(arm).map_err(value_error)?);
        Ok(PyCutter { scene, version, cutter })
    }

    #[pyo3(signature = (Q_inc, Q_cand, T_inc, T_cand, threads = 0))]
    #[allow(non_snake_case)]
    fn step<'py>(
        &mut self,
        py: Python<'py>,
        Q_inc: Array<'py>,
        Q_cand: Array<'py>,
        T_inc: f64,
        T_cand: f64,
        threads: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let scene = self.scene.borrow(py);
        if scene.scene.version != self.version {
            return Err(PyRuntimeError::new_err(
                "the scene has changed since this Cutter was made; its cuts and its incumbent no \
                 longer mean anything, so start a new one",
            ));
        }
        let (inc, cand) = (scene.batch(&Q_inc)?, scene.batch(&Q_cand)?);
        if inc.len() != cand.len() || inc.len() < 3 {
            return Err(value_error("Q_inc and Q_cand need the same number of knots, at least 3"));
        }
        if !T_inc.is_finite() || !T_cand.is_finite() {
            return Err(value_error("T_inc and T_cand must be finite"));
        }
        let (scene, cutter): (&PyScene, _) = (&scene, &mut self.cutter);
        let step = py.detach(|| {
            scene.on_threads(threads, || cutter.step(&scene.scene, &inc, &cand, T_inc, T_cand))
        })?;
        let out = PyDict::new(py);
        out.set_item("free", step.free)?;
        out.set_item("converged", step.converged)?;
        let stalled = !step.free && !step.converged && !step.hits.iter().any(|h| h.retracted);
        out.set_item("stalled", stalled)?;
        out.set_item("added", step.added)?;
        out.set_item("dropped", step.dropped)?;
        out.set_item("rows", self.rows(py)?)?;
        out.set_item("pairs", self.pairs(py)?)?;
        let hits: PyResult<Vec<_>> = step.hits.into_iter().map(|h| hit_dict(py, h)).collect();
        out.set_item("hits", hits?)?;
        out.set_item(
            "verdicts",
            step.edges.iter().map(|e| verdict(e.verdict)).collect::<Vec<_>>(),
        )?;
        out.set_item("nodes", step.edges.iter().map(|e| e.nodes).sum::<usize>())?;
        out.set_item("seconds", step.seconds)?;
        Ok(out)
    }

    /// `(k, lam, a, b, eps)`: the distinct point rows of the cuts in force.
    fn rows<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let Rows { k, lam, a, b, eps } = self.cutter.rows();
        let a = matrix(py, &a, self.scene.borrow(py).scene.robot.n)?;
        (ints(py, &k), lam.into_pyarray(py), a, b.into_pyarray(py), eps.into_pyarray(py))
            .into_pyobject(py)
    }

    /// `(k, c_left, c_right, d, eps)`: the distinct two-knot rows of the cuts in force.
    fn pairs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let Pairs { k, left, right, d, eps } = self.cutter.pairs();
        let n = self.scene.borrow(py).scene.robot.n;
        let (left, right) = (matrix(py, &left, n)?, matrix(py, &right, n)?);
        (ints(py, &k), left, right, d.into_pyarray(py), eps.into_pyarray(py)).into_pyobject(py)
    }

    /// The cuts in force, oldest first.
    fn cuts<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.cutter.cuts.iter().map(|c| cut_dict(py, c)).collect()
    }
}

#[pymodule]
fn cspace_cuts(m: &Bound<PyModule>) -> PyResult<()> {
    m.add_class::<PyScene>()?;
    m.add_class::<PyCutter>()?;
    crate::py_spline::add_to(m)
}
