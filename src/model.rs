//! The robot, immutable after load, and the snapshot it is read from (`docs/snapshot.md`).

use serde::Deserialize;

use crate::geometry::{add, mul, mul_t, norm, scale, Mat3, Shape, Transform, Vec3};

/// The most coordinates and the most moving bodies: both are held in `u64` masks.
pub const MAX: usize = 64;

#[derive(Deserialize)]
pub struct Snapshot {
    version: u32,
    n: usize,
    bodies: Vec<BodySpec>,
    body_pairs: Vec<[usize; 2]>,
    pub objects: Vec<ObjectSpec>,
}

#[derive(Deserialize)]
struct BodySpec {
    name: String,
    parent: i64,
    joint: JointSpec,
    #[serde(rename = "X_PF")]
    x_pf: PoseSpec,
    #[serde(rename = "X_MC")]
    x_mc: PoseSpec,
    hop: f64,
    shapes: Vec<ShapeSpec>,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
enum JointSpec {
    Revolute { axis: Vec3, q: usize },
    Prismatic { axis: Vec3, q: usize },
    Weld,
}

#[derive(Deserialize)]
pub struct ObjectSpec {
    pub name: String,
    #[serde(rename = "X_WO")]
    pub x_wo: PoseSpec,
    pub shapes: Vec<ShapeSpec>,
    #[serde(default)]
    pub ignored_links: Vec<String>,
    /// The bodies whose joints are mounted on it. An object with any is a fixed base of the robot.
    #[serde(default)]
    pub carries: Vec<String>,
}

#[derive(Deserialize)]
pub struct PoseSpec {
    #[serde(rename = "R")]
    r: [f64; 9],
    p: Vec3,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum ShapeSpec {
    Sphere {
        label: Option<String>,
        p: Vec3,
        r: f64,
    },
    Box {
        label: Option<String>,
        #[serde(rename = "X")]
        x: PoseSpec,
        half: Vec3,
    },
}

impl PoseSpec {
    pub fn read(&self) -> Result<Transform, String> {
        let r: Mat3 = std::array::from_fn(|i| std::array::from_fn(|j| self.r[3 * i + j]));
        let x = Transform { r, p: self.p };
        x.check().map(|()| x)
    }
}

/// A shape posed in the frame of the body or object that carries it.
#[derive(Clone, Debug)]
pub struct Placed {
    pub label: String,
    pub shape: Shape,
    pub x: Transform,
}

impl Placed {
    /// Every shape of `owner`, checked; a shape without a label is called `owner::k`, from 1.
    pub fn read_all(specs: &[ShapeSpec], owner: &str) -> Result<Vec<Placed>, String> {
        let read = |(k, spec): (usize, &ShapeSpec)| {
            let (label, shape, x) = match spec {
                ShapeSpec::Sphere { label, p, r } => {
                    let x = Transform { p: *p, ..Transform::IDENTITY };
                    x.check()?;
                    (label, Shape::Sphere { r: *r }, x)
                }
                ShapeSpec::Box { label, x, half } => (label, Shape::Box { half: *half }, x.read()?),
            };
            shape.check()?;
            let label = label.clone().unwrap_or_else(|| format!("{owner}::{}", k + 1));
            Ok(Placed { label, shape, x })
        };
        let out: Result<Vec<_>, String> = specs.iter().enumerate().map(read).collect();
        out.map_err(|e| format!("{owner}: {e}"))
    }
}

/// The radius about the origin that contains every shape.
pub fn body_radius(shapes: &[Placed]) -> f64 {
    let radii = shapes.iter().map(|s| norm(s.x.p) + s.shape.radius());
    radii.fold(0.0, f64::max)
}

/// A joint with one coordinate `q`, as a step of the forward kinematics:
/// `X_PC = c0 + s c1 + v c2` on every entry, `(s, v) = (sin q, 1 - cos q)` if revolute and `(q, 0)`
/// if prismatic, where `P` is the parent mover.
#[derive(Clone, Debug)]
pub struct Mover {
    /// The parent mover plus one; 0 is the world.
    pub parent: usize,
    pub q: usize,
    pub revolute: bool,
    pub terms: [Transform; 3],
    /// The joint axis and a point on it, in the mover's own frame.
    pub axis: Vec3,
    pub origin: Vec3,
}

#[derive(Clone, Debug)]
pub struct Body {
    pub name: String,
    /// The mover it is rigidly on plus one (never 0) and its pose on it.
    pub frame: usize,
    pub x: Transform,
    /// The coordinates that move it.
    pub mask: u64,
    pub shapes: Vec<Placed>,
    parent: Option<usize>,
    q: Option<usize>,
    p_mc: f64,
    hop: f64,
}

#[derive(Clone, Debug)]
pub struct RobotModel {
    pub n: usize,
    pub movers: Vec<Mover>,
    pub bodies: Vec<Body>,
    /// Pairs of bodies that are collision candidates.
    pub body_pairs: Vec<(usize, usize)>,
    /// The coordinates of prismatic joints.
    pub prismatic: u64,
}

impl RobotModel {
    pub fn new(snapshot: &Snapshot) -> Result<RobotModel, String> {
        let (n, count) = (snapshot.n, snapshot.bodies.len());
        if snapshot.version != 1 {
            return Err(format!("snapshot version {} is not supported", snapshot.version));
        }
        if n == 0 || n > MAX || count > MAX {
            return Err(format!(
                "a robot needs 1 to {MAX} coordinates and at most {MAX} moving bodies; got {n} and {count}"
            ));
        }
        let mut model =
            RobotModel { n, movers: vec![], bodies: vec![], body_pairs: vec![], prismatic: 0 };
        for spec in &snapshot.bodies {
            let body = model.read_body(spec).map_err(|e| format!("body {}: {e}", spec.name))?;
            model.bodies.push(body);
        }
        for &[a, b] in &snapshot.body_pairs {
            if a >= count || b >= count || a == b {
                return Err(format!("body pair [{a}, {b}] is not a pair of bodies"));
            }
            model.body_pairs.push((a, b));
        }
        Ok(model)
    }

    fn read_body(&mut self, spec: &BodySpec) -> Result<Body, String> {
        if self.link(&spec.name).is_ok() {
            return Err("the name is taken".into());
        }
        let parent = match spec.parent {
            -1 => None,
            p if p >= 0 && (p as usize) < self.bodies.len() => Some(p as usize),
            p => return Err(format!("parent {p} does not come before it")),
        };
        if !(spec.hop.is_finite() && spec.hop >= 0.0) {
            return Err("hop must be finite and not negative".into());
        }
        let (x_pf, x_mc) = (spec.x_pf.read()?, spec.x_mc.read()?);
        let (frame, on_parent, mask) = match parent {
            None => (0, Transform::IDENTITY, 0),
            Some(p) => (self.bodies[p].frame, self.bodies[p].x, self.bodies[p].mask),
        };
        // The joint frame on the parent mover.
        let x_f = on_parent.compose(&x_pf);
        let mut body = Body {
            name: spec.name.clone(),
            frame,
            x: Transform::IDENTITY,
            mask,
            shapes: Placed::read_all(&spec.shapes, &spec.name)?,
            parent,
            q: None,
            p_mc: norm(x_mc.p),
            hop: spec.hop,
        };
        let (axis, q, revolute) = match spec.joint {
            JointSpec::Weld if frame == 0 => return Err("it is welded to the world".into()),
            JointSpec::Weld => {
                body.x = x_f.compose(&x_mc);
                return Ok(body);
            }
            JointSpec::Revolute { axis, q } => (axis, q, true),
            JointSpec::Prismatic { axis, q } => (axis, q, false),
        };
        if q >= self.n || self.movers.iter().any(|m| m.q == q) {
            return Err(format!("coordinate {q} is out of range or belongs to another joint"));
        }
        let len = norm(axis);
        if !len.is_finite() || (len - 1.0).abs() > 1e-9 {
            return Err(format!("the joint axis {axis:?} is not a unit vector"));
        }
        let axis = scale(1.0 / len, axis);
        self.movers.push(Mover {
            parent: frame,
            q,
            revolute,
            terms: joint_terms(&x_f, axis, revolute, &x_mc),
            axis: mul_t(&x_mc.r, axis),
            origin: scale(-1.0, mul_t(&x_mc.r, x_mc.p)),
        });
        if !revolute {
            self.prismatic |= 1 << q;
        }
        body.frame = self.movers.len();
        body.mask |= 1 << q;
        body.q = Some(q);
        Ok(body)
    }

    /// The index of the body called `name`.
    pub fn link(&self, name: &str) -> Result<usize, String> {
        let found = self.bodies.iter().position(|b| b.name == name);
        found.ok_or_else(|| format!("the robot has no moving body called {name:?}"))
    }

    /// `(q, r)` for every joint from `body` to the world: moving that joint alone displaces no point
    /// within `radius` of the body's origin by more than `r |dq|` (a prismatic one by `|dq|`). Each
    /// `r` still lacks the travel of the prismatic joints listed before it.
    pub fn reaches(&self, body: usize, radius: f64) -> Vec<(usize, f64)> {
        let (mut out, mut r, mut at) = (vec![], radius, Some(body));
        while let Some(b) = at {
            let b = &self.bodies[b];
            if let Some(q) = b.q {
                out.push((q, r + b.p_mc));
            }
            r += b.hop;
            at = b.parent;
        }
        out
    }
}

/// The three terms of `x_f X_FM(q) x_mc` (see [`Mover`]), by Rodrigues' formula.
fn joint_terms(x_f: &Transform, axis: Vec3, revolute: bool, x_mc: &Transform) -> [Transform; 3] {
    let zero = Transform { r: [[0.0; 3]; 3], p: [0.0; 3] };
    let base = x_f.compose(x_mc);
    if !revolute {
        let p = mul(&x_f.r, axis);
        return [base, Transform { p, ..zero }, zero];
    }
    let [x, y, z] = axis;
    let k = [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]];
    // A linear term l maps the child frame by x_f.r l x_mc, with no translation of its own.
    let term = |l: Mat3| {
        let l = Transform { r: l, p: [0.0; 3] };
        Transform { r: x_f.r, p: [0.0; 3] }.compose(&l).compose(x_mc)
    };
    let kk: Mat3 = std::array::from_fn(|i| mul_t(&k, k[i]));
    [base, term(k), term(kk)]
}

impl Mover {
    /// The pose on the parent mover at coordinate `q`.
    #[inline]
    pub fn relative(&self, q: f64) -> Transform {
        let (s, v) = if self.revolute { (q.sin(), 1.0 - q.cos()) } else { (q, 0.0) };
        let [c0, c1, c2] = &self.terms;
        let mix = |a: Vec3, b: Vec3, c: Vec3| add(a, add(scale(s, b), scale(v, c)));
        Transform {
            r: std::array::from_fn(|i| mix(c0.r[i], c1.r[i], c2.r[i])),
            p: mix(c0.p, c1.p, c2.p),
        }
    }
}
