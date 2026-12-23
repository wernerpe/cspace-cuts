//! Vectors, rigid transforms, and the closed-form signed distances of sphere and box pairs.
//!
//! The signed distance is the gap between separated shapes, and minus the smallest separating
//! translation of interpenetrating ones. A [`Contact`] of the pair `(a, b)` has the unit normal `n`
//! from `b` to `a` (Drake's `nhat_BA_W`) and the witness points, with `pa - pb = d n`.

pub type Vec3 = [f64; 3];
/// Rows.
pub type Mat3 = [[f64; 3]; 3];

pub const IDENTITY: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// Candidates this close to the best one lose to the earlier one, so rounding does not pick.
const TIE: f64 = 1e-13;
/// Candidates this close in distance (m) but further than `SAME_POINT` away make a pair non-unique.
const UNIQUE_GAP: f64 = 1e-9;
const SAME_POINT: f64 = 1e-6;
/// Two box edges whose directions have a cross product below this are parallel.
const PARALLEL: f64 = 1e-9;

#[inline]
pub fn add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub fn sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub fn scale(s: f64, a: Vec3) -> Vec3 {
    [s * a[0], s * a[1], s * a[2]]
}

#[inline]
pub fn dot(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline]
pub fn norm(a: Vec3) -> f64 {
    dot(a, a).sqrt()
}

#[inline]
pub fn mul(r: &Mat3, v: Vec3) -> Vec3 {
    [dot(r[0], v), dot(r[1], v), dot(r[2], v)]
}

/// `r^T v`.
#[inline]
pub fn mul_t(r: &Mat3, v: Vec3) -> Vec3 {
    add(add(scale(v[0], r[0]), scale(v[1], r[1])), scale(v[2], r[2]))
}

#[inline]
pub fn mat_mul(a: &Mat3, b: &Mat3) -> Mat3 {
    a.map(|row| mul_t(b, row))
}

/// `a^T b`.
fn mat_t_mul(a: &Mat3, b: &Mat3) -> Mat3 {
    mat_mul(&transpose(a), b)
}

pub fn transpose(a: &Mat3) -> Mat3 {
    std::array::from_fn(|i| std::array::from_fn(|j| a[j][i]))
}

fn sign(x: f64) -> f64 {
    if x < 0.0 {
        -1.0
    } else {
        1.0
    }
}

/// The rigid transform `x -> r x + p`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transform {
    pub r: Mat3,
    pub p: Vec3,
}

impl Transform {
    pub const IDENTITY: Transform = Transform { r: IDENTITY, p: [0.0; 3] };

    #[inline]
    pub fn apply(&self, v: Vec3) -> Vec3 {
        add(mul(&self.r, v), self.p)
    }

    #[inline]
    pub fn compose(&self, other: &Transform) -> Transform {
        Transform { r: mat_mul(&self.r, &other.r), p: self.apply(other.p) }
    }

    /// An error unless every entry is finite and `r` is a rotation to 1e-6.
    pub fn check(&self) -> Result<(), String> {
        if !self.r.iter().chain([&self.p]).flatten().all(|x| x.is_finite()) {
            return Err("a pose has an entry that is not finite".into());
        }
        let g = mat_t_mul(&self.r, &self.r);
        let off = (0..9).map(|k| (g[k / 3][k % 3] - IDENTITY[k / 3][k % 3]).abs());
        if off.fold(0.0, f64::max) > 1e-6 || dot(cross(self.r[0], self.r[1]), self.r[2]) < 0.0 {
            return Err("the rotation part of a pose is not a rotation matrix".into());
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Shape {
    Sphere { r: f64 },
    Box { half: Vec3 },
}

impl Shape {
    /// Radius of the bounding sphere centred on the shape's origin.
    pub fn radius(&self) -> f64 {
        match self {
            Shape::Sphere { r } => *r,
            Shape::Box { half } => norm(*half),
        }
    }

    pub fn check(&self) -> Result<(), String> {
        let sizes = match self {
            Shape::Sphere { r } => [*r; 3],
            Shape::Box { half } => *half,
        };
        if sizes.iter().all(|x| x.is_finite() && *x > 0.0) {
            Ok(())
        } else {
            Err(format!("a shape's sizes must be finite and positive, got {self:?}"))
        }
    }
}

/// The closest (or deepest) points of a pair, in the frame its poses were given in.
#[derive(Clone, Copy, Debug)]
pub struct Contact {
    pub d: f64,
    pub n: Vec3,
    pub pa: Vec3,
    pub pb: Vec3,
    /// False when other point pairs realise the same distance (parallel features of boxes).
    pub unique: bool,
}

impl Contact {
    fn swap(self) -> Contact {
        Contact { n: scale(-1.0, self.n), pa: self.pb, pb: self.pa, ..self }
    }
}

/// The signed distance of two posed shapes.
#[inline]
pub fn distance(a: &Shape, xa: &Transform, b: &Shape, xb: &Transform) -> f64 {
    match (a, b) {
        (Shape::Sphere { r: ra }, Shape::Sphere { r: rb }) => norm(sub(xa.p, xb.p)) - ra - rb,
        (Shape::Sphere { r }, Shape::Box { half }) => sphere_box_distance(xa.p, *r, xb, *half),
        (Shape::Box { half }, Shape::Sphere { r }) => sphere_box_distance(xb.p, *r, xa, *half),
        (Shape::Box { half: ha }, Shape::Box { half: hb }) => box_box_distance(xa, *ha, xb, *hb),
    }
}

/// The signed distance of two posed shapes with its normal and witness points.
pub fn contact(a: &Shape, xa: &Transform, b: &Shape, xb: &Transform) -> Contact {
    match (a, b) {
        (Shape::Sphere { r: ra }, Shape::Sphere { r: rb }) => sphere_sphere(xa.p, *ra, xb.p, *rb),
        (Shape::Sphere { r }, Shape::Box { half }) => sphere_box(xa.p, *r, xb, *half),
        (Shape::Box { half }, Shape::Sphere { r }) => sphere_box(xb.p, *r, xa, *half).swap(),
        (Shape::Box { half: ha }, Shape::Box { half: hb }) => box_box(xa, *ha, xb, *hb),
    }
}

fn sphere_sphere(ca: Vec3, ra: f64, cb: Vec3, rb: f64) -> Contact {
    let v = sub(ca, cb);
    let len = norm(v);
    let n = if len > 0.0 { scale(1.0 / len, v) } else { [1.0, 0.0, 0.0] };
    Contact {
        d: len - ra - rb,
        n,
        pa: sub(ca, scale(ra, n)),
        pb: add(cb, scale(rb, n)),
        unique: len > 0.0,
    }
}

#[inline]
pub fn sphere_box_distance(c: Vec3, r: f64, x: &Transform, half: Vec3) -> f64 {
    let v = mul_t(&x.r, sub(c, x.p));
    let e: Vec3 = std::array::from_fn(|i| v[i].abs() - half[i]);
    let deepest = e[0].max(e[1]).max(e[2]);
    if deepest > 0.0 {
        norm(e.map(|x| x.max(0.0))) - r
    } else {
        deepest - r
    }
}

/// `a` is the sphere. With its centre inside the box the normal is the nearest face's.
fn sphere_box(c: Vec3, r: f64, x: &Transform, half: Vec3) -> Contact {
    let v = mul_t(&x.r, sub(c, x.p));
    let (d, n, nearest, unique) = match outside(v, half) {
        Some((d, n, nearest)) => (d, n, nearest, true),
        None => {
            let e: Vec3 = std::array::from_fn(|i| v[i].abs() - half[i]);
            let k = (1..3).fold(0, |k, i| if e[i] > e[k] { i } else { k });
            let (mut n, mut nearest) = ([0.0; 3], v);
            n[k] = sign(v[k]);
            nearest[k] = n[k] * half[k];
            let tied = (0..3).filter(|&i| e[i] > e[k] - UNIQUE_GAP).count() > 1;
            (e[k], n, nearest, !tied)
        }
    };
    let n = mul(&x.r, n);
    Contact { d: d - r, n, pa: sub(c, scale(r, n)), pb: x.apply(nearest), unique }
}

/// For a point outside the box `|x| <= half`: its distance, the unit direction to it from the
/// nearest point of the box, and that point. `None` for a point inside.
#[inline]
fn outside(v: Vec3, half: Vec3) -> Option<(f64, Vec3, Vec3)> {
    let nearest: Vec3 = std::array::from_fn(|i| v[i].clamp(-half[i], half[i]));
    let off = sub(v, nearest);
    let d = norm(off);
    (d > 0.0).then(|| (d, scale(1.0 / d, off), nearest))
}

// ------------------------------------------------------------------------------- two boxes
//
// Everything below works in the frame of box a: a is |x| <= ha, b is r [-hb, hb] + t.

struct Boxes {
    r: Mat3,
    t: Vec3,
    ha: Vec3,
    hb: Vec3,
}

#[derive(Clone, Copy)]
enum Axis {
    FaceA,
    FaceB,
    Edges(usize, usize),
}

impl Boxes {
    fn new(xa: &Transform, ha: Vec3, xb: &Transform, hb: Vec3) -> Boxes {
        Boxes { r: mat_t_mul(&xa.r, &xb.r), t: mul_t(&xa.r, sub(xb.p, xa.p)), ha, hb }
    }

    /// Axis `j` of box b.
    #[inline]
    fn b(&self, j: usize) -> Vec3 {
        [self.r[0][j], self.r[1][j], self.r[2][j]]
    }

    /// The gap along each of the 15 separating axes, with the unit axis from a to b.
    fn axes(&self, mut visit: impl FnMut(f64, Vec3, Axis)) {
        let gap = |u: Vec3| {
            let along = dot(u, self.t);
            let ra = (0..3).map(|i| u[i].abs() * self.ha[i]).sum::<f64>();
            let rb = (0..3).map(|j| dot(u, self.b(j)).abs() * self.hb[j]).sum::<f64>();
            (along.abs() - ra - rb, scale(sign(along), u))
        };
        for e in IDENTITY {
            let (g, u) = gap(e);
            visit(g, u, Axis::FaceA);
        }
        for j in 0..3 {
            let (g, u) = gap(self.b(j));
            visit(g, u, Axis::FaceB);
        }
        for (i, e) in IDENTITY.into_iter().enumerate() {
            for j in 0..3 {
                let c = cross(e, self.b(j));
                let len = norm(c);
                if len > PARALLEL {
                    let (g, u) = gap(scale(1.0 / len, c));
                    visit(g, u, Axis::Edges(i, j));
                }
            }
        }
    }

    /// The largest gap: negative or zero exactly when the boxes touch, and then their signed
    /// distance; else a lower bound on their distance. Earlier axes win ties.
    fn separation(&self) -> (f64, Vec3, Axis) {
        let mut best = (f64::NEG_INFINITY, [0.0; 3], Axis::FaceA);
        self.axes(|g, u, axis| {
            if g > best.0 + TIE {
                best = (g, u, axis);
            }
        });
        best
    }

    /// Every vertex of one box against the other: `(distance, unit direction a to b, pa, pb)`.
    fn vertices(&self, visit: &mut impl FnMut(f64, Vec3, Vec3, Vec3)) {
        for corner in 0..8 {
            let s: Vec3 = std::array::from_fn(|i| if corner >> i & 1 == 0 { -1.0 } else { 1.0 });
            let pb = add(mul(&self.r, times(s, self.hb)), self.t);
            if let Some((d, u, pa)) = outside(pb, self.ha) {
                visit(d, u, pa, pb);
            }
            let pa = times(s, self.ha);
            let in_b = mul_t(&self.r, sub(pa, self.t));
            if let Some((d, u, nearest)) = outside(in_b, self.hb) {
                let pb = add(mul(&self.r, nearest), self.t);
                visit(d, scale(-1.0, mul(&self.r, u)), pa, pb);
            }
        }
    }

    /// Every pair of non-parallel edges whose lines are closest inside both edges. (Any other
    /// closest edge pair has an end of an edge in it, which `vertices` covers.)
    fn edges(&self, visit: &mut impl FnMut(f64, Vec3, Vec3, Vec3)) {
        for i in 0..3 {
            for j in 0..3 {
                let b = self.b(j);
                let c = cross(IDENTITY[i], b);
                let len = norm(c);
                if len <= PARALLEL {
                    continue;
                }
                let u = scale(1.0 / len, c);
                for corner in 0..16 {
                    let s = |bit: usize| if corner >> bit & 1 == 0 { -1.0 } else { 1.0 };
                    let mut ma = [0.0; 3];
                    ma[(i + 1) % 3] = s(0) * self.ha[(i + 1) % 3];
                    ma[(i + 2) % 3] = s(1) * self.ha[(i + 2) % 3];
                    let mut mb = [0.0; 3];
                    mb[(j + 1) % 3] = s(2) * self.hb[(j + 1) % 3];
                    mb[(j + 2) % 3] = s(3) * self.hb[(j + 2) % 3];
                    let mb = add(mul(&self.r, mb), self.t);
                    let (sa, sb) = line_parameters(i, ma, b, mb);
                    if sa.abs() < self.ha[i] && sb.abs() < self.hb[j] {
                        ma[i] = sa;
                        let pb = add(mb, scale(sb, b));
                        let v = sub(pb, ma);
                        visit(norm(v), scale(sign(dot(u, v)), u), ma, pb);
                    }
                }
            }
        }
    }

    fn separated(&self) -> Contact {
        let mut best = (f64::INFINITY, [0.0; 3], [0.0; 3], [0.0; 3]);
        let mut take = |d: f64, u, pa, pb| {
            if d < best.0 - TIE {
                best = (d, u, pa, pb);
            }
        };
        self.vertices(&mut take);
        self.edges(&mut take);
        let (d, u, pa, pb) = best;
        let mut unique = true;
        let mut compare = |e: f64, _, qa: Vec3, qb: Vec3| {
            let apart = norm(sub(qa, pa)).max(norm(sub(qb, pb))) > SAME_POINT;
            unique &= !(e < d + UNIQUE_GAP && apart);
        };
        self.vertices(&mut compare);
        self.edges(&mut compare);
        Contact { d, n: scale(-1.0, u), pa, pb, unique }
    }

    /// The contact of touching boxes: the least separating translation is along `u`.
    fn penetrating(&self, d: f64, u: Vec3, axis: Axis) -> Contact {
        let n = scale(-1.0, u);
        let along_b: Vec3 = std::array::from_fn(|j| dot(u, self.b(j)));
        // The points of a furthest along u, and of b furthest against it.
        let far_a: Vec3 = std::array::from_fn(|i| sign(u[i]) * self.ha[i]);
        let far_b: Vec3 = std::array::from_fn(|j| -sign(along_b[j]) * self.hb[j]);
        let level = |v: Vec3| v.iter().any(|x| x.abs() < PARALLEL);
        let (pa, pb, mut unique) = match axis {
            Axis::FaceA => {
                let pb = add(mul(&self.r, far_b), self.t);
                (add(pb, scale(d, n)), pb, !level(along_b))
            }
            Axis::FaceB => (far_a, sub(far_a, scale(d, n)), !level(u)),
            Axis::Edges(i, j) => {
                let (mut ma, mut mb) = (far_a, far_b);
                ma[i] = 0.0;
                mb[j] = 0.0;
                let mb = add(mul(&self.r, mb), self.t);
                let (sa, sb) = line_parameters(i, ma, self.b(j), mb);
                ma[i] = sa;
                (ma, add(mb, scale(sb, self.b(j))), true)
            }
        };
        let mut close = 0;
        self.axes(|g, v, _| {
            if g > d - UNIQUE_GAP && norm(cross(u, v)) > SAME_POINT {
                close += 1;
            }
        });
        unique &= close == 0;
        Contact { d, n, pa, pb, unique }
    }
}

#[inline]
fn times(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] * b[0], a[1] * b[1], a[2] * b[2]]
}

/// The parameters of the closest points of the lines `ma + sa e_i` and `mb + sb b`, `b` a unit
/// vector not parallel to `e_i`.
#[inline]
fn line_parameters(i: usize, ma: Vec3, b: Vec3, mb: Vec3) -> (f64, f64) {
    let v = sub(mb, ma);
    let (j, k) = ((i + 1) % 3, (i + 2) % 3);
    // The part across e_i alone fixes sb.
    let sb = -(v[j] * b[j] + v[k] * b[k]) / (b[j] * b[j] + b[k] * b[k]);
    (v[i] + sb * b[i], sb)
}

fn box_box_distance(xa: &Transform, ha: Vec3, xb: &Transform, hb: Vec3) -> f64 {
    let boxes = Boxes::new(xa, ha, xb, hb);
    let (gap, _, _) = boxes.separation();
    if gap <= 0.0 {
        return gap;
    }
    let mut best = f64::INFINITY;
    boxes.vertices(&mut |d, _, _, _| best = best.min(d));
    if best - gap > TIE {
        boxes.edges(&mut |d, _, _, _| best = best.min(d));
    }
    best
}

fn box_box(xa: &Transform, ha: Vec3, xb: &Transform, hb: Vec3) -> Contact {
    let boxes = Boxes::new(xa, ha, xb, hb);
    let (gap, u, axis) = boxes.separation();
    let c = if gap <= 0.0 { boxes.penetrating(gap, u, axis) } else { boxes.separated() };
    Contact { n: mul(&xa.r, c.n), pa: xa.apply(c.pa), pb: xa.apply(c.pb), ..c }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::Rng;

    /// The interval of a shape along `n`.
    fn extent(s: &Shape, x: &Transform, n: Vec3) -> (f64, f64) {
        let c = dot(n, x.p);
        let r = match s {
            Shape::Sphere { r } => *r,
            Shape::Box { half } => {
                let u = mul_t(&x.r, n);
                (0..3).map(|i| u[i].abs() * half[i]).sum()
            }
        };
        (c - r, c + r)
    }

    fn inside(s: &Shape, x: &Transform, p: Vec3) -> bool {
        match s {
            Shape::Sphere { r } => norm(sub(p, x.p)) < r + 1e-9,
            Shape::Box { half } => {
                let v = mul_t(&x.r, sub(p, x.p));
                (0..3).all(|i| v[i].abs() < half[i] + 1e-9)
            }
        }
    }

    /// Optimality is checked by duality: the gap along any direction bounds the signed distance
    /// from below, and the reported normal must attain it.
    #[test]
    fn contacts_are_optimal() {
        let mut rng = Rng::new(1);
        let (mut apart, mut deep) = (0, 0);
        for k in 0..60_000 {
            let mut shape = |sphere: bool| {
                if sphere {
                    Shape::Sphere { r: rng.uniform(0.02, 0.5) }
                } else {
                    Shape::Box { half: std::array::from_fn(|_| rng.uniform(0.02, 0.5)) }
                }
            };
            let (a, b) = (shape(k % 4 == 1 || k % 4 == 3), shape(k % 4 == 2 || k % 4 == 3));
            let (xa, xb) = (rng.pose(0.8), rng.pose(0.8));
            let c = contact(&a, &xa, &b, &xb);
            assert!((c.d - distance(&a, &xa, &b, &xb)).abs() < 1e-12);
            assert!((norm(c.n) - 1.0).abs() < 1e-12);
            assert!(norm(sub(sub(c.pa, c.pb), scale(c.d, c.n))) < 1e-9, "{c:?}");
            let gap = |n: Vec3| extent(&a, &xa, n).0 - extent(&b, &xb, n).1;
            assert!((gap(c.n) - c.d).abs() < 1e-9, "{a:?} {b:?} {c:?} {}", gap(c.n));
            assert!(inside(&a, &xa, c.pa) && inside(&b, &xb, c.pb), "{a:?} {b:?} {c:?}");
            for _ in 0..20 {
                assert!(gap(rng.unit()) <= c.d + 1e-12);
            }
            let s = contact(&b, &xb, &a, &xa);
            assert!((s.d - c.d).abs() < 1e-12);
            if c.d > 0.0 {
                apart += 1
            } else {
                deep += 1
            }
        }
        assert!(apart > 5_000 && deep > 5_000, "{apart} {deep}");
    }

    #[test]
    fn parallel_faces_are_not_unique() {
        let half = [0.1, 0.2, 0.3];
        let (a, b) = (Shape::Box { half }, Shape::Box { half });
        let at = |p| Transform { r: IDENTITY, p };
        for d in [0.05, -0.05] {
            let c = contact(&a, &at([0.0; 3]), &b, &at([0.2 + d, 0.01, 0.02]));
            assert!((c.d - d).abs() < 1e-15 && c.n == [-1.0, 0.0, 0.0] && !c.unique);
        }
        // Crossed plates: no vertex over the other face.
        let (a, b) = (Shape::Box { half: [1.0, 0.1, 0.1] }, Shape::Box { half: [0.1, 1.0, 0.1] });
        let c = contact(&a, &at([0.0; 3]), &b, &at([0.0, 0.0, 0.3]));
        assert!((c.d - 0.1).abs() < 1e-15 && !c.unique);
    }

    #[test]
    fn sphere_centre_inside_a_box_uses_the_nearest_face() {
        let b = Shape::Box { half: [1.0, 1.0, 1.0] };
        let x = Transform { r: IDENTITY, p: [0.0, -0.9, 0.1] };
        let c = contact(&Shape::Sphere { r: 0.2 }, &x, &b, &Transform::IDENTITY);
        assert!((c.d + 0.3).abs() < 1e-15 && c.n == [0.0, -1.0, 0.0]);
        assert_eq!(c.pb, [0.0, -1.0, 0.1]);
    }
}
