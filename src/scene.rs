//! The scene: the robot and the objects around it, and the flat arrays every query runs on.
//!
//! Changing an object rebuilds the arrays, about as much work as one distance query; the robot
//! model is not touched.
//!
//! Every pair of units has a padding `p >= 0` (m), and everything here that is called a distance,
//! a gap or a lower bound is the geometric one minus `p`: the signed distance after one of the two
//! is inflated by a ball of radius `p`. [`gap`], [`Posed::distance`] and [`Posed::contact`] are
//! where it is subtracted. Inflation does not change how far a pair can move, so gradients and
//! reaches do not know of it.

use std::collections::BTreeMap;

use crate::geometry::{contact, distance, mat_mul, norm, sub, Contact, Shape, Transform, Vec3};
use crate::model::{body_radius, Placed, RobotModel, Snapshot, MAX};

/// Room for rounding when a bounding sphere settles a whole group of pairs.
const CULL: f64 = 1e-12;

pub type Handle = u64;

#[derive(Clone, Debug)]
pub struct Object {
    pub name: String,
    pub shapes: Vec<Placed>,
    /// The body it is attached to, or `None` in the world.
    pub link: Option<usize>,
    /// Its pose in that body, or in the world.
    pub x: Transform,
    /// The bodies it is not a candidate with, by index.
    pub ignored_links: u64,
    /// Added to the padding of every pair it is in (m).
    pub padding: f64,
    /// For a fixed base of the robot, the coordinates of the joints mounted on it; else 0.
    pub carries: u64,
}

/// A shape on a frame (0 the world, else a mover plus one).
#[derive(Clone, Debug)]
pub struct Slot {
    pub frame: usize,
    pub x: Transform,
    pub shape: Shape,
    pub radius: f64,
    pub label: String,
}

/// A rigid set of shapes: a body or an object.
#[derive(Clone, Debug)]
struct Unit {
    frame: usize,
    slots: std::ops::Range<usize>,
    center: Vec3,
    radius: f64,
    mask: u64,
    reaches: Vec<(usize, f64)>,
}

/// Every pair of shapes between two units.
#[derive(Clone, Copy, Debug)]
pub struct Group {
    a: usize,
    b: usize,
    /// The index of its first pair of shapes.
    first: usize,
    /// The coordinates that move either unit, and those that move exactly one.
    pub active: u64,
    pub xor: u64,
    pub padding: f64,
}

/// One candidate pair of shapes.
#[derive(Clone, Copy, Debug)]
pub struct Pair {
    pub group: u32,
    pub a: u32,
    pub b: u32,
    pub index: u32,
}

#[derive(Clone, Debug)]
pub struct Scene {
    pub robot: RobotModel,
    objects: BTreeMap<Handle, Object>,
    next: Handle,
    /// Counts the changes to the objects and the paddings.
    pub version: u64,
    world_padding: f64,
    self_padding: f64,
    cross_arm_padding: Option<f64>,
    pub slots: Vec<Slot>,
    units: Vec<Unit>,
    pub groups: Vec<Group>,
    pub num_pairs: usize,
    /// The smallest padded distance over the pairs no coordinate moves, and its pair.
    pub still: Option<(f64, Pair)>,
}

/// Poses of the frames and world centres of the shapes at one configuration, the latter on demand.
#[derive(Default)]
pub struct Posed {
    pub frames: Vec<Transform>,
    centers: Vec<Vec3>,
    stamps: Vec<u32>,
    stamp: u32,
}

/// The padded gap between two spheres.
#[inline]
fn gap(ca: Vec3, ra: f64, cb: Vec3, rb: f64, padding: f64) -> f64 {
    norm(sub(ca, cb)) - ra - rb - padding
}

fn check_padding(padding: f64) -> Result<f64, String> {
    if padding.is_finite() && padding >= 0.0 {
        Ok(padding)
    } else {
        Err(format!("a padding must be finite and not negative, got {padding}"))
    }
}

impl Posed {
    pub fn set(&mut self, scene: &Scene, q: &[f64]) {
        scene.robot.poses(q, &mut self.frames);
        self.centers.resize(scene.slots.len(), [0.0; 3]);
        self.stamps.resize(scene.slots.len(), self.stamp);
        if self.stamp == u32::MAX {
            self.stamps.fill(0);
            self.stamp = 0;
        }
        self.stamp += 1;
    }

    #[inline]
    fn point(&self, frame: usize, p: Vec3) -> Vec3 {
        if frame == 0 {
            p
        } else {
            self.frames[frame].apply(p)
        }
    }

    #[inline]
    fn center(&mut self, scene: &Scene, slot: usize) -> Vec3 {
        if self.stamps[slot] != self.stamp {
            let s = &scene.slots[slot];
            self.centers[slot] = self.point(s.frame, s.x.p);
            self.stamps[slot] = self.stamp;
        }
        self.centers[slot]
    }

    /// The world pose of a slot; a sphere's rotation is left out.
    #[inline]
    fn pose(&mut self, scene: &Scene, slot: usize) -> Transform {
        let p = self.center(scene, slot);
        let s = &scene.slots[slot];
        match s.shape {
            Shape::Sphere { .. } => Transform { p, ..s.x },
            Shape::Box { .. } if s.frame == 0 => s.x,
            Shape::Box { .. } => {
                let r = &self.frames[s.frame].r;
                let r = mat_mul(r, &s.x.r);
                Transform { r, p }
            }
        }
    }

    /// The padded gap between the bounding spheres of a pair: at most its padded signed distance,
    /// and equal to it for two spheres.
    #[inline]
    pub fn lower_bound(&mut self, scene: &Scene, pair: Pair) -> f64 {
        let (a, b) = (pair.a as usize, pair.b as usize);
        let (ca, cb) = (self.center(scene, a), self.center(scene, b));
        let padding = scene.groups[pair.group as usize].padding;
        gap(ca, scene.slots[a].radius, cb, scene.slots[b].radius, padding)
    }

    /// The padded signed distance of a pair whose lower bound is known.
    #[inline]
    pub fn distance(&mut self, scene: &Scene, pair: Pair, lower: f64) -> f64 {
        let (a, b) = (pair.a as usize, pair.b as usize);
        let (sa, sb) = (&scene.slots[a].shape, &scene.slots[b].shape);
        if let (Shape::Sphere { .. }, Shape::Sphere { .. }) = (sa, sb) {
            return lower;
        }
        let (xa, xb) = (self.pose(scene, a), self.pose(scene, b));
        distance(sa, &xa, sb, &xb) - scene.groups[pair.group as usize].padding
    }

    /// The padded signed distance with its normal; the witness points stay on the shapes themselves.
    pub fn contact(&mut self, scene: &Scene, pair: Pair) -> Contact {
        let (a, b) = (pair.a as usize, pair.b as usize);
        let (xa, xb) = (self.pose(scene, a), self.pose(scene, b));
        let c = contact(&scene.slots[a].shape, &xa, &scene.slots[b].shape, &xb);
        Contact { d: c.d - scene.groups[pair.group as usize].padding, ..c }
    }
}

impl Scene {
    pub fn new(snapshot: &Snapshot) -> Result<Scene, String> {
        let mut scene = Scene {
            robot: RobotModel::new(snapshot)?,
            objects: BTreeMap::new(),
            next: 0,
            version: 0,
            world_padding: 0.0,
            self_padding: 0.0,
            cross_arm_padding: None,
            slots: vec![],
            units: vec![],
            groups: vec![],
            num_pairs: 0,
            still: None,
        };
        for o in &snapshot.objects {
            let named = |e| format!("object {}: {e}", o.name);
            let shapes = Placed::read_all(&o.shapes, &o.name)?;
            let ignored = scene.link_mask(&o.ignored_links).map_err(named)?;
            let x_wo = o.x_wo.read().map_err(named)?;
            let handle = scene.insert(shapes, x_wo, ignored, 0.0, Some(o.name.clone()))?;
            let carried = scene.link_mask(&o.carries).map_err(named)?;
            let bodies = scene.robot.bodies.iter().enumerate();
            let masks = bodies.filter(|(b, _)| carried >> b & 1 == 1).map(|(_, body)| body.mask);
            let carries = masks.fold(0, |all, mask| all | mask);
            scene.object(handle)?.carries = carries;
        }
        scene.rebuild();
        Ok(scene)
    }

    pub fn link_mask<S: AsRef<str>>(&self, names: &[S]) -> Result<u64, String> {
        let mut bits = names.iter().map(|n| self.robot.link(n.as_ref()).map(|b| 1 << b));
        bits.try_fold(0, |mask, bit| Ok(mask | bit?))
    }

    pub fn objects(&self) -> &BTreeMap<Handle, Object> {
        &self.objects
    }

    /// What the next object is called if it is not given a name: `object<handle>`.
    pub fn next_name(&self) -> String {
        format!("object{}", self.next)
    }

    /// Add an object fixed in the world.
    pub fn add(
        &mut self,
        shapes: Vec<Placed>,
        x_wo: Transform,
        ignored_links: u64,
        padding: f64,
        name: Option<String>,
    ) -> Result<Handle, String> {
        let handle = self.insert(shapes, x_wo, ignored_links, padding, name)?;
        self.rebuild();
        Ok(handle)
    }

    fn insert(
        &mut self,
        shapes: Vec<Placed>,
        x: Transform,
        ignored_links: u64,
        padding: f64,
        name: Option<String>,
    ) -> Result<Handle, String> {
        x.check()?;
        check_padding(padding)?;
        let name = name.unwrap_or_else(|| self.next_name());
        if self.objects.values().any(|o| o.name == name) {
            return Err(format!("the scene already has an object called {name:?}"));
        }
        let handle = self.next;
        self.next += 1;
        let object = Object { name, shapes, link: None, x, ignored_links, padding, carries: 0 };
        self.objects.insert(handle, object);
        Ok(handle)
    }

    fn object(&mut self, handle: Handle) -> Result<&mut Object, String> {
        self.objects.get_mut(&handle).ok_or_else(|| format!("the scene has no object {handle}"))
    }

    pub fn remove(&mut self, handle: Handle) -> Result<(), String> {
        self.object(handle)?;
        self.objects.remove(&handle);
        self.rebuild();
        Ok(())
    }

    pub fn set_pose(&mut self, handle: Handle, x_wo: Transform) -> Result<(), String> {
        x_wo.check()?;
        let object = self.object(handle)?;
        if object.link.is_some() {
            return Err(format!("object {handle} is attached; detach it to place it in the world"));
        }
        object.x = x_wo;
        self.rebuild();
        Ok(())
    }

    pub fn world_padding(&self) -> f64 {
        self.world_padding
    }

    /// The padding of every pair with an object in it, the robot's fixed bases aside, and of pairs
    /// across arms unless they have their own.
    pub fn set_world_padding(&mut self, padding: f64) -> Result<(), String> {
        self.world_padding = check_padding(padding)?;
        self.rebuild();
        Ok(())
    }

    pub fn self_padding(&self) -> f64 {
        self.self_padding
    }

    /// The padding of every pair of links of one arm, its fixed base included.
    pub fn set_self_padding(&mut self, padding: f64) -> Result<(), String> {
        self.self_padding = check_padding(padding)?;
        self.rebuild();
        Ok(())
    }

    pub fn cross_arm_padding(&self) -> Option<f64> {
        self.cross_arm_padding
    }

    /// The padding of every pair of links of different arms, fixed bases included; `None` for the
    /// world padding. Two links are of one arm when some joint moves both.
    pub fn set_cross_arm_padding(&mut self, padding: Option<f64>) -> Result<(), String> {
        self.cross_arm_padding = padding.map(check_padding).transpose()?;
        self.rebuild();
        Ok(())
    }

    /// An object's own padding, on top of the pair's.
    pub fn set_padding(&mut self, handle: Handle, padding: f64) -> Result<(), String> {
        self.object(handle)?.padding = check_padding(padding)?;
        self.rebuild();
        Ok(())
    }

    /// Hold an object on a body, at `x_lo` in its frame. `ignored_links` replaces the object's, and
    /// so does `padding` if it is given.
    pub fn attach(
        &mut self,
        handle: Handle,
        link: usize,
        x_lo: Transform,
        ignored_links: u64,
        padding: Option<f64>,
    ) -> Result<(), String> {
        x_lo.check()?;
        let object = self.object(handle)?;
        object.padding = check_padding(padding.unwrap_or(object.padding))?;
        (object.link, object.x, object.ignored_links) = (Some(link), x_lo, ignored_links);
        self.rebuild();
        Ok(())
    }

    pub fn detach(
        &mut self,
        handle: Handle,
        x_wo: Transform,
        ignored_links: u64,
        padding: Option<f64>,
    ) -> Result<(), String> {
        x_wo.check()?;
        let object = self.object(handle)?;
        if object.link.is_none() {
            return Err(format!("object {handle} is not attached"));
        }
        object.padding = check_padding(padding.unwrap_or(object.padding))?;
        (object.link, object.x, object.ignored_links) = (None, x_wo, ignored_links);
        self.rebuild();
        Ok(())
    }

    fn rebuild(&mut self) {
        self.version += 1;
        let Scene { robot, objects, slots, units, groups, .. } = self;
        slots.clear();
        units.clear();
        groups.clear();
        let mut unit = |shapes: &[Placed], frame: usize, x: &Transform, mask, reaches| {
            let start = slots.len();
            slots.extend(shapes.iter().map(|s| Slot {
                frame,
                x: x.compose(&s.x),
                shape: s.shape,
                radius: s.shape.radius(),
                label: s.label.clone(),
            }));
            let (center, radius) = bounding_sphere(&slots[start..]);
            let slots = start..slots.len();
            units.push(Unit { frame, slots, center, radius, mask, reaches });
        };
        for (b, body) in robot.bodies.iter().enumerate() {
            let reaches = robot.reaches(b, body_radius(&body.shapes));
            unit(&body.shapes, body.frame, &body.x, body.mask, reaches);
        }
        for o in objects.values() {
            match o.link {
                None => unit(&o.shapes, 0, &o.x, 0, vec![]),
                Some(b) => {
                    // As a body welded to the link: its shapes reach through X_LO.
                    let radius = body_radius(&o.shapes) + norm(o.x.p);
                    let body = &robot.bodies[b];
                    unit(
                        &o.shapes,
                        body.frame,
                        &body.x.compose(&o.x),
                        body.mask,
                        robot.reaches(b, radius),
                    );
                }
            }
        }

        let mut pairs = robot.body_pairs.clone();
        let first_object = robot.bodies.len();
        let held: Vec<&Object> = objects.values().collect();
        for (k, o) in objects.values().enumerate() {
            let k = first_object + k;
            for b in 0..first_object {
                let rigid = o.link.is_some() && units[b].frame == units[k].frame;
                if o.ignored_links >> b & 1 == 0 && !rigid {
                    pairs.push((b, k));
                }
            }
            pairs.extend(
                (first_object..k).filter(|&j| units[j].frame != units[k].frame).map(|j| (j, k)),
            );
        }
        // In a pair (a, b) an object never comes before a body.
        let own = |unit: usize| unit.checked_sub(first_object).map(|k| held[k]);
        let between = |a: u64, b: u64| {
            if a & b != 0 {
                self.self_padding
            } else {
                self.cross_arm_padding.unwrap_or(self.world_padding)
            }
        };
        let padding = |a: usize, b: usize| match (own(a), own(b)) {
            (None, None) => between(units[a].mask, units[b].mask),
            (None, Some(o)) if o.carries != 0 && o.link.is_none() => {
                between(units[a].mask, o.carries) + o.padding
            }
            (a, b) => {
                self.world_padding + a.map_or(0.0, |o| o.padding) + b.map_or(0.0, |o| o.padding)
            }
        };
        let mut first = 0;
        for (a, b) in pairs {
            let (ua, ub) = (&units[a], &units[b]);
            if ua.slots.is_empty() || ub.slots.is_empty() {
                continue;
            }
            let (active, xor) = (ua.mask | ub.mask, ua.mask ^ ub.mask);
            groups.push(Group { a, b, first, active, xor, padding: padding(a, b) });
            first += ua.slots.len() * ub.slots.len();
        }
        self.num_pairs = first;
        self.still = self.still_pairs();
    }

    /// The closest of the pairs that no coordinate moves, whose distances are constant.
    fn still_pairs(&self) -> Option<(f64, Pair)> {
        let mut posed = Posed::default();
        posed.set(self, &vec![0.0; self.robot.n]);
        let mut best: Option<(f64, Pair)> = None;
        for g in (0..self.groups.len()).filter(|&g| self.groups[g].xor == 0) {
            for pair in self.pairs(g) {
                let lower = posed.lower_bound(self, pair);
                let d = posed.distance(self, pair, lower);
                if best.is_none_or(|(b, _)| d < b) {
                    best = Some((d, pair));
                }
            }
        }
        best
    }

    /// Every pair of shapes of a group.
    pub fn pairs(&self, group: usize) -> impl Iterator<Item = Pair> + '_ {
        let g = &self.groups[group];
        let (a, b) = (self.units[g.a].slots.clone(), self.units[g.b].slots.clone());
        let index = g.first;
        let width = b.len();
        a.enumerate().flat_map(move |(i, a)| {
            b.clone().enumerate().map(move |(j, b)| Pair {
                group: group as u32,
                a: a as u32,
                b: b as u32,
                index: (index + i * width + j) as u32,
            })
        })
    }

    /// Visit the pairs of a group whose padded bounding-sphere gap is at most `limit()`, skipping
    /// most of the others together. `limit` may fall between visits.
    #[inline]
    pub fn near_pairs(
        &self,
        posed: &mut Posed,
        group: usize,
        limit: impl Fn() -> f64,
        mut visit: impl FnMut(&mut Posed, Pair, f64),
    ) {
        let g = &self.groups[group];
        let (ua, ub) = (&self.units[g.a], &self.units[g.b]);
        let ca = posed.point(ua.frame, ua.center);
        let cb = posed.point(ub.frame, ub.center);
        if gap(ca, ua.radius, cb, ub.radius, g.padding) > limit() + CULL {
            return;
        }
        for (i, a) in ua.slots.clone().enumerate() {
            let (c, ra) = (posed.center(self, a), self.slots[a].radius);
            if gap(c, ra, cb, ub.radius, g.padding) > limit() + CULL {
                continue;
            }
            for (j, b) in ub.slots.clone().enumerate() {
                let pair = Pair {
                    group: group as u32,
                    a: a as u32,
                    b: b as u32,
                    index: (g.first + i * ub.slots.len() + j) as u32,
                };
                let lower = gap(c, ra, posed.center(self, b), self.slots[b].radius, g.padding);
                if lower <= limit() {
                    visit(posed, pair, lower);
                }
            }
        }
    }

    /// The motion bounds of every group on an edge whose coordinates stay within `abs_max` in
    /// absolute value: `out[g n + j]` bounds how far a unit step of `q_j` moves the two sides of
    /// group `g` relative to each other. Zero outside the group's xor mask.
    pub fn motion_bounds(&self, abs_max: &[f64], out: &mut Vec<f64>) {
        let n = self.robot.n;
        out.clear();
        out.resize(n * self.groups.len(), 0.0);
        for (g, row) in self.groups.iter().zip(out.chunks_exact_mut(n)) {
            for unit in [&self.units[g.a], &self.units[g.b]] {
                let mut travel = 0.0;
                for &(q, r) in &unit.reaches {
                    let slides = self.robot.prismatic >> q & 1 == 1;
                    if g.xor >> q & 1 == 1 {
                        row[q] = if slides { 1.0 } else { r + travel };
                    }
                    if slides {
                        travel += abs_max[q];
                    }
                }
            }
        }
    }

    /// The raw gradient `n . (J_a - J_b)` of a pair's signed distance, padded or not, added into
    /// `out`.
    pub fn add_gradient(&self, posed: &Posed, group: &Group, c: &Contact, out: &mut [f64]) {
        // A coordinate that moves both sides moves them as one, so only the xor mask counts.
        let (a, b) = (self.units[group.a].mask, self.units[group.b].mask);
        self.robot.add_jacobian(&posed.frames, a & !b, c.pa, c.n, 1.0, out);
        self.robot.add_jacobian(&posed.frames, b & !a, c.pb, c.n, -1.0, out);
    }
}

/// A sphere around the shapes' bounding spheres, centred on the middle of their extent.
fn bounding_sphere(slots: &[Slot]) -> (Vec3, f64) {
    let bound = |pick: fn(f64, f64) -> f64, sign: f64, from: f64| -> Vec3 {
        std::array::from_fn(|i| slots.iter().map(|s| s.x.p[i] + sign * s.radius).fold(from, pick))
    };
    if slots.is_empty() {
        return ([0.0; 3], 0.0);
    }
    let lo = bound(f64::min, -1.0, f64::INFINITY);
    let hi = bound(f64::max, 1.0, f64::NEG_INFINITY);
    let c: Vec3 = std::array::from_fn(|i| 0.5 * (lo[i] + hi[i]));
    let r = slots.iter().map(|s| norm(sub(s.x.p, c)) + s.radius);
    (c, r.fold(0.0, f64::max))
}

const _: () = assert!(MAX == u64::BITS as usize);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::certify::Verdict;
    use crate::oracle::ConstraintOracle;
    use crate::testing::{held_shapes, random_snapshot, Rng};

    fn all_pairs(scene: &Scene) -> Vec<Pair> {
        (0..scene.groups.len()).flat_map(|g| scene.pairs(g)).collect()
    }

    /// No step moves a pair's distance by more than its motion bound, held objects included, and the
    /// bound is not idle.
    #[test]
    fn motion_bounds_are_sound() {
        let mut rng = Rng::new(3);
        let (mut posed, mut bounds, mut tightest) = (Posed::default(), vec![], 0.0f64);
        for _ in 0..150 {
            let mut scene = Scene::new(&random_snapshot(&mut rng)).unwrap();
            let held = scene.add(held_shapes(&mut rng), Transform::IDENTITY, 0, 0.0, None).unwrap();
            let link = rng.below(8);
            scene.attach(held, link, rng.pose(0.5), 0, None).unwrap();
            let n = scene.robot.n;
            for _ in 0..30 {
                let q: Vec<f64> = (0..n).map(|_| rng.uniform(-1.0, 1.0)).collect();
                let one = rng.below(n);
                let single = rng.below(2) == 0;
                let step = |j: usize, x: f64| if single && j != one { 0.0 } else { x };
                let dq: Vec<f64> = (0..n).map(|j| step(j, rng.uniform(-0.2, 0.2))).collect();
                let to: Vec<f64> = q.iter().zip(&dq).map(|(a, b)| a + b).collect();
                let abs_max: Vec<f64> =
                    q.iter().zip(&to).map(|(a, b)| a.abs().max(b.abs())).collect();
                scene.motion_bounds(&abs_max, &mut bounds);
                let mut measure = |q: &[f64]| -> Vec<f64> {
                    posed.set(&scene, q);
                    all_pairs(&scene).iter().map(|&p| posed.contact(&scene, p).d).collect()
                };
                let (from, to) = (measure(&q), measure(&to));
                for (pair, (a, b)) in all_pairs(&scene).iter().zip(from.iter().zip(&to)) {
                    let g = pair.group as usize;
                    let bound: f64 = (0..n).map(|j| bounds[g * n + j] * dq[j].abs()).sum();
                    assert!((a - b).abs() <= bound + 1e-12, "{} > {bound}", (a - b).abs());
                    tightest = tightest.max((a - b).abs() / bound.max(1e-9));
                }
            }
        }
        assert!(tightest > 0.9, "{tightest}");
    }

    #[test]
    fn moving_and_holding_an_object() {
        let mut rng = Rng::new(4);
        let mut scene = Scene::new(&random_snapshot(&mut rng)).unwrap();
        let (n, before) = (scene.robot.n, scene.num_pairs);
        let q: Vec<f64> = (0..n).map(|_| rng.uniform(-1.0, 1.0)).collect();
        let table = |scene: &Scene, h: Handle| -> Vec<f64> {
            let mut posed = Posed::default();
            posed.set(scene, &q);
            let owned = |s: u32| scene.slots[s as usize].label.starts_with(&format!("object{h}::"));
            let pairs = all_pairs(scene)
                .into_iter()
                .filter(|p| owned(p.b) && p.a < scene.units[7].slots.end as u32);
            pairs.map(|p| posed.contact(scene, p).d).collect()
        };
        let h = scene.add(held_shapes(&mut rng), rng.pose(0.5), 0, 0.0, None).unwrap();
        let mut posed = Posed::default();
        posed.set(&scene, &q);
        // Held at its own place in the world, it keeps its distances to the bodies.
        let body = &scene.robot.bodies[7];
        let x_wb = posed.frames[body.frame].compose(&body.x);
        let x_lo = rng.pose(0.4);
        scene.set_pose(h, x_wb.compose(&x_lo)).unwrap();
        let free = table(&scene, h);
        scene.attach(h, 7, x_lo, 0, None).unwrap();
        assert!(scene.set_pose(h, x_lo).is_err());
        let held = table(&scene, h);
        assert!(!held.is_empty() && held.len() <= free.len());
        assert!(held.iter().all(|d| free.iter().any(|e| (d - e).abs() < 1e-12)));
        scene.detach(h, x_wb.compose(&x_lo), 0, None).unwrap();
        assert_eq!(table(&scene, h).len(), free.len());
        scene.remove(h).unwrap();
        assert!(scene.remove(h).is_err());
        assert_eq!(scene.num_pairs, before);
    }

    /// A scene with a held object, and random paddings if asked.
    fn padded_scene(rng: &mut Rng, padded: bool) -> Scene {
        let mut snapshot = random_snapshot(rng);
        snapshot.objects[0].carries = vec!["b0".into()];
        let mut scene = Scene::new(&snapshot).unwrap();
        let held = scene.add(held_shapes(rng), Transform::IDENTITY, 0, 0.0, None).unwrap();
        scene.attach(held, rng.below(8), rng.pose(0.3), 0, None).unwrap();
        if padded {
            scene.set_world_padding(rng.uniform(0.0, 0.05)).unwrap();
            scene.set_self_padding(rng.uniform(0.0, 0.02)).unwrap();
            let cross = [None, Some(rng.uniform(0.0, 0.03))][rng.below(2)];
            scene.set_cross_arm_padding(cross).unwrap();
            for h in 0..=held {
                scene.set_padding(h, rng.uniform(0.0, 0.05)).unwrap();
            }
        }
        scene
    }

    /// The padding a pair of units should have, from the rule as it is documented.
    fn expected_padding(scene: &Scene, a: usize, b: usize) -> f64 {
        let bodies = scene.robot.bodies.len();
        let object = |u: usize| scene.objects.values().nth(u.wrapping_sub(bodies));
        let is_link = |u: usize| u < bodies;
        // The base of `padded_scene` carries `b0`, so its arm is what the joint of `b0` moves.
        let arm = |u: usize| -> Vec<usize> {
            let mask = scene.robot.bodies[if is_link(u) { u } else { 0 }].mask;
            (0..64).filter(|j| mask >> j & 1 == 1).collect()
        };
        let is_robot = |u: usize| is_link(u) || object(u).is_some_and(|o| o.name == "o0");
        let own = |u: usize| if is_link(u) { 0.0 } else { object(u).unwrap().padding };
        let pair = if !(is_robot(a) && is_robot(b)) {
            scene.world_padding
        } else if arm(a).iter().any(|j| arm(b).contains(j)) {
            scene.self_padding
        } else {
            scene.cross_arm_padding.unwrap_or(scene.world_padding)
        };
        own(a) + own(b) + pair
    }

    /// Against a scan of every pair of shapes that knows neither groups' paddings nor culling.
    #[test]
    fn padding_shifts_distances_and_nothing_else() {
        let mut rng = Rng::new(9);
        let (mut posed, mut near, mut kinds) = (Posed::default(), 0, [0; 2]);
        for _ in 0..400 {
            let scene = padded_scene(&mut rng, true);
            let mut plain = scene.clone();
            plain.set_world_padding(0.0).unwrap();
            plain.set_self_padding(0.0).unwrap();
            plain.set_cross_arm_padding(None).unwrap();
            for g in scene.groups.iter().filter(|g| g.b < scene.robot.bodies.len()) {
                kinds[(scene.units[g.a].mask & scene.units[g.b].mask == 0) as usize] += 1;
            }
            plain.objects.keys().copied().collect::<Vec<_>>().into_iter().for_each(|h| {
                plain.set_padding(h, 0.0).unwrap();
            });
            for _ in 0..10 {
                let q: Vec<f64> = (0..scene.robot.n).map(|_| rng.uniform(-1.0, 1.0)).collect();
                let mut frames = vec![];
                scene.robot.poses(&q, &mut frames);
                let place = |s: u32| {
                    let s = &scene.slots[s as usize];
                    (s.shape, frames[s.frame].compose(&s.x))
                };
                let mut least = f64::INFINITY;
                for pair in all_pairs(&scene) {
                    let ((sa, xa), (sb, xb)) = (place(pair.a), place(pair.b));
                    let g = &scene.groups[pair.group as usize];
                    let raw = contact(&sa, &xa, &sb, &xb);
                    let want = raw.d - expected_padding(&scene, g.a, g.b);
                    least = least.min(want);
                    posed.set(&scene, &q);
                    let c = posed.contact(&scene, pair);
                    let lower = posed.lower_bound(&scene, pair);
                    assert!((c.d - want).abs() < 1e-14, "{} {want}", c.d);
                    assert!((posed.distance(&scene, pair, lower) - want).abs() < 1e-14);
                    assert!(lower < want + 1e-14);
                    posed.set(&plain, &q);
                    let p = posed.contact(&plain, pair);
                    assert!((p.n, p.pa, p.pb) == (c.n, c.pa, c.pb), "the contact is the same");
                }
                let value = scene.value(&q);
                assert!(value == least || (value - least).abs() < 1e-14, "{value} {least}");
                assert_eq!(scene.is_free(&q), least > 0.0);
                near += (least <= 0.0 && plain.is_free(&q)) as usize;
            }
        }
        assert!(near > 100, "configurations only the padding forbids: {near}");
        assert!(kinds[0] > 500 && kinds[1] > 500, "one arm, two arms: {kinds:?}");
    }

    /// Spheres padded by `p` are spheres with larger radii. With links larger by half the self
    /// padding, and objects by the rest, every pair gets its own padding: exactly when the world and
    /// the self padding are equal, or when no two objects meet. The reach of the moving units is
    /// held at the padded scene's, since larger spheres would raise it.
    #[test]
    fn padding_is_inflation_of_spheres() {
        let mut rng = Rng::new(10);
        let (mut count, mut near) = ([0; 3], [0; 3]);
        for trial in 0..2000 {
            let mut scene = padded_scene(&mut rng, true);
            let to_sphere = |s: &mut Placed| s.shape = Shape::Sphere { r: s.shape.radius() };
            scene.robot.bodies.iter_mut().flat_map(|b| &mut b.shapes).for_each(to_sphere);
            scene.objects.values_mut().flat_map(|o| &mut o.shapes).for_each(to_sphere);
            // World only: links stay as they are, so nothing but the obstacles is inflated.
            let world_only = trial % 3 == 0;
            let mut own = scene.self_padding;
            match trial % 3 {
                0 => {
                    scene.objects.retain(|_, o| o.link.is_none() && o.carries == 0);
                    own = 0.0;
                    scene.set_cross_arm_padding(Some(0.0)).unwrap();
                    scene.set_self_padding(0.0).unwrap();
                }
                1 => {
                    scene.set_world_padding(own).unwrap();
                    scene.set_cross_arm_padding(None).unwrap();
                }
                _ => {
                    scene.objects.retain(|_, o| o.link.is_some());
                    scene.set_world_padding(own + 0.01).unwrap();
                    scene.set_cross_arm_padding(Some(own)).unwrap();
                }
            }
            let mut inflated = scene.clone();
            (inflated.world_padding, inflated.self_padding) = (0.0, 0.0);
            inflated.cross_arm_padding = None;
            let grow =
                |s: &mut Placed, by: f64| s.shape = Shape::Sphere { r: s.shape.radius() + by };
            let bodies = inflated.robot.bodies.iter_mut();
            bodies.flat_map(|b| &mut b.shapes).for_each(|s| grow(s, 0.5 * own));
            for o in inflated.objects.values_mut() {
                let by = scene.world_padding + o.padding - 0.5 * own;
                o.shapes.iter_mut().for_each(|s| grow(s, by));
                o.padding = 0.0;
            }
            inflated.rebuild();
            for (u, v) in inflated.units.iter_mut().zip(&scene.units) {
                assert!(!world_only || u.reaches == v.reaches);
                u.reaches = v.reaches.clone();
            }
            let n = scene.robot.n;
            let compare = |q0: &[f64], q1: &[f64], count: &mut [usize; 3]| {
                let (a, b) = (scene.certify_edge(q0, q1), inflated.certify_edge(q0, q1));
                assert_eq!(a.verdict, b.verdict);
                assert_eq!(a.witness, b.witness);
                if a.verdict != Verdict::Colliding {
                    assert_eq!(a.nodes, b.nodes);
                }
                count[a.verdict as usize] += 1;
            };
            for _ in 0..5 {
                let mut q = || -> Vec<f64> { (0..n).map(|_| rng.uniform(-1.0, 1.0)).collect() };
                let (q0, q1) = (q(), q());
                compare(&q0, &q1, &mut count);
                if scene.value(&q0) <= 0.0 || scene.value(&q1) > 0.0 {
                    continue;
                }
                // Short edges from the padded boundary.
                let at = |s: f64| -> Vec<f64> {
                    q0.iter().zip(&q1).map(|(a, b)| a + s * (b - a)).collect()
                };
                let (mut lo, mut hi) = (0.0, 1.0);
                let clearance = [1e-5, 3e-6, 1e-6, 1e-7][rng.below(4)];
                while hi - lo > 1e-7 {
                    let mid = 0.5 * (lo + hi);
                    if scene.value(&at(mid)) > clearance {
                        lo = mid
                    } else {
                        hi = mid
                    }
                }
                for size in [1e-2, 1e-4, 1e-6] {
                    let q0 = at(lo);
                    let q1: Vec<f64> =
                        q0.iter().map(|x| x + size * rng.uniform(-1.0, 1.0)).collect();
                    compare(&q0, &q1, &mut near);
                }
            }
        }
        assert!(count[0] > 200 && count[1] > 200, "{count:?}");
        assert!(near[0] > 200 && near[1] > 200 && near[2] > 20, "{near:?}");
    }

    #[test]
    fn paddings_are_checked_and_kept() {
        let mut rng = Rng::new(11);
        let mut scene = padded_scene(&mut rng, false);
        let h = scene.add(held_shapes(&mut rng), rng.pose(0.5), 0, 0.01, Some("x".into())).unwrap();
        let version = scene.version;
        for bad in [-1e-9, f64::NAN, f64::INFINITY] {
            assert!(scene.set_world_padding(bad).is_err());
            assert!(scene.set_self_padding(bad).is_err());
            assert!(scene.set_cross_arm_padding(Some(bad)).is_err());
            assert!(scene.set_padding(h, bad).is_err());
            assert!(scene.attach(h, 2, Transform::IDENTITY, 0, Some(bad)).is_err());
            assert!(scene.add(vec![], Transform::IDENTITY, 0, bad, None).is_err());
        }
        assert!(scene.version == version && scene.objects[&h].link.is_none());
        assert_eq!((scene.world_padding(), scene.self_padding()), (0.0, 0.0));
        assert_eq!(scene.cross_arm_padding(), None);
        scene.attach(h, 2, Transform::IDENTITY, 0, None).unwrap();
        assert_eq!(scene.objects[&h].padding, 0.01);
        scene.detach(h, Transform::IDENTITY, 0, Some(0.02)).unwrap();
        assert_eq!(scene.objects[&h].padding, 0.02);
        let cross = |s: &mut Scene, p| s.set_cross_arm_padding(Some(p));
        for set in [Scene::set_world_padding, Scene::set_self_padding, cross] {
            let before = scene.version;
            set(&mut scene, 0.03).unwrap();
            assert!(scene.version > before);
        }
    }
}
