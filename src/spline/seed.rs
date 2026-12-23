//! A spline to start from: along a free polyline, stopping at every vertex, and with a given velocity at
//! its ends.
//!
//! Three equal control points stop the curve, and four consecutive points on a line keep their segment on
//! it, so between stops the curve follows the polyline. An end with a velocity `v` gets a stub before the
//! first stop: `q - h v, q`, then the stop `q + h v` three times. It leaves `q` with velocity `v` and no
//! acceleration, runs straight, and is at rest after two segments, within the acceleration limits
//! once `h >= |v| / a_max`. The goal's is the mirror image.

use super::cuts::certify;
use super::socp::Limits;
use crate::certify::Verdict;
use crate::cutbuilder::{dot, norm, sub};
use crate::oracle::ConstraintOracle;

/// A vertex this close to the chord between its neighbours, relative to the chord, is left out if the
/// chord is free.
const COLLINEAR: f64 = 1e-3;
/// The numbers of segments tried after the one asked for.
const MORE_SEGMENTS: [usize; 4] = [40, 48, 56, 64];
/// The segments between two stops, at least.
const LEAST: usize = 3;

#[derive(Clone, Debug)]
pub struct Seed {
    pub b: Vec<Vec<f64>>,
    pub h: f64,
    /// The stops, and the segments between them.
    pub vertices: Vec<Vec<f64>>,
    pub segments: Vec<usize>,
    /// Where the stub at the start and at the goal ends, if there is one, and whether the curve goes on
    /// from there without coming back to the end of the polyline.
    pub stubs: [Option<Vec<f64>>; 2],
    pub shortcuts: [bool; 2],
}

#[derive(Clone, Debug, PartialEq)]
pub enum SeedError {
    /// A stub collides, or leaves the position limits.
    Stub(String),
    Other(String),
}

/// The distance from `p` to the segment from `a` to `b`.
fn chord_distance(p: &[f64], a: &[f64], b: &[f64]) -> f64 {
    let d = sub(b, a);
    let dd = dot(&d, &d);
    let t = if dd > 0.0 { (dot(&sub(p, a), &d) / dd).clamp(0.0, 1.0) } else { 0.0 };
    let off = p.iter().zip(a).zip(&d).map(|((p, a), d)| p - (a + t * d));
    norm(&off.collect::<Vec<_>>())
}

/// The polyline without the vertices it does not need. An error if an edge is not free.
fn simplify(
    waypoints: &[Vec<f64>],
    free: &impl Fn(&[f64], &[f64]) -> bool,
) -> Result<Vec<Vec<f64>>, SeedError> {
    let mut v = waypoints.to_vec();
    v.dedup();
    if v.len() < 2 {
        return Err(SeedError::Other("the waypoints do not go anywhere".into()));
    }
    loop {
        let before = v.len();
        let mut i = 1;
        while i + 1 < v.len() {
            let (a, p, b) = (&v[i - 1], &v[i], &v[i + 1]);
            if chord_distance(p, a, b) <= COLLINEAR * norm(&sub(b, a)) && free(a, b) {
                v.remove(i);
            } else {
                i += 1;
            }
        }
        if v.len() == before {
            break;
        }
    }
    match v.windows(2).position(|e| !free(&e[0], &e[1])) {
        Some(i) => Err(SeedError::Other(format!("leg {i} of the waypoints is not certified free"))),
        None => Ok(v),
    }
}

/// The time from rest to rest over the displacement `d`.
fn travel_time(d: &[f64], limits: &Limits) -> f64 {
    let each = d.iter().zip(&limits.v_max).zip(&limits.a_max).map(|((d, v), a)| {
        let d = d.abs();
        if d >= v * v / a {
            d / v + v / a
        } else {
            2.0 * (d / a).sqrt()
        }
    });
    each.fold(0.0, f64::max)
}

/// `points` shared out in proportion to `times`, the rest to the largest remainders, the first on a tie.
fn allocate(times: &[f64], points: usize) -> Vec<usize> {
    let total: f64 = times.iter().sum();
    let quota: Vec<f64> = times.iter().map(|t| points as f64 * t / total).collect();
    let mut out: Vec<usize> = quota.iter().map(|q| q.floor() as usize).collect();
    let mut order: Vec<usize> = (0..out.len()).collect();
    let left = |i: usize| quota[i] - quota[i].floor();
    order.sort_by(|&i, &j| left(j).total_cmp(&left(i)));
    let rest = points - out.iter().sum::<usize>();
    order[..rest].iter().for_each(|&i| out[i] += 1);
    out
}

/// The control points that run along the vertices and stop at each, over `segments` segments, and the
/// segments of each leg.
fn stop_and_go(
    vertices: &[Vec<f64>],
    segments: usize,
    limits: &Limits,
) -> (Vec<Vec<f64>>, Vec<usize>) {
    let legs: Vec<Vec<f64>> = vertices.windows(2).map(|w| sub(&w[1], &w[0])).collect();
    let times: Vec<f64> = legs.iter().map(|d| travel_time(d, limits)).collect();
    let inner = allocate(&times, segments - LEAST * legs.len());
    let mut b = vec![vertices[0].clone(); 3];
    for (i, &count) in inner.iter().enumerate() {
        for j in 1..=count {
            let s = j as f64 / (count + 1) as f64;
            b.push(vertices[i].iter().zip(&legs[i]).map(|(a, d)| a + s * d).collect());
        }
        b.extend(vec![vertices[i + 1].clone(); 3]);
    }
    (b, inner.iter().map(|i| i + LEAST).collect())
}

/// The smallest timestep at which a spline is within the velocity and the acceleration limits.
pub fn timestep(b: &[Vec<f64>], limits: &Limits) -> f64 {
    let (mut speed, mut bend) = (0.0f64, 0.0f64);
    for l in 0..b[0].len() {
        for w in b[1..b.len() - 1].windows(2) {
            speed = speed.max((w[1][l] - w[0][l]).abs() / limits.v_max[l]);
        }
        for w in b.windows(3) {
            bend = bend.max((w[0][l] - 2.0 * w[1][l] + w[2][l]).abs() / limits.a_max[l]);
        }
    }
    speed.max(bend.sqrt())
}

/// A free spline along the waypoints with the velocities `v` at its ends, at its smallest timestep.
///
/// It has `segments` segments, or more, up to 64, if they are too few for the legs, or if a stub is
/// blocked that shorter timesteps would keep clear.
pub fn build(
    oracle: &impl ConstraintOracle,
    waypoints: &[Vec<f64>],
    v: &[Vec<f64>; 2],
    limits: &Limits,
    segments: usize,
) -> Result<Seed, SeedError> {
    let inside = |q: &[f64]| {
        let mut all = q.iter().zip(limits.q_min.iter().zip(&limits.q_max));
        all.all(|(q, (min, max))| min <= q && q <= max)
    };
    if let Some(i) = waypoints.iter().position(|q| !inside(q)) {
        return Err(SeedError::Other(format!("waypoint {i} is outside the position limits")));
    }
    if v.iter().any(|v| v.iter().zip(&limits.v_max).any(|(v, max)| v.abs() > *max)) {
        return Err(SeedError::Other("a velocity at an end is above v_max".into()));
    }
    let free = |a: &[f64], b: &[f64]| oracle.certify_edge(a, b).verdict == Verdict::Free;
    let line = simplify(waypoints, &free)?;
    let plan = Plan { line, v, limits, free: &free, inside: &inside };
    // No timestep is shorter than braking takes, so what is blocked then always is.
    plan.unblocked(plan.braking())?;
    let mut failure = None;
    for count in [segments].into_iter().chain(MORE_SEGMENTS.into_iter().filter(|n| *n > segments)) {
        match plan.seed(count) {
            Ok(seed) => {
                let all = certify(oracle, &seed.b);
                return match all.iter().position(|c| c.verdict != Verdict::Free) {
                    Some(k) => Err(SeedError::Other(format!("segment {k} is not certified free"))),
                    None => Ok(seed),
                };
            }
            Err(e) => failure = Some(e),
        }
    }
    Err(failure.expect("at least one number of segments was tried"))
}

struct Plan<'a, F, I> {
    line: Vec<Vec<f64>>,
    v: &'a [Vec<f64>; 2],
    limits: &'a Limits,
    free: &'a F,
    inside: &'a I,
}

impl<F: Fn(&[f64], &[f64]) -> bool, I: Fn(&[f64]) -> bool> Plan<'_, F, I> {
    fn braking(&self) -> f64 {
        let all = self.v.iter().flat_map(|v| v.iter().zip(&self.limits.a_max));
        all.map(|(v, a)| v.abs() / a).fold(0.0, f64::max)
    }

    /// The start or the goal of the polyline.
    fn end(&self, e: usize) -> &Vec<f64> {
        &self.line[if e == 0 { 0 } else { self.line.len() - 1 }]
    }

    /// Where the stub at an end stops at timestep `h`; `None` without a velocity.
    fn stop(&self, e: usize, h: f64) -> Option<Vec<f64>> {
        let step = if e == 0 { h } else { -h };
        let moves = self.v[e].iter().any(|v| *v != 0.0);
        moves.then(|| self.end(e).iter().zip(&self.v[e]).map(|(q, v)| q + step * v).collect())
    }

    fn unblocked(&self, h: f64) -> Result<(), SeedError> {
        for (e, name) in ["start", "goal"].iter().enumerate() {
            let Some(stop) = self.stop(e, h) else { continue };
            let why = if !(self.inside)(&stop) {
                "leaves the position limits"
            } else if !(self.free)(self.end(e), &stop) {
                "is not free"
            } else {
                continue;
            };
            let text = format!("the straight stub at the {name} {why} at a timestep of {h:.4}");
            return Err(SeedError::Stub(text));
        }
        Ok(())
    }

    /// The vertices from stop to stop, and which stubs go on without coming back.
    fn route(&self, h: f64) -> (Vec<Vec<f64>>, [bool; 2]) {
        let stops = [self.stop(0, h), self.stop(1, h)];
        let inner = &self.line[1..self.line.len() - 1];
        for short in [[true, true], [true, false], [false, true], [false, false]] {
            // Without a stub there is nothing to come back from.
            if (0..2).any(|e| stops[e].is_none() && !short[e]) {
                continue;
            }
            let leave = |e: usize| {
                let end = self.end(e).clone();
                match &stops[e] {
                    None => vec![end],
                    Some(stop) if short[e] => vec![stop.clone()],
                    Some(stop) => vec![stop.clone(), end],
                }
            };
            let mut path = leave(0);
            path.extend(inner.iter().cloned());
            path.extend(leave(1).into_iter().rev());
            let last = path.len() - 1;
            let new = [(0, 0, 1), (1, last - 1, last)];
            let open = |&(e, i, j): &(usize, usize, usize)| {
                stops[e].is_none() || !short[e] || (self.free)(&path[i], &path[j])
            };
            let open = last > 0 && new.iter().all(open);
            path.dedup();
            if open && path.len() > 1 {
                return (path, [0, 1].map(|e| stops[e].is_some() && short[e]));
            }
        }
        unreachable!("the way back along a stub is always open")
    }

    /// The seed with `count` segments. The stubs grow with the timestep, and the timestep the rest needs
    /// changes with where they stop, so it is raised until it is enough.
    fn seed(&self, count: usize) -> Result<Seed, SeedError> {
        let stubs = (0..2).filter(|&e| self.stop(e, 0.0).is_some()).count();
        let mut h = self.braking();
        for _ in 0..500 {
            self.unblocked(h)?;
            let (vertices, shortcuts) = self.route(h);
            let room = count.saturating_sub(2 * stubs);
            if room < LEAST * (vertices.len() - 1) {
                let legs = vertices.len() - 1;
                let text =
                    format!("{count} segments are too few for {legs} legs and {stubs} stubs");
                return Err(SeedError::Other(text));
            }
            let (middle, segments) = stop_and_go(&vertices, room, self.limits);
            let need = timestep(&middle, self.limits);
            if need > h {
                // Close to the fixed point, step past it.
                h = if need - h < 1e-12 * need { need * (1.0 + 1e-9) } else { need };
                continue;
            }
            let stubs = [self.stop(0, h), self.stop(1, h)];
            let mut b = vec![];
            if stubs[0].is_some() {
                b.push(self.end(0).iter().zip(&self.v[0]).map(|(q, v)| q - h * v).collect());
                b.push(self.end(0).clone());
            }
            b.extend(middle);
            if stubs[1].is_some() {
                b.push(self.end(1).clone());
                b.push(self.end(1).iter().zip(&self.v[1]).map(|(q, v)| q + h * v).collect());
            }
            return Ok(Seed { b, h, vertices, segments, stubs, shortcuts });
        }
        Err(SeedError::Other("the timestep of the seed does not settle".into()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cutbuilder::tests::Balls;
    use crate::spline::curve::{bezier, point};
    use crate::testing::Rng;

    fn limits() -> Limits {
        let all = |x: f64| vec![x; 2];
        Limits { q_min: all(-2.0), q_max: all(2.0), v_max: all(1.5), a_max: all(4.0) }
    }

    fn balls(balls: Vec<(Vec<f64>, f64)>) -> Balls {
        Balls { n: 2, dims: 2, balls, gradient: true }
    }

    fn nothing() -> Balls {
        balls(vec![(vec![9.0, 9.0], 0.1)])
    }

    const REST: [[f64; 2]; 2] = [[0.0; 2]; 2];

    fn velocities(v: [[f64; 2]; 2]) -> [Vec<f64>; 2] {
        v.map(|v| v.to_vec())
    }

    #[test]
    fn at_rest_it_stops_at_every_vertex() {
        let line = [[-1.0, 0.0], [-1.0, 0.0], [-1.0, 1.0], [0.0, 1.0001], [1.0, 1.0], [1.0, 0.0]];
        let line = line.map(|p| p.to_vec());
        let s = build(&nothing(), &line, &velocities(REST), &limits(), 32).unwrap();
        // The repeated vertex and the one on the way are left out.
        assert_eq!((s.vertices.len(), s.b.len()), (4, 35));
        assert_eq!(s.segments.iter().sum::<usize>(), 32);
        assert_eq!(s.h, timestep(&s.b, &limits()));
        assert!(s.b[..3].iter().all(|b| *b == line[0]) && s.b[32..].iter().all(|b| *b == line[5]));
        let few = build(&nothing(), &line, &velocities(REST), &limits(), 6).unwrap();
        assert_eq!(few.b.len(), 43, "three legs need nine segments");
    }

    /// Velocity at the ends, no acceleration, straight stubs without overshoot, the limits met.
    #[test]
    fn stubs_leave_and_arrive_with_the_velocities() {
        let mut rng = Rng::new(30);
        let line = [[-1.0, 0.0], [-1.0, 1.0], [1.0, 1.0], [1.0, 0.0]].map(|p| p.to_vec());
        let (mut back, mut made) = (0, 0);
        for trial in 0..400 {
            let mut v = velocities(REST);
            for (e, v) in v.iter_mut().enumerate() {
                if trial % 4 != e + 1 {
                    v.iter_mut().for_each(|v| *v = rng.uniform(-1.5, 1.5));
                }
            }
            // Something in the way of the shortcut at the start, and at times of the stub.
            let oracle = balls(vec![(vec![-0.75, 0.55], if trial % 2 == 0 { 0.02 } else { 0.2 })]);
            let s = match build(&oracle, &line, &v, &limits(), 32) {
                Ok(s) => s,
                Err(SeedError::Stub(_)) => continue,
                Err(e) => panic!("{e:?}"),
            };
            made += 1;
            let (n, h, last) = (s.b.len() - 3, s.h, s.b.len() - 1);
            assert!(timestep(&s.b, &limits()) <= h * (1.0 + 1e-12));
            for (e, j) in [0, last - 2].into_iter().enumerate() {
                let q = [&line[0], &line[3]][e];
                for l in 0..2 {
                    let (a, b, c) = (s.b[j][l], s.b[j + 1][l], s.b[j + 2][l]);
                    assert!(((a + 4.0 * b + c) / 6.0 - q[l]).abs() < 1e-15);
                    assert!(((c - a) / (2.0 * h) - v[e][l]).abs() < 1e-14);
                    assert!((a - 2.0 * b + c).abs() < 1e-15);
                }
                if let Some(stop) = &s.stubs[e] {
                    let k = if e == 0 { 0 } else { n - 1 };
                    let q = bezier(&s.b, k);
                    let along = |p: &Vec<f64>| {
                        let d = sub(stop, [&line[0], &line[3]][e]);
                        let p = sub(p, [&line[0], &line[3]][e]);
                        assert!((p[0] * d[1] - p[1] * d[0]).abs() < 1e-15, "straight");
                        dot(&p, &d) / dot(&d, &d)
                    };
                    let mut at: Vec<f64> = q.iter().map(along).collect();
                    if e == 1 {
                        at.reverse();
                    }
                    let want = [0.0, 1.0 / 3.0, 2.0 / 3.0, 5.0 / 6.0];
                    assert!(at.iter().zip(want).all(|(a, w)| (a - w).abs() < 1e-12), "{at:?}");
                    let rest =
                        point(&s.b, if e == 0 { 1 } else { n - 2 }, if e == 0 { 1.0 } else { 0.0 });
                    assert!(norm(&sub(&rest, stop)) < 1e-14);
                    back += usize::from(!s.shortcuts[e]);
                }
            }
        }
        assert!(made > 250 && back > 10, "{made} {back}");
    }

    #[test]
    fn a_blocked_stub_is_reported_or_shortened() {
        let line = [[-1.0, 0.0], [1.0, 0.0], [1.0, 1.0]].map(|p| p.to_vec());
        let up = velocities([[0.0, 1.0], [0.0, 0.0]]);
        // Braking takes 0.25, and as much of the way.
        let wall = |y: f64| balls(vec![(vec![-1.0, y + 0.1], 0.1)]);
        let near = build(&wall(0.2), &line, &up, &limits(), 32);
        assert!(matches!(near, Err(SeedError::Stub(_))), "{near:?}");
        let short = velocities([[0.0, 0.4], [0.0, 0.0]]);
        let alone = build(&nothing(), &line, &short, &limits(), 16).unwrap();
        let reach = 0.4 * alone.h;
        let s = build(&wall(0.9 * reach), &line, &short, &limits(), 16).unwrap();
        assert!(s.b.len() > alone.b.len() && s.h < alone.h);
        let out = velocities([[-1.5, 0.0], [0.0, 0.0]]);
        let edge = Limits { q_min: vec![-1.1, -2.0], ..limits() };
        assert!(matches!(build(&nothing(), &line, &out, &edge, 32), Err(SeedError::Stub(_))));
        let fast = velocities([[2.0, 0.0], [0.0, 0.0]]);
        assert!(matches!(build(&nothing(), &line, &fast, &limits(), 32), Err(SeedError::Other(_))));
    }
}
