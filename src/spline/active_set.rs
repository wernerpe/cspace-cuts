//! A dual active-set method for the optimizer's quadratic programs, started from its last working set.
//!
//! ```text
//! minimise  x' P x / 2 + q' x   subject to   a_i . x <= b_i
//! ```
//!
//! `x` is the free control points, for which `P` is one small matrix per coordinate, and `t1, t2`, in
//! which the cost is linear. The method needs a strictly convex cost, so the two times get a
//! proximal term `RHO |t - c|^2 / 2`. It is repeated with `c` at its own answer until that does not
//! move, and then the term is gone from the optimality conditions.
//!
//! It keeps multipliers `y >= 0` on a working set `W` of independent rows and the factors of
//! `S = A_W H^-1 A_W'`. With the rows of `W` as equalities the multipliers are `S^-1 (A_W x_0 - b_W)`, `x_0`
//! the minimum without rows. If they are not negative the most violated row enters; if some are, the
//! step to them stops where the first gets to zero, and that row leaves. Any `y >= 0` is a
//! start: a row that is taken away just leaves `W`, and new ones change nothing. The answer is computed
//! from the multipliers, so errors do not build up in it.

use std::collections::{HashMap, HashSet};

/// The weight of the proximal term. The times are only known to rounding over it, which must stay well
/// below the tolerances here.
const RHO: f64 = 1e-5;
/// The proximal term is gone when its gradient is this small; the time's cost has gradient 1.
const STATIONARY: f64 = 1e-9;
/// No row is violated by more than this.
const FEASIBLE: f64 = 1e-9;
/// The rows of the working set hold to this as equalities.
const TIGHT: f64 = 1e-10;
/// A row is dependent on the working set if this little of its norm is left.
const DEPENDENT: f64 = 1e-12;
const MAX_ITERATIONS: usize = 20_000;
const MAX_REPEATS: usize = 200;

/// Rows `a . x <= b`, compressed.
#[derive(Clone, Debug, Default)]
pub struct Rows {
    start: Vec<u32>,
    column: Vec<u32>,
    value: Vec<f64>,
    pub b: Vec<f64>,
}

impl Rows {
    pub fn push(&mut self, entries: &[(usize, f64)], b: f64) {
        if self.start.is_empty() {
            self.start.push(0);
        }
        self.column.extend(entries.iter().map(|e| e.0 as u32));
        self.value.extend(entries.iter().map(|e| e.1));
        self.start.push(self.column.len() as u32);
        self.b.push(b);
    }

    fn len(&self) -> usize {
        self.b.len()
    }

    fn truncate(&mut self, rows: usize) {
        self.start.truncate(rows + 1);
        let entries = self.start.last().map_or(0, |e| *e as usize);
        self.column.truncate(entries);
        self.value.truncate(entries);
        self.b.truncate(rows);
    }

    #[inline]
    fn row(&self, i: usize) -> (&[u32], &[f64]) {
        let range = self.start[i] as usize..self.start[i + 1] as usize;
        (&self.column[range.clone()], &self.value[range])
    }

    #[inline]
    pub fn dot(&self, i: usize, x: &[f64]) -> f64 {
        let (column, value) = self.row(i);
        column.iter().zip(value).map(|(c, v)| v * x[*c as usize]).sum()
    }

    /// The bits of a row, to find it again.
    fn key(&self, i: usize) -> (Vec<u32>, Vec<u64>) {
        let (column, value) = self.row(i);
        (column.to_vec(), value.iter().chain([&self.b[i]]).map(|v| v.to_bits()).collect())
    }
}

/// The cost: `P` is `points` between the free points in every coordinate, `mixed` between them and the
/// two times, and `times` between those.
#[derive(Clone, Debug)]
pub struct Cost {
    pub n: usize,
    pub points: Vec<Vec<f64>>,
    pub mixed: [Vec<f64>; 2],
    pub times: [[f64; 2]; 2],
    pub q: Vec<f64>,
}

/// `(x, y)` with a multiplier for every row, and the iterations it took.
#[derive(Clone, Debug)]
pub struct Answer {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub iterations: usize,
}

/// `L D L' = S` by columns: `lower[j]` is below the diagonal.
#[derive(Clone, Debug, Default)]
struct Factors {
    lower: Vec<Vec<f64>>,
    d: Vec<f64>,
}

#[inline]
fn axpy(a: f64, x: &[f64], y: &mut [f64]) {
    y.iter_mut().zip(x).for_each(|(y, x)| *y += a * x);
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    let ((a8, a), (b8, b)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    let rest: f64 = a.iter().zip(b).map(|(a, b)| a * b).sum();
    let mut sum = [0.0; 8];
    for (a, b) in a8.iter().zip(b8) {
        for i in 0..8 {
            sum[i] += a[i] * b[i];
        }
    }
    rest + sum.iter().sum::<f64>()
}

impl Factors {
    /// `L u = r` in place.
    fn forward(&self, r: &mut [f64]) {
        for (j, column) in self.lower.iter().enumerate() {
            let (head, tail) = r.split_at_mut(j + 1);
            axpy(-head[j], column, tail);
        }
    }

    /// `L' u = r` in place.
    fn backward(&self, r: &mut [f64]) {
        for (j, column) in self.lower.iter().enumerate().rev() {
            let (head, tail) = r.split_at_mut(j + 1);
            head[j] -= dot(column, tail);
        }
    }

    fn solve(&self, r: &mut [f64]) {
        self.forward(r);
        r.iter_mut().zip(&self.d).for_each(|(r, d)| *r /= d);
        self.backward(r);
    }

    /// With the forward solution `u` of the new row and what is left of its square.
    fn push(&mut self, u: &[f64], left: f64) {
        for ((column, u), d) in self.lower.iter_mut().zip(u).zip(&self.d) {
            column.push(u / d);
        }
        self.lower.push(vec![]);
        self.d.push(left);
    }

    fn remove(&mut self, i: usize) {
        for (j, column) in self.lower[..i].iter_mut().enumerate() {
            column.remove(i - j - 1);
        }
        // What was below the row that leaves adds `d w w'` to the rest.
        let (mut w, mut weight) = (self.lower.remove(i), self.d.remove(i));
        for j in i..self.d.len() {
            let p = w[j - i];
            let d = self.d[j] + weight * p * p;
            let share = weight * p / d;
            weight *= self.d[j] / d;
            self.d[j] = d;
            let below = w[j - i + 1..].iter_mut().zip(&mut self.lower[j]);
            below.for_each(|(w, l)| {
                *w -= p * *l;
                *l += share * *w;
            });
        }
    }
}

#[derive(Clone, Debug)]
pub struct ActiveSet {
    cost: Cost,
    /// The inverses of `cost.points`, and of what is left of the times without the points.
    inverse: Vec<Vec<f64>>,
    left: [[f64; 2]; 2],
    /// `P_points^-1 mixed`.
    pulled: [Vec<f64>; 2],
    rows: Rows,
    /// The first rows, which stay.
    fixed: usize,
    /// `a_i H^-1 a_i'`.
    square: Vec<f64>,
    center: [f64; 2],
    working: Vec<usize>,
    y: Vec<f64>,
    factors: Factors,
}

/// The inverse of a small symmetric positive definite matrix; `None` if it is not one.
fn invert(a: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
    let m = a.len();
    let mut factors = Factors::default();
    for i in 0..m {
        let mut u = a[i][..i].to_vec();
        factors.forward(&mut u);
        let left = a[i][i] - u.iter().zip(&factors.d).map(|(u, d)| u * u / d).sum::<f64>();
        if left.is_nan() || left <= 1e-14 * a[i][i] {
            return None;
        }
        factors.push(&u, left);
    }
    let column = |i: usize| {
        let mut e = vec![0.0; m];
        e[i] = 1.0;
        factors.solve(&mut e);
        e
    };
    Some((0..m).map(column).collect())
}

impl ActiveSet {
    /// `None` if the cost is not strictly convex in the points.
    pub fn new(cost: Cost, rows: Rows) -> Option<ActiveSet> {
        let inverse = invert(&cost.points)?;
        let mut out = ActiveSet {
            inverse,
            left: [[0.0; 2]; 2],
            pulled: [vec![], vec![]],
            fixed: rows.len(),
            square: vec![],
            center: [1.0; 2],
            working: vec![],
            y: vec![],
            factors: Factors::default(),
            rows,
            cost,
        };
        out.pulled = out.cost.mixed.clone().map(|m| out.over_points(&m));
        let mut left = out.cost.times;
        for r in 0..2 {
            for s in 0..2 {
                left[r][s] -= dot(&out.cost.mixed[r], &out.pulled[s]);
            }
            left[r][r] += RHO;
        }
        let det = left[0][0] * left[1][1] - left[0][1] * left[1][0];
        if det.is_nan() || det <= 0.0 {
            return None;
        }
        out.left = [[left[1][1] / det, -left[0][1] / det], [-left[1][0] / det, left[0][0] / det]];
        out.measure(0);
        Some(out)
    }

    fn len(&self) -> usize {
        self.cost.points.len() * self.cost.n
    }

    /// `P_points^-1 v`.
    fn over_points(&self, v: &[f64]) -> Vec<f64> {
        let n = self.cost.n;
        let mut out = vec![0.0; v.len()];
        for (out, row) in out.chunks_exact_mut(n).zip(&self.inverse) {
            for (v, w) in v.chunks_exact(n).zip(row) {
                axpy(*w, v, out);
            }
        }
        out
    }

    /// The part of `H^-1 v` that the times cause, added to that of the points.
    fn with_times(
        &self,
        mut points: Vec<f64>,
        time: [f64; 2],
        v: impl Fn(&[f64]) -> f64,
    ) -> Vec<f64> {
        let pull = [0, 1].map(|s| time[s] - v(&self.pulled[s]));
        let t = [0, 1].map(|r| self.left[r][0] * pull[0] + self.left[r][1] * pull[1]);
        for (t, pulled) in t.iter().zip(&self.pulled) {
            if *t != 0.0 {
                axpy(-t, pulled, &mut points);
            }
        }
        points.extend(t);
        points
    }

    /// `H^-1 v`, `H` being `P` with the proximal term.
    fn over(&self, v: &[f64]) -> Vec<f64> {
        let (points, time) = v.split_at(self.len());
        self.with_times(self.over_points(points), [time[0], time[1]], |p| dot(p, points))
    }

    /// `H^-1 a_i`.
    fn over_row(&self, i: usize) -> Vec<f64> {
        let (n, len) = (self.cost.n, self.len());
        let (mut out, mut time) = (vec![0.0; len], [0.0; 2]);
        let (column, value) = self.rows.row(i);
        for (&c, &v) in column.iter().zip(value) {
            let c = c as usize;
            if c >= len {
                time[c - len] += v;
                continue;
            }
            let (point, l) = (c / n, c % n);
            for (row, w) in self.inverse[point].iter().enumerate() {
                out[row * n + l] += w * v;
            }
        }
        let on = |p: &[f64]| {
            let own = column.iter().zip(value).filter(|(c, _)| (**c as usize) < len);
            own.map(|(c, v)| p[*c as usize] * v).sum()
        };
        self.with_times(out, time, on)
    }

    fn measure(&mut self, from: usize) {
        self.square.truncate(from);
        for i in from..self.rows.len() {
            self.square.push(self.square_of(i));
        }
    }

    fn square_of(&self, i: usize) -> f64 {
        let (n, len) = (self.cost.n, self.len());
        let (column, value) = self.rows.row(i);
        let (mut out, mut pull) = (0.0, [0.0; 2]);
        for (&c, &v) in column.iter().zip(value) {
            let c = c as usize;
            if c >= len {
                pull[c - len] += v;
                continue;
            }
            let near = &self.inverse[c / n];
            for (&d, &w) in column.iter().zip(value) {
                let d = d as usize;
                if d < len && d % n == c % n {
                    out += v * w * near[d / n];
                }
            }
            (0..2).for_each(|s| pull[s] -= v * self.pulled[s][c]);
        }
        let time = |r: usize| self.left[r][0] * pull[0] + self.left[r][1] * pull[1];
        out + pull[0] * time(0) + pull[1] * time(1)
    }

    /// Replace the rows after the fixed ones. Those that were there before keep their place in the
    /// working set.
    pub fn set_rows(&mut self, rows: &[(Vec<(usize, f64)>, f64)]) {
        let held: Vec<usize> = self.working.iter().copied().filter(|i| *i >= self.fixed).collect();
        let mut keys: HashMap<_, _> = held.iter().map(|&i| (self.rows.key(i), i)).collect();
        // Most rows can be told apart by their right-hand side.
        let bounds: HashSet<u64> = held.iter().map(|&i| self.rows.b[i].to_bits()).collect();
        self.rows.truncate(self.fixed);
        rows.iter().for_each(|(entries, b)| self.rows.push(entries, *b));
        self.measure(self.fixed);
        let mut moved = HashMap::new();
        if !keys.is_empty() {
            let known = |i: &usize| bounds.contains(&self.rows.b[*i].to_bits());
            for i in (self.fixed..self.rows.len()).filter(known) {
                if let Some(old) = keys.remove(&self.rows.key(i)) {
                    moved.insert(old, i);
                }
            }
        }
        for at in (0..self.working.len()).rev() {
            let old = self.working[at];
            match moved.get(&old) {
                Some(new) => self.working[at] = *new,
                None if old >= self.fixed => self.leave(at),
                None => {}
            }
        }
    }

    fn leave(&mut self, at: usize) {
        self.factors.remove(at);
        self.working.remove(at);
        self.y.remove(at);
    }

    /// Forget the working set.
    pub fn reset(&mut self) {
        (self.working, self.y, self.factors) = (vec![], vec![], Factors::default());
        self.center = [1.0; 2];
    }

    /// `None` if it does not come to an answer that passes [`ActiveSet::is_optimal`]; then the working set
    /// is forgotten.
    pub fn solve(&mut self) -> Option<Answer> {
        let mut iterations = 0;
        let answer = self.repeat(&mut iterations).filter(|a| self.is_optimal(a));
        if answer.is_none() {
            self.reset();
        }
        answer
    }

    fn repeat(&mut self, iterations: &mut usize) -> Option<Answer> {
        for _ in 0..MAX_REPEATS {
            let x = self.near(iterations)?;
            let time = [x[self.len()], x[self.len() + 1]];
            let off = (time[0] - self.center[0]).abs().max((time[1] - self.center[1]).abs());
            self.center = time;
            if RHO * off <= STATIONARY {
                let mut y = vec![0.0; self.rows.len()];
                self.working.iter().zip(&self.y).for_each(|(&i, &v)| y[i] = v);
                return Some(Answer { x, y, iterations: *iterations });
            }
        }
        None
    }

    /// The minimum with the proximal term around `center`.
    fn near(&mut self, iterations: &mut usize) -> Option<Vec<f64>> {
        let len = self.len();
        let mut minus: Vec<f64> = self.cost.q.iter().map(|q| -q).collect();
        minus[len] += RHO * self.center[0];
        minus[len + 1] += RHO * self.center[1];
        let base = self.over(&minus);
        let over: Vec<f64> =
            (0..self.rows.len()).map(|i| self.rows.dot(i, &base) - self.rows.b[i]).collect();
        let root: Vec<f64> = self.square.iter().map(|s| 1.0 / s.sqrt()).collect();
        let mut inside = vec![false; self.rows.len()];
        self.working.iter().for_each(|&i| inside[i] = true);
        let mut watched: Vec<usize> = vec![];
        loop {
            *iterations += 1;
            if *iterations > MAX_ITERATIONS {
                return None;
            }
            let mut target: Vec<f64> = self.working.iter().map(|&i| over[i]).collect();
            self.factors.solve(&mut target);
            if target.iter().any(|t| !t.is_finite()) {
                return None;
            }
            // The first multiplier to get to zero on the way there.
            let stops = self.y.iter().zip(&target).enumerate().filter(|(_, (_, t))| **t < 0.0);
            let first =
                stops.map(|(at, (y, t))| (at, y / (y - t))).min_by(|a, b| a.1.total_cmp(&b.1));
            if let Some((at, share)) = first {
                for (y, t) in self.y.iter_mut().zip(&target) {
                    *y = (*y + share * (t - *y)).max(0.0);
                }
                inside[self.working[at]] = false;
                self.leave(at);
                continue;
            }
            self.y = target;
            let x = self.tighten(&base)?;
            let far = |i: usize| (self.rows.dot(i, &x) - self.rows.b[i], i);
            let worst = |rows: &[usize]| {
                let all = rows.iter().filter(|i| !inside[**i]).map(|&i| far(i));
                let all = all.filter(|(over, _)| *over > FEASIBLE);
                all.map(|(over, i)| (over * root[i], i)).max_by(|a, b| a.0.total_cmp(&b.0))
            };
            // Of the rows that were violated when all were last looked at; if none is, of all.
            let mut enters = worst(&watched);
            if enters.is_none() {
                watched = (0..self.rows.len()).filter(|&i| far(i).0 > FEASIBLE).collect();
                enters = worst(&watched);
            }
            let Some((_, enters)) = enters else { return Some(x) };
            self.enter(enters, &mut inside)?;
        }
    }

    fn at(&self, base: &[f64]) -> Vec<f64> {
        let mut pull = vec![0.0; base.len()];
        for (&i, y) in self.working.iter().zip(&self.y) {
            let (column, value) = self.rows.row(i);
            column.iter().zip(value).for_each(|(c, v)| pull[*c as usize] += y * v);
        }
        let mut x = self.over(&pull);
        x.iter_mut().zip(base).for_each(|(x, b)| *x = b - *x);
        x
    }

    /// The point of the multipliers, these corrected until the working set holds as it should.
    fn tighten(&mut self, base: &[f64]) -> Option<Vec<f64>> {
        for _ in 0..4 {
            let x = self.at(base);
            let mut off: Vec<f64> =
                self.working.iter().map(|&i| self.rows.dot(i, &x) - self.rows.b[i]).collect();
            if off.iter().all(|o| o.abs() <= TIGHT) {
                return Some(x);
            }
            self.factors.solve(&mut off);
            self.y.iter_mut().zip(&off).for_each(|(y, o)| *y = (*y + o).max(0.0));
        }
        // What is left is for the check of the answer to judge.
        let x = self.at(base);
        x.iter().all(|x| x.is_finite()).then_some(x)
    }

    /// Take a violated row in. While it depends on the working set, its multiplier rises and those of
    /// the rows it is made of fall, and the first at zero leaves; if none falls, no point satisfies them.
    fn enter(&mut self, row: usize, inside: &mut [bool]) -> Option<()> {
        let over = self.over_row(row);
        let mut own = 0.0;
        loop {
            let mut u: Vec<f64> = self.working.iter().map(|&i| self.rows.dot(i, &over)).collect();
            self.factors.forward(&mut u);
            let used: f64 = u.iter().zip(&self.factors.d).map(|(u, d)| u * u / d).sum();
            let left = self.square[row] - used;
            if left > DEPENDENT * self.square[row] {
                self.factors.push(&u, left);
                self.working.push(row);
                self.y.push(own);
                inside[row] = true;
                return Some(());
            }
            u.iter_mut().zip(&self.factors.d).for_each(|(u, d)| *u /= d);
            self.factors.backward(&mut u);
            let falls = self.y.iter().zip(&u).enumerate().filter(|(_, (_, u))| **u > 1e-12);
            let first = falls.map(|(at, (y, u))| (at, y / u)).min_by(|a, b| a.1.total_cmp(&b.1));
            let (at, step) = first?;
            self.y.iter_mut().zip(&u).for_each(|(y, u)| *y = (*y - step * u).max(0.0));
            own += step;
            inside[self.working[at]] = false;
            self.leave(at);
        }
    }

    /// The optimality conditions without the proximal term, from the problem's own data.
    pub fn is_optimal(&self, answer: &Answer) -> bool {
        let (n, len, x) = (self.cost.n, self.len(), &answer.x);
        let mut gradient = self.cost.q.clone();
        for (i, row) in self.cost.points.iter().enumerate() {
            for (j, w) in row.iter().enumerate().filter(|(_, w)| **w != 0.0) {
                for l in 0..n {
                    gradient[i * n + l] += w * x[j * n + l];
                }
            }
        }
        for s in 0..2 {
            axpy(x[len + s], &self.cost.mixed[s], &mut gradient[..len]);
            gradient[len + s] += dot(&self.cost.mixed[s], &x[..len])
                + self.cost.times[s][0] * x[len]
                + self.cost.times[s][1] * x[len + 1];
        }
        let mut waste = 0.0;
        for i in 0..self.rows.len() {
            let slack = self.rows.b[i] - self.rows.dot(i, x);
            if slack.is_nan() || slack < -1e-8 || answer.y[i] < 0.0 {
                return false;
            }
            if answer.y[i] > 0.0 {
                waste += answer.y[i] * slack.abs();
                let (column, value) = self.rows.row(i);
                column
                    .iter()
                    .zip(value)
                    .for_each(|(c, v)| gradient[*c as usize] += answer.y[i] * v);
            }
        }
        waste < 1e-8 && gradient.iter().map(|g| g.abs()).sum::<f64>() < 1e-8
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::Rng;

    fn random(rng: &mut Rng, n: usize, m: usize, rows: usize) -> (Cost, Rows, Vec<f64>) {
        let points = (0..m)
            .map(|i| {
                (0..m)
                    .map(|j| match i.abs_diff(j) {
                        0 => 2e-5,
                        1 => -1e-5,
                        _ => 0.0,
                    })
                    .collect()
            })
            .collect();
        let len = n * m;
        let mut small =
            |size: f64| (0..len).map(|_| size * rng.uniform(-1.0, 1.0)).collect::<Vec<f64>>();
        // Small enough for the whole to be convex.
        let (mut q, mixed) = (small(1e-6), [small(1e-7), small(1e-7)]);
        q.extend([0.0, 1.0]);
        let cost = Cost { n, points, mixed, times: [[1e-6, 0.0], [0.0, 1e-6]], q };
        // Rows that a known point satisfies.
        let inside: Vec<f64> = (0..len + 2).map(|_| rng.uniform(-1.0, 1.0)).collect();
        let mut out = Rows::default();
        for i in 0..rows {
            let mut entries: Vec<(usize, f64)> =
                (0..4).map(|_| (rng.below(len), rng.uniform(-1.0, 1.0))).collect();
            entries.sort_by_key(|e| e.0);
            entries.dedup_by_key(|e| e.0);
            entries.extend([(len, -rng.uniform(0.0, 1.0)), (len + 1, -rng.uniform(0.1, 1.0))]);
            let at: f64 = entries.iter().map(|(c, v)| v * inside[*c]).sum();
            // Many pass close by, some twice.
            let b = at + [0.0, 1e-7, rng.uniform(0.0, 1.0)][rng.below(3)];
            out.push(&entries, b);
            if i % 7 == 0 {
                out.push(&entries, b);
            }
        }
        for t in [len, len + 1] {
            out.push(&[(t, -1.0)], 2.0);
        }
        (cost, out, inside)
    }

    fn objective(cost: &Cost, x: &[f64]) -> f64 {
        let (n, len) = (cost.n, cost.points.len() * cost.n);
        let mut out = dot(&cost.q, x);
        for (i, row) in cost.points.iter().enumerate() {
            for (j, w) in row.iter().enumerate() {
                out += 0.5 * w * dot(&x[i * n..(i + 1) * n], &x[j * n..(j + 1) * n]);
            }
        }
        for s in 0..2 {
            out += x[len + s] * dot(&cost.mixed[s], &x[..len]);
            out += 0.5 * cost.times[s][s] * x[len + s] * x[len + s];
        }
        out
    }

    /// The conditions are checked by `is_optimal`; here also that they can fail.
    #[test]
    fn answers_are_optimal() {
        let mut rng = Rng::new(40);
        for trial in 0..150 {
            let (cost, rows, inside) = random(&mut rng, 1 + trial % 4, 5, 60);
            let mut solver = ActiveSet::new(cost.clone(), rows).unwrap();
            let answer = solver.solve().expect("a feasible problem has an answer");
            assert!(objective(&cost, &answer.x) <= objective(&cost, &inside) + 1e-9);
            let mut off = answer.clone();
            off.x[0] += 1e-2;
            assert!(!solver.is_optimal(&off));
            // Again from its own working set, there is nothing to do.
            let again = solver.solve().unwrap();
            assert!(again.iterations <= 5);
            let change = objective(&cost, &again.x) - objective(&cost, &answer.x);
            assert!(change.abs() < 1e-9, "{change}");
        }
    }

    /// Rows added, taken away and put in another order: the answer is that of a new solver.
    #[test]
    fn warm_and_cold_starts_agree() {
        let mut rng = Rng::new(41);
        let (mut warm_work, mut cold_work) = (0, 0);
        for _ in 0..40 {
            let (cost, rows, _) = random(&mut rng, 3, 6, 120);
            let split = |i: usize| {
                let (column, value) = rows.row(i);
                let entries = column.iter().zip(value).map(|(c, v)| (*c as usize, *v)).collect();
                (entries, rows.b[i])
            };
            let mut base = Rows::default();
            let count = rows.len();
            for i in (0..40).chain(count - 2..count) {
                let (entries, b): (Vec<_>, f64) = split(i);
                base.push(&entries, b);
            }
            let mut pool: Vec<usize> = (40..count - 2).collect();
            let mut held: Vec<usize> = vec![];
            let mut warm = ActiveSet::new(cost.clone(), base.clone()).unwrap();
            for step in 0..12 {
                for _ in 0..5 {
                    held.push(pool.remove(rng.below(pool.len())));
                }
                if step % 4 == 3 {
                    held.rotate_left(3);
                    pool.extend(held.drain(..6));
                }
                let extra: Vec<_> = held.iter().map(|&i| split(i)).collect();
                warm.set_rows(&extra);
                let mut cold = ActiveSet::new(cost.clone(), base.clone()).unwrap();
                cold.set_rows(&extra);
                let (a, b) = (warm.solve().unwrap(), cold.solve().unwrap());
                let (ja, jb) = (objective(&cost, &a.x), objective(&cost, &b.x));
                assert!((ja - jb).abs() < 1e-8, "{ja} {jb}");
                warm_work += a.iterations;
                cold_work += b.iterations;
            }
        }
        assert!(2 * warm_work < cold_work, "{warm_work} {cold_work}");
    }

    #[test]
    fn no_answer_to_what_cannot_be_met() {
        let mut rng = Rng::new(42);
        let (cost, mut rows, _) = random(&mut rng, 2, 4, 10);
        rows.push(&[(0, 1.0)], -1.0);
        rows.push(&[(0, -1.0)], -1.0);
        let mut solver = ActiveSet::new(cost, rows).unwrap();
        assert!(solver.solve().is_none() && solver.working.is_empty());
    }
}
