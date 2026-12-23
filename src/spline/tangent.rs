//! The time ladder `t1^k <= t_k` by linear rows.
//!
//! `t1^k` is convex for `t1 >= 0`, so it lies above its tangents, and `k s^(k-1) t1 - t_k <= (k - 1) s^k`
//! holds on the whole ladder for every `s >= 0`. With tangents at a few `s` the ladder is relaxed. Where
//! an answer is below it, the tangent at its own `t1` cuts that answer off, and as Newton's method does,
//! a few of them close the gap. None is ever wrong, so none is taken away.

#[derive(Clone, Debug)]
pub struct Tangents {
    power: i32,
    at: Vec<f64>,
}

impl Tangents {
    /// `count` tangents spread evenly from `from` to `to`.
    pub fn new(power: i32, count: usize, [from, to]: [f64; 2]) -> Tangents {
        let step = (to - from) / (count - 1) as f64;
        Tangents { power, at: (0..count).map(|i| from + step * i as f64).collect() }
    }

    /// How far `t_k` is below `t1^k`, relative; 0 if it is not.
    pub fn gap(&self, t1: f64, tk: f64) -> f64 {
        let over = t1.max(0.0).powi(self.power) - tk;
        if over <= 0.0 {
            0.0
        } else {
            over / tk.max(f64::MIN_POSITIVE)
        }
    }

    pub fn add(&mut self, t1: f64) {
        self.at.push(t1);
    }

    /// Every tangent as `(coefficient of t1, of t_k, right-hand side)`.
    pub fn rows(&self) -> impl Iterator<Item = [f64; 3]> + '_ {
        let k = f64::from(self.power);
        self.at.iter().map(move |s| {
            let slope = k * s.powi(self.power - 1);
            [slope, -1.0, (k - 1.0) * s.powi(self.power)]
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tangents_hold_and_close_the_gap() {
        for power in 2..=5 {
            let mut tangents = Tangents::new(power, 6, [0.1, 2.0]);
            assert_eq!(tangents.rows().count(), 6);
            for i in 0..300 {
                let t = 0.01 * f64::from(i);
                for [a, b, c] in tangents.rows() {
                    assert!(a * t + b * t.powi(power) <= c + 1e-12);
                }
            }
            // The least `t_k` for a given `t1` between two of them; each step cuts the last off.
            let t1 = 0.73;
            let least = |tangents: &Tangents| {
                tangents.rows().map(|[a, _, c]| a * t1 - c).fold(0.0, f64::max)
            };
            let first = tangents.gap(t1, least(&tangents));
            assert!(first > 1e-3);
            tangents.add(t1);
            assert!(tangents.gap(t1, least(&tangents)) < 1e-12);
            // With `t1` free, minimising `t_k - t1` ends at the tangent point of slope 1.
            let mut solves = 0;
            loop {
                let grid = (0..200_000).map(|i| 1e-5 * f64::from(i));
                let value =
                    |t: f64| tangents.rows().map(|[a, _, c]| a * t - c).fold(0.0, f64::max) - t;
                let best = grid.min_by(|x, y| value(*x).total_cmp(&value(*y))).unwrap();
                if tangents.gap(best, value(best) + best) < 1e-5 {
                    let want = (1.0 / f64::from(power)).powf(1.0 / f64::from(power - 1));
                    assert!((best - want).abs() < 1e-2);
                    break;
                }
                tangents.add(best);
                solves += 1;
                assert!(solves < 12);
            }
        }
    }
}
