//! What happens to the cuts when a candidate is accepted.

/// A cut whose smallest slack at the new incumbent is at most this is dropped.
const DROP_SLACK: f64 = 1e-4;

/// Drop, whole, every cut the new incumbent rests on, `slack` being the smallest of a cut's rows
/// there; the others stay as they are, and hold with room. Returns how many were dropped.
pub fn on_accept<C>(cuts: &mut Vec<C>, slack: impl Fn(&C) -> f64) -> usize {
    let before = cuts.len();
    cuts.retain(|c| slack(c) > DROP_SLACK);
    before - cuts.len()
}
