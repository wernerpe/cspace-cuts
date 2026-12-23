//! Minimum-time planning on C2 uniform cubic B-splines.
//!
//! A curve of `N` segments of equal duration has the control points `B_0 .. B_{N+2}`; segment `k` is
//! the cubic Bezier with control points [`curve::bezier`] of `B_k .. B_{k+3}`. It rests at both
//! ends, which fixes `B_0, B_1` and `B_{N+1}, B_{N+2}` by the other points ([`socp`]).

pub mod curve;
pub mod cuts;
pub mod socp;
pub mod solve;
