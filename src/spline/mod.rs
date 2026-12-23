//! Minimum-time planning on C2 uniform cubic B-splines.
//!
//! A curve of `N` segments of equal duration has the control points `B_0 .. B_{N+2}`; segment `k` is
//! the cubic Bezier with control points [`curve::bezier`] of `B_k .. B_{k+3}`. What it does at its
//! ends fixes the first and the last few of them ([`boundary`]).

pub mod active_set;
pub mod boundary;
pub mod curve;
pub mod cuts;
pub mod optimizer;
pub mod seed;
pub mod socp;
pub mod solve;
pub mod tangent;
