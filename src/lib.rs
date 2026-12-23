//! Continuous collision checking, signed distance with configuration-space gradients, and
//! cutting planes, for a fixed robot in a scene whose objects change between plans.

pub mod certify;
pub mod cutbuilder;
pub mod geometry;
pub mod kinematics;
pub mod model;
pub mod oracle;
#[cfg(feature = "python")]
mod py;
#[cfg(feature = "python")]
mod py_spline;
pub mod scene;
pub mod spline;
#[cfg(test)]
mod testing;
