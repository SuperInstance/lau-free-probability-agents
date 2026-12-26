//! # lau-free-probability-agents
//!
//! Voiculescu's free probability theory applied to agent systems.
//!
//! In classical probability, independent random variables have product distributions.
//! In free probability, "free" random matrices have their own multiplication rule —
//! the free convolution. This is the mathematics of large random matrices, which is
//! exactly what fleet belief matrices become.
//!
//! # Core Concepts
//!
//! - **Free convolution**: R-transform (additive) and S-transform (multiplicative)
//! - **Semicircle law**: The "free Gaussian" — eigenvalue distribution of large random symmetric matrices
//! - **Marchenko-Pastur law**: Eigenvalue distribution of sample covariance (agent belief covariance)
//! - **Free cumulants**: Non-crossing partitions, Catalan numbers
//! - **Free entropy**: Voiculescu's entropy for non-commutative random variables
//! - **Asymptotic freeness**: Two independent fleet subsystems become free as fleet size → ∞

// `!(x > 0.0)` is deliberate: it also rejects NaN. Index loops mirror the formulas.
#![allow(clippy::neg_cmp_op_on_partial_ord, clippy::needless_range_loop)]
#![cfg_attr(
    test,
    allow(clippy::manual_range_contains, clippy::unused_enumerate_index)
)]

pub mod asymptotic_freeness;
pub mod cumulants;
pub mod fleet;
pub mod free_convolution;
pub mod free_entropy;
pub mod marchenko_pastur;
pub mod r_transform;
pub mod s_transform;
pub mod semicircle;

pub use asymptotic_freeness::AsymptoticFreeness;
/// Re-export core types
pub use cumulants::{Catalan, FreeCumulants, NonCrossingPartitions};
pub use fleet::FleetBelief;
pub use free_convolution::FreeConvolution;
pub use free_entropy::FreeEntropy;
pub use marchenko_pastur::MarchenkoPasturLaw;
pub use r_transform::RTransform;
pub use s_transform::STransform;
pub use semicircle::SemicircleLaw;

#[doc = include_str!("../README.md")]
#[cfg(doctest)]
pub struct ReadmeDoctests;
