/// Statistical functions
pub mod stats;

/// Smoothing functions
pub mod smoothing;

mod error;
/// Error type for `quant-mathema`.
pub use error::Error;

/// Transformation functions
pub mod transforms;

/// Information theory functions.
pub mod info_theory;

/// Utility functions
mod util;
