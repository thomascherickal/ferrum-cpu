//! Fused softmax cross-entropy loss and its gradient.
//!
//! The gradient of cross-entropy(softmax(z)) w.r.t. z is simply (p - onehot(t))
//! divided by batch size. This clean form is why we fuse the two operations.

mod cross_entropy;
mod mse;

pub(crate) use cross_entropy::clamp_prob;
pub use cross_entropy::softmax_cross_entropy;
pub use mse::mse;

#[cfg(test)]
mod mse_tests;
#[cfg(test)]
mod nan_tests;
#[cfg(test)]
mod tests;
