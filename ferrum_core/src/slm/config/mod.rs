//! Training hyperparameters and validation-split controls.

use crate::slm::scoring::Evaluation;
use crate::stop::StopCondition;

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;

pub use part_a::*;
pub use part_b::*;
