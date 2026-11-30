//! Command-line parsing and the serve loop behind `ferrum-serve`.

use crate::{bind, Limits};
use ferrum_core::QKind;
use std::future::Future;
use std::str::FromStr;

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;
mod part_c;

pub use part_a::*;
pub use part_b::*;
pub use part_c::*;
