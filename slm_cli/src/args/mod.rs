//! Flag tables and the strict `positional --flag value` parser shared by every subcommand.

use ferrum_core::TransformerConfig;

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;
mod part_c;
mod part_d;
mod part_e;

pub(crate) use part_a::*;
pub(crate) use part_b::*;
pub(crate) use part_c::*;
pub(crate) use part_e::*;
