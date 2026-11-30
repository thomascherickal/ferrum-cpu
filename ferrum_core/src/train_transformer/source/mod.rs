//! Where training windows come from: a slice of ids in memory, or a [`TokenFile`] streamed from
//! disk. The epoch code asks only for `len()` and for one window at a time, so both sources
//! draw the same RNG sequence and cut the same windows (bit-identical training).

use crate::error::Result;
use crate::token_file::TokenFile;

#[cfg(test)]
mod tests;

mod part_a;

pub(crate) use part_a::*;
