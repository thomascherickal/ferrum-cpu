//! Repository invariant: no `unsafe` code in any Ferrum crate.
//!
//! The scanner blanks out comments and string/char literals first, so docs such
//! as "no `unsafe`" and strings mentioning it are not flagged.

use std::path::Path;

mod support;
use support::*;

mod part_a;
mod part_b;
