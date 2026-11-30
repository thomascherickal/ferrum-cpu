//! End-to-end: build a tiny llama GGUF, export it via the library at several
//! quant levels, and confirm every output re-opens and re-loads as a runnable
//! model. Mirrors what the `export-gguf` CLI does internally.

use ferrum_core::{Gguf, GgufBuilder, GgufQuant, MetaValue};

mod support;
use support::*;

mod part_a;
