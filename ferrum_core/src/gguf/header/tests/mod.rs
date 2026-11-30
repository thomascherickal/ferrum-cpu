use super::read_fully;
use super::{bounded, check_extents, is_truncation, parse_header, patch_tensor_offset};

use crate::gguf::format::{
    type_nbytes, GGML_F16, GGML_F32, GGML_Q8_0, GGUF_MAGIC, VT_ARRAY, VT_U8,
};

use crate::gguf::test_support::{
    extents_err, n_tensor_file, parse_and_open, put_str, put_u32, put_u64, synth_llama, ti,
};

use crate::gguf::{Gguf, TensorInfo};

/// Yields `Interrupted` once, then short reads, then either EOF or an error.
struct Flaky {
    step: usize,
    fail_at_end: bool,
}

impl std::io::Read for Flaky {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.step += 1;
        match self.step {
            1 => Err(std::io::ErrorKind::Interrupted.into()),
            2 => {
                buf[0] = 7;
                Ok(1)
            }
            _ if self.fail_at_end => Err(std::io::Error::other("disk on fire")),
            _ => Ok(0),
        }
    }
}

mod part_a;
mod part_b;
mod part_c;
mod part_d;
