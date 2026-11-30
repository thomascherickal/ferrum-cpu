use super::{
    dequant_q2_k, dequant_q3_k, dequant_q4_1, dequant_q4_k, dequant_q5, dequant_q5_k, dequant_q6_k,
    dequant_q8_1, f16_to_f32, get_scale_min_k4,
};

use crate::gguf::format::{
    type_nbytes, GGML_Q2_K, GGML_Q3_K, GGML_Q4_K, GGML_Q5_0, GGML_Q5_1, GGML_Q5_K, GGML_Q6_K,
    Q2_K_BLOCK, Q3_K_BLOCK, Q4_K_BLOCK, Q5_K_BLOCK, Q6_K_BLOCK, QK, QK_K,
};

use crate::gguf::test_support::f32_to_f16;

/// 12-byte packed scales that decode (via get_scale_min_k4) to d = 2, m = 0
/// for all 8 sub-blocks.
const K_SCALES_D2_M0: [u8; 12] = [2, 2, 2, 2, 0, 0, 0, 0, 2, 2, 2, 2];

mod part_a;
mod part_b;
mod part_c;
