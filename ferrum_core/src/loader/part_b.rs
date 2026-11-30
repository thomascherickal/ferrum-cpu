use super::*;

impl QPrec {
    pub(super) fn name(self) -> &'static str {
        match self {
            QPrec::F32 => "f32",
            QPrec::Int8 => "int8",
            QPrec::Int4 => "int4",
        }
    }
    /// GGML type for a matrix whose GGML rows hold `ne0` values.
    pub(super) fn ggml_type(self, ne0: usize) -> u32 {
        match self {
            QPrec::Int8 if q8_0_eligible(ne0) => GGML_Q8_0,
            QPrec::Int4 if q8_0_eligible(ne0) => GGML_Q4_0,
            _ => GGML_F32,
        }
    }
}

pub(super) fn bad(msg: String) -> InferError {
    InferError::Format(msg)
}
