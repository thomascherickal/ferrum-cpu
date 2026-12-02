//! Metadata carried over from the source GGUF, and the refreshed file-type hint.
use crate::gguf::{Gguf, MetaValue};
use crate::gguf_write::builder::GgufBuilder;
use crate::gguf_write::quant::GgufQuant;

/// Copy the source metadata (step 1 of `llama_gguf_bytes`).
pub(super) fn copy_metadata(b: &mut GgufBuilder, source: &Gguf) {
    // 1. Metadata: copy every source key verbatim, except the file-type hints we
    //    refresh to match the new target, and `general.alignment`: the builder
    //    always lays out tensor data at `DEFAULT_ALIGNMENT` (32), so carrying a
    //    source alignment (e.g. 64) forward would leave the output metadata
    //    claiming an alignment the data isn't actually packed at, and the
    //    reader would then compute every tensor offset from the wrong value
    //    (silent corruption). Dropping the key makes the reader fall back to
    //    the same default the builder used.
    for (k, v) in &source.metadata {
        if k == "general.file_type"
            || k == "general.quantization_version"
            || k == "general.alignment"
        {
            continue;
        }
        b.meta(k, v.clone());
    }
}

/// Stamp `general.file_type` and `general.quantization_version` (step 3).
pub(super) fn stamp_file_type(b: &mut GgufBuilder, quant: GgufQuant) {
    // 3. File-type hint, decided from what was *actually* emitted: if every
    //    matrix fell back (no tensor of the requested type exists), stamping
    //    the requested ftype would mislead external tools — stamp the
    //    fallback's instead.
    let used_requested = b.tensors.iter().any(|t| t.ggml_type == quant.ggml_type());
    let effective = if used_requested {
        quant
    } else {
        GgufQuant::F16
    };
    b.meta("general.file_type", MetaValue::U32(effective.file_type()));
    b.meta("general.quantization_version", MetaValue::U32(2));
}
