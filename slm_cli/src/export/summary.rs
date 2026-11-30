//! The per-type tensor summary printed after an export.

use ferrum_core::Gguf;

/// Re-open the written file and print how many tensors of each type it holds. This both shows
/// what was emitted (block-alignment fallbacks appear as F16 counts) and proves the output re-opens.
pub(super) fn print_tensor_summary(out_path: &str) -> Result<(), Box<dyn std::error::Error>> {
    let gout = crate::util::fmt_err(Gguf::open(out_path), "written file failed to re-open")?;
    let mut counts: std::collections::BTreeMap<u32, usize> = std::collections::BTreeMap::new();
    for t in &gout.tensors {
        *counts.entry(t.ggml_type).or_default() += 1;
    }
    let summary: Vec<String> = counts
        .iter()
        .map(|(ty, n)| format!("{n}× {}", ggml_type_name(*ty)))
        .collect();
    println!("  tensors: {}", summary.join(", "));
    Ok(())
}

/// Human name for the GGML tensor-type ids the exporter can emit.
pub(crate) fn ggml_type_name(t: u32) -> String {
    match t {
        0 => "F32".into(),
        1 => "F16".into(),
        2 => "Q4_0".into(),
        3 => "Q4_1".into(),
        6 => "Q5_0".into(),
        7 => "Q5_1".into(),
        8 => "Q8_0".into(),
        9 => "Q8_1".into(),
        12 => "Q4_K".into(),
        13 => "Q5_K".into(),
        14 => "Q6_K".into(),
        other => format!("type{other}"),
    }
}
