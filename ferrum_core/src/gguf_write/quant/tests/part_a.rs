use super::*;

#[test]
fn size_label_table() {
    let cases: &[(u64, Option<&str>)] = &[
        (0, None),
        (1, Some("1")),
        (999, Some("999")),
        (1_000, Some("1K")),
        (1_049, Some("1K")),
        (1_050, Some("1.1K")),
        (9_949, Some("9.9K")),
        (9_950, Some("10K")),
        (507_552, Some("508K")),
        (999_499, Some("999K")),
        (999_500, Some("1M")),
        (1_000_000, Some("1M")),
        (1_500_000, Some("1.5M")),
        (124_439_808, Some("124M")),
        (999_999_999, Some("1B")),
        (1_000_000_000, Some("1B")),
        (1_540_000_000, Some("1.5B")),
        (8_030_000_000, Some("8B")),
        (70_550_000_000, Some("71B")),
        (999_500_000_000, Some("1T")),
        (1_000_000_000_000, Some("1T")),
        // No unit above T: the number just grows.
        (2_000_000_000_000_000, Some("2000T")),
    ];
    for &(n, want) in cases {
        assert_eq!(size_label(n).as_deref(), want, "{n}");
    }
}

#[test]
fn gguf_quant_parses_and_maps_types() {
    use crate::gguf::{GGML_F16, GGML_F32, GGML_Q4_0, GGML_Q4_K, GGML_Q6_K, GGML_Q8_0};
    assert_eq!(GgufQuant::from_str("f32").unwrap().ggml_type(), GGML_F32);
    assert_eq!(GgufQuant::from_str("f16").unwrap().ggml_type(), GGML_F16);
    assert_eq!(GgufQuant::from_str("q8_0").unwrap().ggml_type(), GGML_Q8_0);
    assert_eq!(GgufQuant::from_str("q4_0").unwrap().ggml_type(), GGML_Q4_0);
    assert_eq!(GgufQuant::from_str("q4_k").unwrap().ggml_type(), GGML_Q4_K);
    assert_eq!(GgufQuant::from_str("q6_k").unwrap().ggml_type(), GGML_Q6_K);
    assert!(GgufQuant::from_str("q4_k").unwrap().is_kquant());
    assert!(!GgufQuant::from_str("q8_0").unwrap().is_kquant());
    assert!(GgufQuant::from_str("bogus").is_none());
}

#[test]
fn plan_tensor_type_applies_policy() {
    use crate::gguf::{GGML_F16, GGML_F32, GGML_Q4_K, GGML_Q8_0};
    // 1-D tensors (norms/biases) are always F32.
    assert_eq!(
        plan_tensor_type(false, 8, GgufQuant::Q4K),
        (GGML_F32, false)
    );
    // 2-D, divisible by 256 → k-quant target.
    assert_eq!(
        plan_tensor_type(true, 256, GgufQuant::Q4K),
        (GGML_Q4_K, false)
    );
    // 2-D, NOT divisible by 256 → k-quant falls back to F16.
    assert_eq!(
        plan_tensor_type(true, 100, GgufQuant::Q4K),
        (GGML_F16, true)
    );
    // 2-D, divisible by 32 → legacy target.
    assert_eq!(
        plan_tensor_type(true, 64, GgufQuant::Q8_0),
        (GGML_Q8_0, false)
    );
    // 2-D, NOT divisible by 32 → legacy falls back to F16.
    assert_eq!(
        plan_tensor_type(true, 20, GgufQuant::Q8_0),
        (GGML_F16, true)
    );
    // F16/F32 targets have no divisibility requirement.
    assert_eq!(
        plan_tensor_type(true, 20, GgufQuant::F16),
        (GGML_F16, false)
    );
}

// When every matrix falls back to F16 (tiny dims), the file-type hint must
// say F16, not the k-quant that was requested but never used.
#[test]
fn file_type_reflects_total_fallback() {
    let g0 = Gguf::parse(tiny_llama_gguf_bytes()).unwrap();
    let model = g0.load_llama_prec(None).unwrap();
    let out = llama_gguf_bytes(&model, &g0, GgufQuant::Q4K).unwrap();
    let g1 = Gguf::parse(out).unwrap();
    assert_eq!(
        g1.meta("general.file_type").and_then(|v| v.as_usize()),
        Some(1), // MOSTLY_F16
    );
}
