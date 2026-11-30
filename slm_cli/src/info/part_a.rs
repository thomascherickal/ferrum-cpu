use super::*;

/// The quantization of an imported file: the ggml type holding most of its weights.
pub(super) fn dominant_quant(g: &Gguf) -> &'static str {
    let mut by_type = std::collections::BTreeMap::<u32, usize>::new();
    for t in &g.tensors {
        let n = by_type.entry(t.ggml_type).or_default();
        *n = n.saturating_add(t.num_elements());
    }
    match by_type.into_iter().max_by_key(|&(_, n)| n).map(|(t, _)| t) {
        Some(0) => "f32",
        Some(1) => "f16",
        Some(2) => "q4_0",
        Some(3) => "q4_1",
        Some(6) => "q5_0",
        Some(7) => "q5_1",
        Some(8) => "q8_0",
        Some(9) => "q8_1",
        Some(10) => "q2_k",
        Some(11) => "q3_k",
        Some(12) => "q4_k",
        Some(13) => "q5_k",
        Some(14) => "q6_k",
        Some(30) => "bf16",
        Some(_) => "other",
        None => "unknown",
    }
}

/// An imported (llama/qwen-style) GGUF, read from its header only.
pub(super) fn info_imported(path: &str, g: &Gguf, arch: &str, bytes: u64) {
    let n = |k: &str| g.meta(&format!("{arch}.{k}")).and_then(MetaValue::as_usize);
    let show = |v: Option<usize>| v.map_or("?".to_string(), |v| v.to_string());
    let params = g
        .tensors
        .iter()
        .fold(0usize, |a, t| a.saturating_add(t.num_elements()));
    let vocab = g
        .tensor("token_embd.weight")
        .filter(|t| t.dims.len() == 2)
        .map(|t| t.dims[1] as usize)
        .or_else(|| n("vocab_size"));
    let heads = n("attention.head_count");
    println!("Model     : {path}  ({bytes} bytes)");
    println!(
        "Format    : GGUF v{} ({arch}, {})",
        g.version,
        dominant_quant(g)
    );
    println!("Params    : {params}");
    println!("Layers    : {}", show(n("block_count")));
    println!("Dim       : {}", show(n("embedding_length")));
    println!(
        "Heads     : {} ({} KV)",
        show(heads),
        show(n("attention.head_count_kv").or(heads))
    );
    println!("Vocab     : {}", show(vocab));
    println!("Context   : {}", show(n("context_length")));
    match GgufTokenizer::from_gguf(g) {
        Ok(t) => println!("Tokenizer : {:?} ({} tokens)", t.model(), t.vocab_size()),
        Err(_) => println!("Tokenizer : none in file (use run-gguf --ids)"),
    }
    if matches!(arch, "llama" | "qwen2") {
        println!("Run it    : train_transformer run-gguf {path} \"<prompt>\"");
    } else {
        println!("Note      : architecture '{arch}' is not runnable (llama / qwen2 only)");
    }
}
