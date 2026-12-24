use super::*;

/// Record which loader is running (read back by the parent when the child aborts).
pub(crate) fn stage(name: &str) {
    if let Ok(log) = std::env::var("FERRUM_FUZZ_LOG") {
        let _ = std::fs::write(format!("{log}.stage"), name);
    }
}

/// Run every loader on `bytes`; an `Err` is the expected outcome, a panic is a bug.
pub(crate) fn exercise(bytes: &[u8], flck_base: &dyn Fn() -> LlamaTrainer) {
    stage("parse+import");
    let _ = Gguf::parse(bytes.to_vec()).map(|g| {
        if let Ok(t) = GgufTokenizer::from_gguf(&g) {
            stage("tokenizer-use");
            let ids = t.encode("Hello, wörld! 123  <|endoftext|>\n");
            let _ = t.decode(&ids);
            let _ = t.decode(&[0, 1, usize::MAX, 99_999]);
            let _ = t.token_id("h");
        }
        stage("load_llama");
        if let Ok(m) = g.load_llama_prec(None) {
            stage("llama-use");
            let p = ferrum_core::SamplingParams::with_temperature(0.0);
            let _ = m.generate(&[1, 2], 3, &p, &[], &mut Rng::new(1));
            let _ = m.forward_tokens(&[0, 1, 2]);
        }
        let _ = g.load_llama_prec(Some(QKind::Int4));
        for t in g.tensors.clone() {
            let _ = g.dequantize(&t);
        }
    });
    stage("from_bytes");
    let _ = from_bytes(bytes);
    stage("from_gguf");
    let _ = from_gguf(bytes);
    stage("slm::from_bytes");
    let _ = GenerativeSLM::from_bytes(bytes);
    stage("load_checkpoint");
    let _ = TransformerNet::load_checkpoint(bytes);
    stage("tokenizer");
    let _ = ByteBpeTokenizer::from_gguf_bytes(bytes);
    stage("flck");
    let _ = flck_base().load_checkpoint_into(bytes);
    stage("token_file");
    let tf_path = std::env::temp_dir().join(format!("ferrum_fuzz_tf_{}.gguf", std::process::id()));
    if std::fs::write(&tf_path, bytes).is_ok() {
        if let Ok(mut tf) = TokenFile::open(tf_path.to_str().unwrap()) {
            let mut buf = Vec::new();
            let _ = tf.read_window(0, tf.len().min(8), &mut buf);
        }
        let _ = std::fs::remove_file(&tf_path);
    }
    // Model-in-the-middle: a model that did load must not panic when used.
    stage("use-model");
    if let Ok(m) = GenerativeSLM::from_bytes(bytes) {
        stage("use:score");
        let _ = m.score("the cat", " sat");
        stage("use:rolling");
        let _ = m.score_rolling("the cat sat on the mat");
        let mut rng = Rng::new(1);
        let p = ferrum_core::SamplingParams::with_temperature(0.0);
        stage("use:generate_tokens");
        let _ = m.generate_tokens("the", 4, &[], &p, &mut rng);
        stage("use:generate");
        let _ = m.generate("the", 4, 0.0, &mut rng);
    }
}
