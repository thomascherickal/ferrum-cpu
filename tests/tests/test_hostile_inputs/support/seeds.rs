use super::*;

pub(crate) fn tiny_cfg(vocab: usize) -> TransformerConfig {
    TransformerConfig {
        context_len: 8,
        embed_dim: 16,
        num_heads: 2,
        num_blocks: 1,
        hidden_dim: 32,
        epochs: 1,
        vocab_size: vocab,
        ..TransformerConfig::default()
    }
}

pub(crate) fn train(vocab: usize) -> GenerativeSLM {
    let corpus = "the cat sat on the mat. the dog sat on the log. ".repeat(20);
    GenerativeSLM::train_transformer_config(&corpus, &tiny_cfg(vocab), &mut Rng::new(3), |_, _| {})
        .unwrap()
}

/// Every seed file the fuzzer mutates, by name.
pub(crate) fn seeds() -> Vec<(&'static str, Vec<u8>)> {
    let bpe = train(270);
    let chr = train(0);
    let llama = synth::synth_llama();
    let model = Gguf::parse(llama.clone())
        .unwrap()
        .load_llama_prec(None)
        .unwrap();
    let flck = LlamaTrainer::new(model)
        .unwrap()
        .save_checkpoint(&Rng::new(1));
    let net = TransformerNet::new(270, 8, 16, 2, 32, 1, &mut Rng::new(1)).unwrap();
    let tok = ByteBpeTokenizer::train(&"the cat sat on the mat. ".repeat(20), 280).unwrap();
    vec![
        ("gpt2-f32", bpe.to_bytes().unwrap()),
        ("gpt2-int8", bpe.to_bytes_quantized().unwrap()),
        ("gpt2-int4", bpe.to_bytes_quantized_int4().unwrap()),
        ("generic-char", chr.to_bytes().unwrap()),
        ("llama", llama),
        ("fckp", net.save_checkpoint(&Rng::new(1))),
        ("flck", flck),
        ("tokenizer", tok.to_gguf_bytes()),
    ]
}
