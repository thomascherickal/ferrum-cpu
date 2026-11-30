use super::*;

pub(super) const CORPUS: &str = "the cat sat on the mat. the dog sat on the log. ";

pub(super) fn config(vocab_size: usize) -> TransformerConfig {
    TransformerConfig {
        context_len: 16,
        embed_dim: 16,
        num_heads: 2,
        num_blocks: 2,
        hidden_dim: 32,
        epochs: 3,
        vocab_size,
        ..TransformerConfig::default()
    }
}

pub(super) fn train(vocab_size: usize) -> GenerativeSLM {
    let corpus = CORPUS.repeat(20);
    GenerativeSLM::train_transformer_config(
        &corpus,
        &config(vocab_size),
        &mut Rng::new(3),
        |_, _| {},
    )
    .unwrap()
}

pub(super) static BYTES_F32: OnceLock<Vec<u8>> = OnceLock::new();

pub(super) static BYTES_INT8: OnceLock<Vec<u8>> = OnceLock::new();

pub(super) static BYTES_CHAR: OnceLock<Vec<u8>> = OnceLock::new();

/// A tiny BPE model, f32 or int8, as the library and as bytes.
pub fn trained(quantized: bool) -> (GenerativeSLM, Vec<u8>) {
    let cell = if quantized { &BYTES_INT8 } else { &BYTES_F32 };
    let bytes = cell
        .get_or_init(|| {
            let m = train(280);
            if quantized {
                m.to_bytes_quantized().unwrap()
            } else {
                m.to_bytes().unwrap()
            }
        })
        .clone();
    (GenerativeSLM::from_bytes(&bytes).unwrap(), bytes)
}

/// A tiny character-level model (`vocab_size == 0`), f32.
pub fn trained_char() -> (GenerativeSLM, Vec<u8>) {
    let bytes = BYTES_CHAR
        .get_or_init(|| train(0).to_bytes().unwrap())
        .clone();
    (GenerativeSLM::from_bytes(&bytes).unwrap(), bytes)
}
