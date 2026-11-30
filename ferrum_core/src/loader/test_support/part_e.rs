use super::*;

pub(in super::super) fn bpe_parts(
    embed: usize,
    hidden: usize,
    tie: bool,
) -> (Sequential, Normalizer, ModelMetadata) {
    let (layers, meta) = bpe_layers(embed, hidden, tie);
    (seq(layers), empty_norm(), meta)
}

pub(in super::super) fn ids_input(n: usize, vocab: usize) -> Tensor {
    Tensor::matrix(
        1,
        n,
        (0..n).map(|i| ((i * 37 + 5) % vocab) as f32).collect(),
    )
    .unwrap()
}
