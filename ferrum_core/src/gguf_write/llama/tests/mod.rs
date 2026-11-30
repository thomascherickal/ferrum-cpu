use super::llama_gguf_bytes;
use crate::gguf::{Gguf, MetaValue};
use crate::gguf_write::quant::GgufQuant;

use crate::gguf_write::test_support::{
    build_tiny_llama, det_fill, tiny_llama_gguf_bytes, tiny_llama_gguf_bytes_ex,
};

/// D1: fine-tune 2 epochs, then `export-gguf --resume` (apply the checkpoint,
/// write, reload) must be the exact model `run-gguf --resume` runs, with and
/// without real q/k/v biases in the source (the trainer must not train a bias
/// the source file cannot carry).
fn finetune_export_equals_resume(with_bias: bool, tied: bool) {
    use crate::llm_train::{apply_checkpoint_weights, LlamaTrainer};
    use crate::rng::Rng;

    let mut g0 = Gguf::parse(tiny_llama_gguf_bytes_ex(with_bias)).unwrap();
    if tied {
        // A tied-embedding source (like SmolLM2): no `output.weight`.
        g0.tensors.retain(|t| t.name != "output.weight");
    }
    let mut tr = LlamaTrainer::new(g0.load_llama_prec(None).unwrap()).unwrap();
    tr.set_lr(0.02);
    let tokens: Vec<usize> = (0..100).map(|i| (i * 7) % 32).collect();
    let mut rng = Rng::new(5);
    for _ in 0..2 {
        tr.finetune_epoch(&tokens, 8, 8, &mut rng).unwrap();
    }
    let ckpt = tr.save_checkpoint(&rng);

    let base = g0.load_llama_prec(None).unwrap();
    let mut resumed = g0.load_llama_prec(None).unwrap();
    apply_checkpoint_weights(&mut resumed, ckpt).unwrap();
    let out = llama_gguf_bytes(&resumed, &g0, GgufQuant::F32).unwrap();
    let exported = Gguf::parse(out).unwrap().load_llama_prec(None).unwrap();

    let toks = [1usize, 5, 2, 7, 3];
    let want = resumed.forward_tokens(&toks).unwrap().data;
    assert!(
        want == exported.forward_tokens(&toks).unwrap().data,
        "exported logits differ from base + --resume"
    );
    assert!(want != base.forward_tokens(&toks).unwrap().data, "trained");
    // A tied export stays tied: no `output.weight` is invented.
    let re = Gguf::parse(llama_gguf_bytes(&resumed, &g0, GgufQuant::F32).unwrap()).unwrap();
    assert_eq!(re.tensor("output.weight").is_none(), tied);
}

mod part_a;
mod part_b;
mod part_c;
mod part_d;
