use super::*;

pub fn synth_llama() -> Vec<u8> {
    let (vocab, dim, n_heads, n_layers, ffn) = (10usize, 8usize, 2usize, 2usize, 16usize);
    let qd = n_heads * (dim / n_heads);
    let mut w = Writer {
        infos: Vec::new(),
        data: Vec::new(),
        count: 0,
        seed: 0x1234_5678,
    };
    w.add_rand("token_embd.weight", &[dim, vocab]);
    for i in 0..n_layers {
        let p = format!("blk.{i}");
        w.add_ones(&format!("{p}.attn_norm.weight"), dim);
        for t in ["attn_q", "attn_k", "attn_v"] {
            w.add_rand(&format!("{p}.{t}.weight"), &[dim, qd]);
        }
        w.add_rand(&format!("{p}.attn_output.weight"), &[qd, dim]);
        w.add_ones(&format!("{p}.ffn_norm.weight"), dim);
        w.add_rand(&format!("{p}.ffn_gate.weight"), &[dim, ffn]);
        w.add_rand(&format!("{p}.ffn_up.weight"), &[dim, ffn]);
        w.add_rand(&format!("{p}.ffn_down.weight"), &[ffn, dim]);
    }
    w.add_ones("output_norm.weight", dim);
    w.add_rand("output.weight", &[dim, vocab]);

    let toks = ["h", "i", " ", "a", "b", "c", "d", "e", "f", "g"];
    let mut meta = Vec::new();
    kv_str(&mut meta, "general.architecture", "llama");
    kv_u32(&mut meta, "llama.embedding_length", dim as u32);
    kv_u32(&mut meta, "llama.block_count", n_layers as u32);
    kv_u32(&mut meta, "llama.attention.head_count", n_heads as u32);
    kv_u32(&mut meta, "llama.attention.head_count_kv", n_heads as u32);
    kv_u32(&mut meta, "llama.feed_forward_length", ffn as u32);
    kv_u32(&mut meta, "llama.context_length", 32);
    kv_f32(&mut meta, "llama.attention.layer_norm_rms_epsilon", 1e-5);
    kv_f32(&mut meta, "llama.rope.freq_base", 10000.0);
    kv_str(&mut meta, "tokenizer.ggml.model", "gpt2");
    kv_strs(&mut meta, "tokenizer.ggml.tokens", &toks);
    kv_strs(&mut meta, "tokenizer.ggml.merges", &[]);
    kv_u32(&mut meta, "tokenizer.ggml.bos_token_id", 0);
    kv_u32(&mut meta, "tokenizer.ggml.eos_token_id", 9);
    let n_meta = 14u64;

    let mut bytes = Vec::new();
    pu32(&mut bytes, MAGIC);
    pu32(&mut bytes, 3);
    pu64(&mut bytes, w.count as u64);
    pu64(&mut bytes, n_meta);
    bytes.extend_from_slice(&meta);
    bytes.extend_from_slice(&w.infos);
    let pad = bytes.len().div_ceil(32) * 32 - bytes.len();
    bytes.extend(std::iter::repeat_n(0u8, pad));
    bytes.extend_from_slice(&w.data);
    bytes
}
