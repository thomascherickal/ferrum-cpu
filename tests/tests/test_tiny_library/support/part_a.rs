use super::*;

/// About 1.8 KB of text over an 18-word vocabulary, from a fixed LCG.
pub(in super::super) fn corpus() -> String {
    let words: Vec<&str> =
        "the cat dog sat ran on a mat log hill and then it saw big small red old"
            .split(' ')
            .collect();
    let mut state = 99u64;
    let mut next = move |n: usize| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) as usize % n
    };
    (0..16)
        .map(|_| {
            let body: Vec<&str> = (0..8 + next(7)).map(|_| words[next(words.len())]).collect();
            format!("{}. ", body.join(" "))
        })
        .collect()
}

pub(in super::super) fn cfg(epochs: usize) -> TransformerConfig {
    TransformerConfig {
        context_len: 16,
        embed_dim: 16,
        num_heads: 2,
        num_blocks: 2,
        hidden_dim: 32,
        epochs,
        vocab_size: 280,
        batch_size: 16,
        ..TransformerConfig::default()
    }
}

pub(in super::super) fn train(c: &TransformerConfig, seed: u64) -> GenerativeSLM {
    GenerativeSLM::train_transformer_config(&corpus(), c, &mut Rng::new(seed), |_, _| {}).unwrap()
}

pub(in super::super) fn greedy() -> SamplingParams {
    SamplingParams {
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        repetition_penalty: 1.0,
        ..SamplingParams::default()
    }
}

/// A unique temp dir, removed on drop (also when an assertion panics).
pub(in super::super) struct Tmp(pub(in super::super) PathBuf);

impl Tmp {
    pub(in super::super) fn new(tag: &str) -> Tmp {
        let d = std::env::temp_dir().join(format!("ferrum_tiny_lib_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        Tmp(d)
    }

    pub(in super::super) fn s(&self, name: &str) -> String {
        self.0.join(name).to_str().unwrap().to_string()
    }
}

impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Everything observable about a model on a fixed prompt, for exact comparison.
pub(in super::super) fn fingerprint(m: &GenerativeSLM) -> (String, String, u64, u64, usize) {
    let g = m
        .generate_tokens("the cat", 25, &[], &greedy(), &mut Rng::new(0))
        .unwrap();
    let sampled = SamplingParams {
        temperature: 0.9,
        top_k: 8,
        ..greedy()
    };
    let s = m
        .generate_tokens("the cat", 25, &[], &sampled, &mut Rng::new(5))
        .unwrap();
    let c = m.score("the cat sat on", " the mat.").unwrap();
    let r = m.score_rolling(&corpus()[..300]).unwrap();
    (
        g.text,
        s.text,
        c.logprob.to_bits(),
        r.logprob.to_bits(),
        r.n_tokens,
    )
}
