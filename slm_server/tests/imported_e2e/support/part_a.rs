use super::*;

pub(in super::super) const DEV: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../.ferrum-dev");

/// A GGUF in the temp dir, removed on drop.
pub(in super::super) struct File(pub(in super::super) PathBuf);

impl File {
    pub(in super::super) fn new(tag: &str, bytes: &[u8]) -> File {
        let p = std::env::temp_dir().join(format!(
            "ferrum-serve-imported-{}-{tag}.gguf",
            std::process::id()
        ));
        std::fs::write(&p, bytes).unwrap();
        File(p)
    }
}

impl Drop for File {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// The library side: the model and tokenizer exactly as the server loads them.
pub(in super::super) struct Reference {
    pub(in super::super) model: LlamaModel,
    pub(in super::super) tok: GgufTokenizer,
}

impl Reference {
    pub(in super::super) fn new(path: &Path, prec: Option<QKind>) -> Reference {
        let g = Gguf::open(path.to_str().unwrap()).unwrap();
        Reference {
            tok: GgufTokenizer::from_gguf(&g).unwrap(),
            model: g.load_llama_prec(prec).unwrap(),
        }
    }

    /// Generation as documented: `prefix_bos` + the prompt, cut from the left (BOS kept) to
    /// leave room for `max` tokens; EOS stops and is dropped.
    pub(in super::super) fn generate(
        &self,
        prompt: &str,
        max: usize,
        params: &SamplingParams,
        seed: u64,
    ) -> Value {
        let mut ids: Vec<usize> = self.tok.prefix_bos().into_iter().collect();
        let n_bos = ids.len();
        ids.extend(self.tok.encode(prompt));
        let ctx = self.model.cfg.context_len;
        let budget = if max >= ctx {
            ctx - 1
        } else {
            (ctx - max).clamp(1, ctx - 1)
        };
        let keep = budget.saturating_sub(n_bos).max(1);
        if ids.len() > n_bos + keep {
            ids.drain(n_bos..ids.len() - keep);
        }
        let eos: Vec<usize> = self.tok.eos().into_iter().collect();
        let mut out = self
            .model
            .generate(&ids, max, params, &eos, &mut Rng::new(seed))
            .unwrap();
        if out.last().is_some_and(|t| eos.contains(t)) {
            out.pop();
        }
        json!({"text": self.tok.decode(&out), "n_tokens": out.len()})
    }

    /// Scoring as documented: `prefix_bos()` (as for generation) + the text.
    pub(in super::super) fn ids(&self, text: &str) -> Vec<usize> {
        let mut ids: Vec<usize> = self.tok.prefix_bos().into_iter().collect();
        ids.extend(self.tok.encode(text));
        ids
    }

    pub(in super::super) fn rolling(&self, text: &str) -> Value {
        let ids = self.ids(text);
        let (s, _) = self
            .model
            .score_from(&ids, 1, self.model.cfg.context_len)
            .unwrap();
        json!({"logprob": s.logprob, "n_tokens": s.n_tokens})
    }

    pub(in super::super) fn loglikelihood(&self, context: &str, continuation: &str) -> Value {
        let ids = self.ids(&format!("{context}{continuation}"));
        let from = self.ids(context).len();
        let (s, greedy) = self
            .model
            .score_from(&ids, from, self.model.cfg.context_len)
            .unwrap();
        json!({"logprob": s.logprob, "n_tokens": s.n_tokens, "greedy": greedy})
    }
}
