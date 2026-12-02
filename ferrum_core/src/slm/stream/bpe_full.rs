//! BPE generation by full forward passes (models without transformer blocks).
use crate::error::Result;
use crate::rng::Rng;
use crate::slm::sampling::{sample_with_params, SamplingParams};
use crate::slm::GenerativeSLM;
use crate::tokenizer::ByteBpeTokenizer;

impl GenerativeSLM {
    /// Fallback of `generate_bpe_stream` (no transformer blocks): full forward over the last
    /// `context_len` tokens, left-padded with token 0 when too short.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn generate_bpe_full(
        &self,
        tok: &ByteBpeTokenizer,
        seed: &str,
        ids: Vec<usize>,
        num_chars: usize,
        params: &SamplingParams,
        stop: Option<&str>,
        rng: &mut Rng,
        on_text: &mut dyn FnMut(&str),
        eos: Option<usize>,
        max_steps: usize,
    ) -> Result<String> {
        let context_len = self.meta.input_dim;
        // ponytail: re-decodes the whole stream every step (O(n²)); this family
        // is tiny and legacy. Port the incremental decode above if it matters.
        let mut ids = ids;
        let seed_chars = seed.chars().count();
        let target_chars = seed_chars.saturating_add(num_chars);
        let mut emitted_cont = 0usize;
        let mut budget = num_chars;
        let mut flush = |full: &str, budget: usize, on_text: &mut dyn FnMut(&str)| {
            let avail = full.chars().count().saturating_sub(seed_chars).min(budget);
            if avail > emitted_cont {
                let delta: String = full
                    .chars()
                    .skip(seed_chars + emitted_cont)
                    .take(avail - emitted_cont)
                    .collect();
                on_text(&delta);
                emitted_cont = avail;
            }
        };
        let (mut steps, mut cancelled) = (0, false);
        while tok.decode(&ids).chars().count() < target_chars && steps < max_steps {
            if params.is_cancelled() {
                cancelled = true;
                break;
            }
            let mut ctx: Vec<f32> = Vec::with_capacity(context_len);
            if ids.len() < context_len {
                ctx.resize(context_len - ids.len(), 0.0);
                ctx.extend(ids.iter().map(|&t| t as f32));
            } else {
                ctx.extend(ids[ids.len() - context_len..].iter().map(|&t| t as f32));
            }
            let logits: Vec<f32> = self.last_row_logits(ctx, context_len)?;
            let recent = &ids[ids.len().saturating_sub(context_len)..];
            let next = sample_with_params(&logits, params, recent, rng);
            if Some(next) == eos {
                break; // end of document
            }
            ids.push(next);
            steps += 1;
            let full = tok.decode(&ids);
            if let Some(s) = stop {
                let cont: String = full.chars().skip(seed_chars).collect();
                if let Some(b) = cont.find(s) {
                    budget = cont[..b + s.len()].chars().count().min(num_chars);
                    break;
                }
            }
            flush(&full, budget, on_text);
        }
        let full = tok.decode(&ids);
        if !cancelled {
            flush(&full, budget, on_text);
        }
        // A cancelled run returns exactly what was streamed.
        let keep = if cancelled { emitted_cont } else { budget };
        Ok(full.chars().take(seed_chars + keep).collect())
    }
}
