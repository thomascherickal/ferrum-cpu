//! KV-cached incremental BPE decoding over a rolling window.
use super::window::advance_window;
use crate::error::Result;
use crate::rng::Rng;
use crate::slm::cached::CachedTransformer;
use crate::slm::generate::drain_utf8;
use crate::slm::sampling::{sample_with_params, SamplingParams};
use crate::slm::GenerativeSLM;
use crate::tokenizer::ByteBpeTokenizer;

impl GenerativeSLM {
    /// Fast path of `generate_bpe_stream`: KV-cached incremental decoding over a rolling window.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn generate_bpe_cached(
        &self,
        tok: &ByteBpeTokenizer,
        seed: &str,
        ids: &[usize],
        num_chars: usize,
        params: &SamplingParams,
        stop: Option<&str>,
        rng: &mut Rng,
        on_text: &mut dyn FnMut(&str),
        mut cached: CachedTransformer,
        eos: Option<usize>,
        max_steps: usize,
    ) -> Result<String> {
        let cap = cached.capacity().max(1);
        let mut window: Vec<usize> = if ids.is_empty() {
            vec![eos.unwrap_or(0)]
        } else {
            ids[ids.len().saturating_sub(cap)..].to_vec()
        };
        let mut dist = cached.prime(&window)?;
        let stop_len = stop.map_or(0, str::len);
        let mut cont = String::new(); // decoded continuation (complete chars)
        let mut cont_chars = 0usize;
        let mut pending: Vec<u8> = Vec::new(); // incomplete trailing UTF-8
                                               // Continuation chars (and their bytes) already streamed.
        let (mut emitted, mut emitted_bytes) = (0usize, 0usize);
        // The continuation-char budget: `num_chars`, tightened to the stop
        // position when one is hit.
        let mut budget = num_chars;
        let mut steps = 0;
        while cont_chars < num_chars && steps < max_steps {
            if params.is_cancelled() {
                // Return what was streamed: a half character in `pending` is dropped.
                pending.clear();
                break;
            }
            let logits: Vec<f32> = dist.iter().map(|&p| p.max(1e-12).ln()).collect();
            let next = sample_with_params(&logits, params, &window, rng);
            if Some(next) == eos {
                break; // end of document
            }
            steps += 1;
            let before = cont.len();
            pending.extend_from_slice(tok.token_bytes(next).unwrap_or(&[]));
            drain_utf8(&mut pending, &mut cont);
            cont_chars += cont[before..].chars().count();
            if let Some(s) = stop {
                // Only the tail can contain a newly completed stop string.
                let from = (0..=before.saturating_sub(stop_len))
                    .rev()
                    .find(|&i| cont.is_char_boundary(i))
                    .unwrap_or(0);
                if let Some(i) = cont[from..].find(s) {
                    budget = cont[..from + i + s.len()].chars().count().min(num_chars);
                    break;
                }
            }
            let avail = cont_chars.min(budget);
            if avail > emitted {
                let delta: String = cont[emitted_bytes..]
                    .chars()
                    .take(avail - emitted)
                    .collect();
                on_text(&delta);
                emitted = avail;
                emitted_bytes += delta.len();
            }
            dist = advance_window(&mut cached, &mut window, next, cap)?;
        }
        if !pending.is_empty() {
            cont.push_str(&String::from_utf8_lossy(&pending));
        }
        let tail: String = cont[emitted_bytes..]
            .chars()
            .take(budget.saturating_sub(emitted))
            .collect();
        if !tail.is_empty() {
            on_text(&tail);
        }

        Ok(seed.chars().chain(cont.chars().take(budget)).collect())
    }
}
