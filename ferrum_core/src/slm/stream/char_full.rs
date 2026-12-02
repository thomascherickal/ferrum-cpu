//! Char-level generation by full forward passes (token-ID models without blocks).
use super::window::trace_logits;
use crate::error::Result;
use crate::rng::Rng;
use crate::slm::corpus::{char_to_hex, hex_to_char};
use crate::slm::sampling::{sample_with_params, SamplingParams};
use crate::slm::GenerativeSLM;

impl GenerativeSLM {
    /// Full-forward char-level loop of `generate_stream_core`: each step runs
    /// the model over the last `context_len` characters, left-padded with 0.
    pub(super) fn generate_char_full_stream(
        &self,
        seed: &str,
        num_chars: usize,
        params: &SamplingParams,
        stop: Option<&str>,
        rng: &mut Rng,
        on_text: &mut dyn FnMut(&str),
    ) -> Result<String> {
        let context_len = self.meta.input_dim;
        let mut generated = seed.to_string();
        let seed_bytes = seed.len();

        let hex_to_idx = self.class_index();
        let char_idx = |ch: char| -> usize {
            hex_to_idx
                .get(char_to_hex(ch).as_str())
                .copied()
                .unwrap_or(0)
        };

        for step in 0..num_chars {
            let current_len = generated.chars().count();
            if current_len == 0 || params.is_cancelled() {
                break; // nothing to condition on, or cancelled
            }
            // Short seeds are left-padded with token 0 (as the BPE path does).
            let pad = context_len.saturating_sub(current_len);
            let context_chars: Vec<char> = generated
                .chars()
                .skip(current_len.saturating_sub(context_len))
                .collect();

            vprintln!(
                "[slm::generate] Step {}: context=\"{}\"",
                step,
                context_chars.iter().collect::<String>()
            );

            // Token-ID input → [T, vocab] probabilities; keep the last row.
            let next_dist: Vec<f32> = {
                let ids: Vec<f32> = std::iter::repeat_n(0.0, pad)
                    .chain(context_chars.iter().map(|&ch| char_idx(ch) as f32))
                    .collect();
                self.last_row_logits(ids, context_len)?
            };

            trace_logits(step, &next_dist);

            // Sample with the full decoding controls; the repetition penalty
            // sees the tokens currently in the context window.
            let recent: Vec<usize> = context_chars.iter().map(|&ch| char_idx(ch)).collect();
            let next_idx = sample_with_params(&next_dist, params, &recent, rng);

            // Decode prediction
            let predicted_hex = &self.meta.class_names[next_idx];
            let next_char = hex_to_char(predicted_hex);

            vprintln!(
                "[slm::generate] Step {}: sampled idx={}, hex=\"{}\", char='{}'",
                step,
                next_idx,
                predicted_hex,
                next_char
            );

            generated.push(next_char);
            // Stop early at a natural boundary (I3): the newest char may have
            // completed the stop string in the continuation.
            let hit_stop = stop.is_some_and(|s| generated[seed_bytes..].ends_with(s));
            // Stream exactly the new character (never the seed).
            let mut buf = [0u8; 4];
            on_text(next_char.encode_utf8(&mut buf));
            if hit_stop {
                break;
            }
        }

        vprintln!("[slm::generate] Generated {} total chars", generated.len());
        Ok(generated)
    }
}
