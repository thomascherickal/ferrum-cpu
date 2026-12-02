//! KV-cached char-level generation.
use super::window::advance_window;
use crate::error::Result;
use crate::rng::Rng;
use crate::slm::cached::CachedTransformer;
use crate::slm::corpus::{char_to_hex, hex_to_char};
use crate::slm::sampling::{sample_with_params, SamplingParams};
use crate::slm::GenerativeSLM;
use crate::verbose;

impl GenerativeSLM {
    /// KV-cached char-level generation for genuine transformer models (I1).
    ///
    /// Maintains a rolling window of the most recent ≤ `context_len` token IDs
    /// in a per-block [`KvCache`] and samples one character per step. While the
    /// window is below capacity each step is a single O(context) cached `feed`.
    /// When it overflows, the cache is re-primed from the newest half window
    /// (learned absolute positions rule out sliding the cache by one), so the
    /// cost is one re-prime per `context_len / 2` characters: linear in the
    /// number of generated characters. Output within the first `context_len`
    /// characters matches the old full-forward path bit for bit; past that the
    /// model sees a half-window of history right after each re-prime.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn generate_char_cached_stream(
        &self,
        seed: &str,
        num_chars: usize,
        params: &SamplingParams,
        stop: Option<&str>,
        rng: &mut Rng,
        on_text: &mut dyn FnMut(&str),
        mut cached: CachedTransformer,
    ) -> Result<String> {
        let mut generated = seed.to_string();
        let seed_bytes = seed.len();
        let cap = cached.capacity().max(1);

        // O(1) class lookup (see `generate_stream_core`): built once, reused for
        // every seed and generated character.
        let hex_to_idx = self.class_index();
        let char_idx = |ch: char| -> usize {
            hex_to_idx
                .get(char_to_hex(ch).as_str())
                .copied()
                .unwrap_or(0)
        };

        // The window holds the token IDs currently represented in the cache.
        let mut window: Vec<usize> = seed.chars().map(char_idx).collect();
        // A seed shorter than the context window primes a partial window
        // (positions 0..len), exactly like the BPE cached path. An empty seed
        // is conditioned on token 0 (`bos_id`), as in `generate_tokens`.
        if num_chars == 0 {
            return Ok(generated);
        }
        if window.is_empty() {
            window.push(0);
        }
        // Prime with the most recent `cap` tokens (positions 0..cap-1).
        if window.len() > cap {
            window.drain(..window.len() - cap);
        }
        let mut dist = cached.prime(&window)?;

        for step in 0..num_chars {
            if params.is_cancelled() {
                break;
            }
            // The model ends in Softmax; convert probabilities back to log-space
            // so temperature scaling behaves exactly as on the full-forward path.
            let logits: Vec<f32> = dist.iter().map(|&p| p.max(1e-12).ln()).collect();
            if verbose::is_verbose() {
                let (lmin, lmax, lmean) = verbose::stats(&logits);
                vprintln!("[slm::generate_cached] Step {}: logits stats: min={:.4}, max={:.4}, mean={:.4}",
                    step, lmin, lmax, lmean);
            }
            // Repetition penalty sees the tokens currently in the cache window.
            let next_idx = sample_with_params(&logits, params, &window, rng);
            let next_char = hex_to_char(&self.meta.class_names[next_idx]);
            generated.push(next_char);
            let hit_stop = stop.is_some_and(|s| generated[seed_bytes..].ends_with(s));
            let mut buf = [0u8; 4];
            on_text(next_char.encode_utf8(&mut buf));
            if hit_stop {
                break; // I3: halt at the natural boundary
            }

            // Advance the window by the freshly sampled token. If it would
            // overflow the context, slide and re-prime; otherwise extend the
            // cache incrementally with a single cheap feed.
            dist = advance_window(&mut cached, &mut window, next_idx, cap)?;
        }

        vprintln!(
            "[slm::generate_cached] Generated {} total chars",
            generated.chars().count()
        );
        Ok(generated)
    }
}
