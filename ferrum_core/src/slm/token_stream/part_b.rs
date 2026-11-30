use super::*;

impl GenerativeSLM {
    /// Advance `stream` by one token and return the text that became safe to show (possibly
    /// empty: a partial UTF-8 character or a possible stop-string prefix is held back), or `None`
    /// when the generation is over. The fragments concatenate to exactly the final text, and stop
    /// text is never returned. `rng` must be the same generator on every call. Once the params'
    /// `cancel` flag is set it returns `None` before drawing another token, and the generation is
    /// the text returned so far ([`Generation::cancelled`]). A cancel wins over the final flush:
    /// if the flag is set before the call that would return the held-back tail, the tail is
    /// dropped and the call returns `None`.
    pub fn stream_next(&self, stream: &mut GenStream, rng: &mut Rng) -> Result<Option<String>> {
        let st = stream;
        if st.done {
            return Ok(None);
        }
        if st.params.is_cancelled() {
            // Keep exactly what was returned: a held-back stop prefix or half character is dropped.
            st.text.truncate(st.emitted);
            st.pending.clear();
            (st.cancelled, st.done) = (true, true);
            return Ok(None);
        }
        if !st.stopped && st.n_tokens < st.max_tokens {
            let logits: Vec<f32> = st.dist.iter().map(|&p| p.max(1e-12).ln()).collect();
            let next = sample_with_params(&logits, &st.params, &st.window, rng);
            if Some(next) == st.eos {
                st.reason = StopReason::Eos;
                st.stopped = true;
            } else {
                st.n_tokens += 1;
                let before = st.text.len();
                match &st.bpe {
                    Some(tok) => {
                        st.pending
                            .extend_from_slice(tok.token_bytes(next).unwrap_or(&[]));
                        drain_utf8(&mut st.pending, &mut st.text);
                    }
                    None => st.text.push(hex_to_char(&self.meta.class_names[next])),
                }
                if let Some(cut) = earliest_stop(&st.text, before, st.max_stop, &st.stops) {
                    st.text.truncate(cut);
                    st.reason = StopReason::Stop;
                    st.stopped = true;
                } else {
                    let safe = st.text.len() - held_back(&st.text[st.emitted..], &st.stops);
                    let fragment = st.text[st.emitted..safe].to_string();
                    st.emitted = safe;
                    st.window.push(next);
                    // ponytail: the cache is put back before `advanced?` below, so it is always here.
                    let parts = st.cache.take().expect("cache is restored after every step");
                    let mut cached = CachedTransformer::resume(&self.model, parts);
                    let advanced = if st.window.len() > st.cap {
                        st.window.drain(..st.window.len() - st.keep);
                        cached.prime(&st.window)
                    } else {
                        cached.feed(next)
                    };
                    st.cache = Some(cached.into_parts());
                    st.dist = advanced?;
                    return Ok(Some(fragment));
                }
            }
        }
        if st.reason != StopReason::Stop && !st.pending.is_empty() {
            // The flushed tail (a dangling lead byte becomes U+FFFD) can also complete a stop.
            let before = st.text.len();
            st.text.push_str(&String::from_utf8_lossy(&st.pending));
            if let Some(cut) = earliest_stop(&st.text, before, st.max_stop, &st.stops) {
                st.text.truncate(cut);
                st.reason = StopReason::Stop;
            }
        }
        st.pending.clear();
        st.done = true;
        // Nothing is pending any more: the rest is final (and stop-free).
        Ok(Some(
            st.text.get(st.emitted..).unwrap_or_default().to_string(),
        ))
    }
}
