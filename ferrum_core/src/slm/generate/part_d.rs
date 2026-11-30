use super::*;

impl GenerativeSLM {
    /// [`GenerativeSLM::generate_tokens`] that also hands the text to `on_text`
    /// as it is produced. The fragments concatenate to exactly the returned
    /// `text`: only the tail that could still grow into a stop string is held
    /// back until it is known not to, and stop text is never passed on.
    pub fn generate_tokens_with(
        &self,
        prompt: &str,
        max_tokens: usize,
        stops: &[String],
        params: &SamplingParams,
        rng: &mut Rng,
        on_text: &mut dyn FnMut(&str),
    ) -> Result<Generation> {
        let mut stream = self.token_stream(prompt, max_tokens, stops, params)?;
        while let Some(fragment) = self.stream_next(&mut stream, rng)? {
            on_text(&fragment);
        }
        Ok(stream.into_generation())
    }
}

/// Length in bytes of the longest suffix of `text` that is a proper prefix of
/// some stop string, i.e. the tail that might still turn into a stop.
pub(in super::super) fn held_back(text: &str, stops: &[String]) -> usize {
    stops
        .iter()
        .flat_map(|s| {
            (1..s.len())
                .rev()
                .filter(|&k| s.is_char_boundary(k))
                .map(move |k| &s[..k])
        })
        .filter(|p| text.ends_with(p))
        .map(str::len)
        .max()
        .unwrap_or(0)
}

/// Byte offset of the earliest stop string that ends inside `text[before..]`,
/// scanning only the tail (`max_stop` bytes before `before`) that could hold a
/// newly completed match. Empty stop strings never match.
pub(in super::super) fn earliest_stop(
    text: &str,
    before: usize,
    max_stop: usize,
    stops: &[String],
) -> Option<usize> {
    let from = (0..=before.saturating_sub(max_stop))
        .rev()
        .find(|&i| text.is_char_boundary(i))
        .unwrap_or(0);
    stops
        .iter()
        .filter(|s| !s.is_empty())
        .filter_map(|s| text[from..].find(s.as_str()).map(|i| from + i))
        .min()
}

/// Move the longest valid UTF-8 prefix of `pending` onto `out`, replacing
/// invalid sequences with U+FFFD exactly like `String::from_utf8_lossy`, and
/// leave an incomplete trailing sequence in `pending` for the next token.
pub(in super::super) fn drain_utf8(pending: &mut Vec<u8>, out: &mut String) {
    loop {
        match std::str::from_utf8(pending) {
            Ok(s) => {
                out.push_str(s);
                pending.clear();
                return;
            }
            Err(e) => {
                let valid = e.valid_up_to();
                out.push_str(&String::from_utf8_lossy(&pending[..valid]));
                match e.error_len() {
                    Some(bad) => {
                        out.push('\u{FFFD}');
                        pending.drain(..valid + bad);
                    }
                    None => {
                        pending.drain(..valid);
                        return;
                    }
                }
            }
        }
    }
}
