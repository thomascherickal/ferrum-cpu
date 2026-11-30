//! Text-level stop strings for imported models: the one matcher behind `run-gguf`, the GUI's
//! GGUF tab and the server's `/v1/generate` on a Llama/Qwen GGUF, so the three cannot drift.
//!
//! Semantics match the Ferrum models' `stop`: the first (earliest) occurrence in the generated
//! text wins, the stop string itself is not part of the output, and a stop that spans token
//! boundaries still matches. Pair it with [`crate::LlamaModel::generate_until`]: call
//! [`StopMatcher::check`] from the hook, then [`StopMatcher::cut`] for the text.

use crate::gguf_tokenizer::GgufTokenizer;

/// Byte offset of the earliest stop string in `text[from..]` (`from` floored to a character
/// boundary).
pub fn earliest_stop(text: &str, from: usize, stops: &[String]) -> Option<usize> {
    let from = (0..=from.min(text.len()))
        .rev()
        .find(|&i| text.is_char_boundary(i))
        .unwrap_or(0);
    stops
        .iter()
        .filter_map(|s| text[from..].find(s.as_str()).map(|i| from + i))
        .min()
}

/// The text of `out`, generated after the prompt token `anchor`: decoded together with the
/// anchor so a leading space survives SentencePiece's dummy-prefix stripping.
pub fn continuation_text(tok: &GgufTokenizer, anchor: usize, out: &[usize]) -> String {
    let mut ids = Vec::with_capacity(out.len() + 1);
    ids.push(anchor);
    ids.extend_from_slice(out);
    let full = tok.decode(&ids);
    match full.strip_prefix(tok.decode(&[anchor]).as_str()) {
        Some(rest) => rest.to_string(),
        None => tok.decode(out),
    }
}

/// Watches the generated tokens for the first stop string. Empty stops never match (and cost
/// nothing: no decoding).
pub struct StopMatcher<'a> {
    tok: &'a GgufTokenizer,
    anchor: usize,
    stops: Vec<String>,
    // Rescan this many bytes before the old end: a stop may straddle it, and lossy UTF-8
    // decoding may rewrite a few trailing bytes once a character completes.
    back: usize,
    text: String,
    scanned: usize,
    hit: Option<usize>,
}

impl<'a> StopMatcher<'a> {
    /// `anchor` is the last prompt token (see [`continuation_text`]). Empty stop strings are
    /// ignored.
    pub fn new(tok: &'a GgufTokenizer, anchor: usize, stops: &[String]) -> Self {
        let stops: Vec<String> = stops.iter().filter(|s| !s.is_empty()).cloned().collect();
        let back = stops.iter().map(String::len).max().unwrap_or(0) + 8;
        Self {
            tok,
            anchor,
            stops,
            back,
            text: String::new(),
            scanned: 0,
            hit: None,
        }
    }

    /// True once the tokens generated so far (all of them, every call) complete a stop string.
    // ponytail: every call re-decodes the whole continuation (O(n^2) in the token budget);
    // keep a running decode if long generations get slow.
    pub fn check(&mut self, out: &[usize]) -> bool {
        if self.stops.is_empty() {
            return false;
        }
        self.text = continuation_text(self.tok, self.anchor, out);
        self.hit = earliest_stop(
            &self.text,
            self.scanned.saturating_sub(self.back),
            &self.stops,
        );
        self.scanned = self.text.len();
        self.hit.is_some()
    }

    /// The continuation cut before the matched stop string; `None` when none matched.
    pub fn cut(&self) -> Option<&str> {
        self.hit.map(|i| &self.text[..i])
    }
}

#[cfg(test)]
mod tests;
