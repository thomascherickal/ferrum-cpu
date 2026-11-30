use super::*;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GenParams {
    pub model_path: String,
    pub seed_text: String,
    pub num_chars: usize,
    /// Softmax temperature; `0` is exact argmax (greedy), like `--temp 0`.
    pub temp: f32,
    pub gen_seed: Option<u64>,
    pub stream: bool,
    pub verbose: bool,
    /// Keep only the `k` highest-probability tokens (`0` disables).
    #[serde(default)]
    pub top_k: usize,
    /// Nucleus sampling threshold (`1.0` disables).
    #[serde(default = "one_f32")]
    pub top_p: f32,
    /// Down-weight already-seen tokens (`1.0` disables).
    #[serde(default = "one_f32")]
    pub rep_penalty: f32,
    /// Token budget (`0` = none: `num_chars` counts characters, as before).
    #[serde(default)]
    pub max_tokens: usize,
    /// Stop strings, one per entry; generation ends before the first one that
    /// appears. `\n`, `\t` and `\\` are unescaped (a line cannot hold a real newline).
    #[serde(default)]
    pub stop: Vec<String>,
}

/// The sampler settings shared by the Generate and GGUF tabs, validated like
/// the CLI's `sampling_params` (`--temp >= 0`, `--top-p` in (0, 1], a positive
/// repetition penalty).
pub(in super::super) fn sampling_from(
    temp: f32,
    top_k: usize,
    top_p: f32,
    rep_penalty: f32,
) -> Result<SamplingParams, String> {
    if !(temp.is_finite() && temp >= 0.0) {
        return Err(format!(
            "temperature must be a number >= 0 (0 = greedy), got {temp}"
        ));
    }
    if !(top_p > 0.0 && top_p <= 1.0) {
        return Err(format!("top-p must be a number in (0, 1], got {top_p}"));
    }
    if !(rep_penalty.is_finite() && rep_penalty > 0.0) {
        return Err(format!(
            "repetition penalty must be a positive number, got {rep_penalty}"
        ));
    }
    Ok(SamplingParams {
        temperature: temp,
        top_k,
        top_p,
        repetition_penalty: rep_penalty,
        ..SamplingParams::default()
    })
}

/// Stop strings as typed (one per line): empty lines dropped, `\n` `\t` `\\` unescaped.
pub(in super::super) fn parse_stops(raw: &[String]) -> Vec<String> {
    raw.iter()
        .filter(|s| !s.is_empty())
        .map(|s| {
            let mut out = String::new();
            let mut it = s.chars();
            while let Some(c) = it.next() {
                if c != '\\' {
                    out.push(c);
                    continue;
                }
                match it.next() {
                    Some('n') => out.push('\n'),
                    Some('t') => out.push('\t'),
                    Some('\\') => out.push('\\'),
                    Some(o) => {
                        out.push('\\');
                        out.push(o);
                    }
                    None => out.push('\\'),
                }
            }
            out
        })
        .collect()
}
