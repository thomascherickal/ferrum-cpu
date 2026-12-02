use super::*;

/// The prompt token ids (typed ids, or the text encoded with the detected chat format) and
/// that format (a step of [`gguf_run_inner`]).
pub(super) fn encode_prompt(
    p: &GgufRunParams,
    g: &Gguf,
    tok: &Option<GgufTokenizer>,
) -> Result<(Option<ChatFormat>, Vec<usize>), String> {
    let mut fmt = None;
    let prompt_ids: Vec<usize> = if let Some(ids) = p.ids.as_ref().filter(|s| !s.trim().is_empty())
    {
        ids.split_whitespace()
            .filter_map(|s| s.parse().ok())
            .collect()
    } else if let Some(t) = tok {
        fmt = if p.raw {
            None
        } else {
            ferrum_core::chat_format::detect(
                g.meta("tokenizer.chat_template").and_then(|v| v.as_str()),
                g.architecture(),
                |piece| t.token_id(piece).is_some(),
            )
        };
        let mut v = Vec::new();
        if let Some(bos) = t.bos() {
            v.push(bos);
        }
        match fmt {
            Some(f) => v.extend(ferrum_core::chat_format::encode_segments(
                t,
                &ferrum_core::chat_format::render(f, &p.prompt),
            )),
            None => v.extend(t.encode(&p.prompt)),
        }
        v
    } else {
        return Err("this GGUF has no tokenizer; enter space-separated token IDs instead".into());
    };
    if prompt_ids.is_empty() {
        return Err("empty prompt — enter text (with a tokenizer) or token IDs".into());
    }
    Ok((fmt, prompt_ids))
}
