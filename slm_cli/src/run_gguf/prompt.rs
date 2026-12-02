use super::*;
use ferrum_core::chat_format::ChatFormat;
use ferrum_core::{Gguf, GgufTokenizer};

/// Build the prompt token IDs (explicit --ids win; else encode the text,
/// auto-wrapping instruct prompts in their chat template unless --raw).
pub(super) fn prompt_ids(
    args: &Args,
    g: &Gguf,
    tok: &Option<GgufTokenizer>,
    ids_arg: Option<Vec<usize>>,
    prompt_text: &str,
) -> Result<(Vec<usize>, Option<ChatFormat>), Box<dyn std::error::Error>> {
    let mut fmt = None;
    let prompt_ids: Vec<usize> = if let Some(ids) = ids_arg {
        ids
    } else if let Some(t) = tok {
        fmt = if args.has("raw") {
            None
        } else {
            ferrum_core::chat_format::detect(
                g.meta("tokenizer.chat_template").and_then(|v| v.as_str()),
                g.architecture(),
                |p| tok.as_ref().and_then(|t| t.token_id(p)).is_some(),
            )
        };
        let mut ids = Vec::new();
        if let Some(bos) = t.prefix_bos() {
            ids.push(bos);
        }
        match fmt {
            Some(f) => {
                eprintln!("  chat format = {f:?} (pass --raw to disable)");
                ids.extend(ferrum_core::chat_format::encode_segments(
                    t,
                    &ferrum_core::chat_format::render(f, prompt_text),
                ));
            }
            None => ids.extend(t.encode(prompt_text)),
        }
        ids
    } else {
        return Err(
            "this GGUF has no tokenizer; pass --ids \"<space-separated token ids>\"".into(),
        );
    };
    if prompt_ids.is_empty() {
        return Err("empty prompt — provide text (with a tokenizer) or --ids".into());
    }
    Ok((prompt_ids, fmt))
}
