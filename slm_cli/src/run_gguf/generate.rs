use super::*;
use ferrum_core::chat_format::ChatFormat;
use ferrum_core::{GgufTokenizer, LlamaModel, Rng, SamplingParams};

/// Generate after `prompt_ids` and print the text (stdout) and the timing (stderr).
#[allow(clippy::too_many_arguments)]
pub(super) fn generate(
    args: &Args,
    model: &LlamaModel,
    tok: &Option<GgufTokenizer>,
    fmt: Option<ChatFormat>,
    params: &SamplingParams,
    prompt_ids: &[usize],
    prompt_text: &str,
    text_stops: &[String],
) -> Result<(), Box<dyn std::error::Error>> {
    let max_new: usize = args.get("max", 64);
    let temp = params.temperature;
    let gen_seed: u64 = args.get("gen-seed", time_seed());
    let mut stops: Vec<usize> = tok
        .as_ref()
        .and_then(GgufTokenizer::eos)
        .into_iter()
        .collect();
    if let Some(f) = fmt {
        if let Some(id) = tok
            .as_ref()
            .and_then(|t| t.token_id(ferrum_core::chat_format::stop_token(f)))
        {
            stops.push(id);
        }
    }
    let mut rng = Rng::new(gen_seed);

    eprintln!(
        "\nPrefilling {} prompt tokens, generating up to {max_new} (temp {temp})…",
        prompt_ids.len()
    );
    let t1 = Instant::now();
    // With no --stop the matcher never fires, so this is `generate` bit for bit.
    let anchor = prompt_ids.last().copied().unwrap_or(0);
    let mut matcher = tok
        .as_ref()
        .map(|t| ferrum_core::llm_stop::StopMatcher::new(t, anchor, text_stops));
    let mut out_ids =
        model.generate_until(prompt_ids, max_new, params, &stops, &mut rng, &mut |out| {
            matcher.as_mut().is_some_and(|m| m.check(out))
        })?;
    let dt = t1.elapsed().as_secs_f32();
    let hit_stop = out_ids.last().is_some_and(|t| stops.contains(t));
    if hit_stop {
        out_ids.pop();
    }

    // stdout carries only the generated text, so `run-gguf ... > out.txt` is clean.
    match tok {
        Some(t) => match matcher.as_ref().and_then(|m| m.cut()) {
            Some(cut) => println!("{prompt_text}{cut}"),
            None => println!(
                "{prompt_text}{}",
                ferrum_core::llm_stop::continuation_text(t, anchor, &out_ids)
            ),
        },
        None => {
            let ids: Vec<String> = out_ids.iter().map(usize::to_string).collect();
            println!("token ids: {}", ids.join(" "));
        }
    }
    let room = model.cfg.context_len - prompt_ids.len();
    if max_new > room && out_ids.len() == room && !hit_stop {
        eprintln!("stopped: context full at {} tokens", out_ids.len());
    }
    eprintln!(
        "[{} tokens in {:.2}s = {:.1} tok/s]",
        out_ids.len(),
        dt,
        out_ids.len() as f32 / dt.max(1e-6)
    );
    Ok(())
}
