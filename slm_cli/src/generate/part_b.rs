use super::*;

pub(crate) fn generate_text(
    slm: &GenerativeSLM,
    seed_text: &str,
    args: &Args,
) -> Result<String, Box<dyn std::error::Error>> {
    let num_chars: usize = args.get("chars", 200);
    let params = sampling_params(args, 0.8, "repetition-penalty")?;
    let seed: u64 = args.get("gen-seed", time_seed());

    let stops = args.get_all("stop");
    if args.value("max-tokens").is_some() || !stops.is_empty() {
        // Token-budgeted path: any prompt length, stop strings excluded.
        let max_tokens: usize = args.get("max-tokens", num_chars);
        let mut rng = Rng::new(seed);
        if args.has("stream") {
            // Live: only a possible stop-string prefix is held back, never stop text.
            use std::io::Write;
            print!("{seed_text}");
            let _ = std::io::stdout().flush();
            let g = slm.generate_tokens_with(
                seed_text,
                max_tokens,
                &stops,
                &params,
                &mut rng,
                &mut |t| {
                    print!("{t}");
                    let _ = std::io::stdout().flush();
                },
            )?;
            println!(); // callers skip their own print when streaming
            return Ok(format!("{seed_text}{}", g.text));
        }
        let g = slm.generate_tokens(seed_text, max_tokens, &stops, &params, &mut rng)?;
        return Ok(format!("{seed_text}{}", g.text));
    }

    let mut rng = Rng::new(seed);
    if args.has("stream") {
        // Print the seed, then each generated fragment as it lands, flushing so
        // the terminal shows the completion appearing live.
        use std::io::Write;
        print!("{seed_text}");
        let _ = std::io::stdout().flush();
        let out = slm.generate_stream_with(seed_text, num_chars, &params, &mut rng, |frag| {
            print!("{frag}");
            let _ = std::io::stdout().flush();
        })?;
        println!();
        Ok(out)
    } else {
        Ok(slm.generate_with(seed_text, num_chars, &params, &mut rng)?)
    }
}
