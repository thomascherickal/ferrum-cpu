use super::*;
use ferrum_core::{GgufTokenizer, LlamaTrainer, Rng, SamplingParams};

/// Save the checkpoint (weights + optimizer moments + RNG + step) and report a stop.
pub(super) fn save_checkpoint(
    tr: &LlamaTrainer,
    rng: &Rng,
    gguf_path: &str,
    out_path: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let bytes = tr.save_checkpoint(rng);
    // Atomic: a second Ctrl-C (which exits at once) never leaves a torn checkpoint behind.
    crate::util::fmt_err(ferrum_core::atomic_write(out_path, &bytes), "cannot write")?;
    println!(
        "\nSaved fine-tune checkpoint → {out_path} ({:.2} MB)\n  \
         run it with:  train_transformer run-gguf {gguf_path} \"<prompt>\" --resume {out_path}",
        bytes.len() as f64 / 1e6
    );
    Ok(())
}

/// Optional sample generation from the fine-tuned model (not after a Ctrl-C).
pub(super) fn print_sample(
    args: &Args,
    tr: &LlamaTrainer,
    tok: &GgufTokenizer,
    tokens: &[usize],
) -> Result<(), Box<dyn std::error::Error>> {
    if args.has("sample") && !crate::interrupt::is_set() {
        let prompt = tok.bos().into_iter().collect::<Vec<_>>();
        let prompt = if prompt.is_empty() {
            vec![tokens[0]]
        } else {
            prompt
        };
        let params = SamplingParams::with_temperature(args.get("temp", 0.8));
        let stops: Vec<usize> = tok.eos().into_iter().collect();
        let mut grng = Rng::new(time_seed());
        let out = tr
            .model
            .generate(&prompt, args.get("max", 48), &params, &stops, &mut grng)?;
        println!("\n── sample ──\n{}\n────────────", tok.decode(&out));
    }
    Ok(())
}
