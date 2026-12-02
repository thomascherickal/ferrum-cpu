use super::*;

pub(crate) fn print_sample(
    slm: &GenerativeSLM,
    corpus: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let context_len = slm.meta.input_dim;
    let seed_text: String = corpus
        .chars()
        .filter(|&c| c != '\r')
        .take(context_len)
        .collect();
    print_sample_from(slm, &seed_text)
}

/// [`print_sample`] with the seed text already chosen.
pub(crate) fn print_sample_from(
    slm: &GenerativeSLM,
    seed_text: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut g_rng = Rng::new(time_seed());
    let sample = slm.generate(seed_text, 120, 0.7, &mut g_rng)?;
    println!("\n── sample ──\n{sample}\n────────────");
    Ok(())
}
