use super::*;
use ferrum_core::{TransformerConfig, ValidationProgress};

/// The trainer for this kind of [`Input`], with validation (`on_val`) or without (`on_epoch`).
pub(super) fn dispatch<E, V>(
    input: Input,
    val: Option<ValidationConfig>,
    cfg: &TransformerConfig,
    threads: usize,
    rng: &mut Rng,
    on_epoch: &mut E,
    on_val: &mut V,
) -> Result<GenerativeSLM, Box<dyn std::error::Error>>
where
    E: FnMut(usize, f32),
    V: FnMut(&ValidationProgress),
{
    Ok(match (input, val) {
        (Input::Text(corpus), Some(val)) => GenerativeSLM::train_transformer_config_validated(
            corpus, cfg, threads, &val, rng, on_val,
        )?,
        (Input::Text(corpus), None) => {
            GenerativeSLM::train_transformer_config_threaded(corpus, cfg, threads, rng, on_epoch)?
        }
        (Input::DiskText(path), Some(val)) => GenerativeSLM::train_transformer_from_path_validated(
            path, cfg, threads, &val, rng, on_val,
        )?,
        (Input::DiskText(path), None) => {
            GenerativeSLM::train_transformer_from_path(path, cfg, threads, rng, on_epoch)?
        }
        (Input::Tokens(file, tok), Some(val)) => GenerativeSLM::train_transformer_tokens_validated(
            file, tok, cfg, threads, &val, rng, on_val,
        )?,
        (Input::Tokens(file, tok), None) => {
            GenerativeSLM::train_transformer_tokens(file, tok, cfg, threads, rng, on_epoch)?
        }
    })
}
