use super::*;
use ferrum_core::{QKind, SamplingParams};

/// The sampling parameters and the `--ids` prompt.
type Flags = (SamplingParams, Option<Vec<usize>>);
/// The `--resume` checkpoint, the `--quant` name and the load precision.
type Precision<'a> = (Option<String>, &'a str, Option<QKind>);

/// The usage line, the sampling flags and `--ids`, all checked before the model loads.
pub(super) fn parse_flags(args: &Args) -> Result<Flags, Box<dyn std::error::Error>> {
    if args.positional.is_empty() {
        return Err("usage: train_transformer run-gguf <model.gguf> [prompt] \
                    [--quant int4|int8|f32] [--max N] [--temp F] \
                    [--top-k N] [--top-p F] [--rep F] [--stop STR]... [--ids \"1 2 3\"] [--raw]"
            .into());
    }
    require_resume_file(args.value("resume"), ".flck")?;
    let params = sampling_params(args, 0.8, "rep")?; // fail before the model loads
                                                     // Parsed up front so a typo fails before a multi-GB load.
    let ids_arg: Option<Vec<usize>> = args
        .value("ids")
        .map(|ids| {
            ids.split_whitespace()
                .map(|s| {
                    s.parse()
                        .map_err(|_| format!("--ids: '{s}' is not a token id"))
                })
                .collect::<Result<_, String>>()
        })
        .transpose()?;
    Ok((params, ids_arg))
}

/// The `--resume` checkpoint, the `--quant` name and the load precision it selects.
pub(super) fn precision(args: &Args) -> Result<Precision<'_>, Box<dyn std::error::Error>> {
    // A fine-tune checkpoint holds f32 weights, so applying one forces an f32
    // load regardless of --quant.
    let resume = args
        .value("resume")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from);
    let quant = args.value("quant").unwrap_or("int4");
    let parsed = ferrum_core::memory::import_precision(quant)
        .ok_or_else(|| format!("--quant must be int4|int8|f32 (got '{quant}')"))?;
    let prec = if resume.is_some() {
        if quant != "int4" && quant != "f32" && quant != "none" {
            eprintln!("note: --resume applies f32 fine-tuned weights; ignoring --quant {quant}");
        }
        None
    } else {
        parsed
    };
    Ok((resume, quant, prec))
}
