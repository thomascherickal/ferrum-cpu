//! `export-gguf`: re-quantize / convert a GGUF.

use crate::args::*;
use crate::validate::*;

pub(crate) fn cmd_export_gguf(args: &Args) -> Result<(), Box<dyn std::error::Error>> {
    use ferrum_core::{Gguf, GgufQuant};

    if args.positional.len() < 2 {
        return Err("usage: train_transformer export-gguf <in.gguf> <out.gguf> \
                    [--quant q8_0|q4_0|q4_1|q8_1|q4_k|q5_k|q6_k|f16|f32] \
                    [--resume tuned.flck] [--force]"
            .into());
    }
    require_resume_file(args.value("resume"), ".flck")?;
    let in_path = &args.positional[0];
    let out_path = &args.positional[1];
    // Whitespace-only --resume means "none".
    let resume = args
        .value("resume")
        .map(str::trim)
        .filter(|s| !s.is_empty());
    check_distinct_paths(&[
        ("the input", in_path),
        ("the output", out_path),
        ("--resume", resume.unwrap_or("")),
    ])?;
    check_writable(out_path)?;
    let quant_name = args.value("quant").unwrap_or("q8_0");
    let quant =
        GgufQuant::from_str(quant_name).ok_or_else(|| format!("unknown --quant '{quant_name}'"))?;

    println!("Opening {in_path} (streamed)…");
    let g = crate::util::fmt_err(Gguf::open(in_path), &format!("cannot open GGUF {in_path}"))?;
    println!(
        "  GGUF v{}   architecture = {}",
        g.version,
        g.architecture().unwrap_or("?")
    );

    check_export_memory(args, &g, quant, resume)?;

    println!("Loading weights (f32)…");
    let mut model = crate::util::fmt_err(g.load_llama_prec(None), "cannot load model")?;

    // Optional: apply a fine-tune checkpoint's f32 masters before export.
    if let Some(ckpt) = resume {
        println!("Applying fine-tune checkpoint {ckpt}…");
        let bytes = std::fs::read(ckpt)?;
        ferrum_core::apply_checkpoint_weights(&mut model, bytes)?;
    }

    println!("Writing {out_path}  (--quant {quant_name})…");
    crate::util::fmt_err(
        ferrum_core::write_llama_gguf(&model, &g, quant, out_path),
        "export failed",
    )?;

    print_tensor_summary(out_path)?;

    let sz = std::fs::metadata(out_path).map(|m| m.len()).unwrap_or(0);
    println!("Done: {out_path}  ({:.2} MB)", sz as f64 / 1e6);
    Ok(())
}

mod memory_check;
mod summary;

use memory_check::check_export_memory;
#[cfg(test)]
use summary::ggml_type_name;
use summary::print_tensor_summary;

#[cfg(test)]
mod tests;
