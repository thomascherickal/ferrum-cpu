use super::*;

pub(crate) fn cmd_info(args: &Args) -> Result<(), Box<dyn std::error::Error>> {
    if args.positional.is_empty() {
        return Err("usage: train_transformer info <model.gguf>".into());
    }
    let model_path = &args.positional[0];
    // The header alone says what kind of file this is (the detection is shared with the
    // GUI); a Ferrum model, or anything unreadable, falls through to the loader below,
    // which reports the precise error.
    match slm_cli::file_kind::detect(model_path)? {
        FileKind::Model => {}
        FileKind::Imported(arch) => {
            let g = Gguf::open(model_path)?;
            let size = std::fs::metadata(model_path).map_or(0, |m| m.len());
            info_imported(model_path, &g, &arch, size);
            return Ok(());
        }
        FileKind::Other(o) => {
            let size = std::fs::metadata(model_path).map_or(0, |m| m.len());
            println!("Model     : {model_path}  ({size} bytes)");
            println!("Format    : GGUF v{} ({})", o.version, o.architecture);
            println!("Kind      : {}", o.kind);
            for (k, v) in &o.fields {
                println!("{k:<10}: {v}");
            }
            return Ok(());
        }
    }
    let bytes =
        std::fs::read(model_path).map_err(|e| format!("cannot read model {model_path}: {e}"))?;
    let slm = GenerativeSLM::from_bytes(&bytes)?;
    let m = &slm.meta;
    println!("Model     : {model_path}  ({} bytes)", bytes.len());
    println!("Format    : {}", ferrum_core::loader::gguf_format(&bytes)?);
    println!("Params    : {}", slm.model.num_params());
    println!("Name      : {}", m.dataset_name);
    println!("Task      : {:?}", m.task);
    println!("Input dim : {}", m.input_dim);
    println!("Output dim: {}", m.output_dim);
    if m.tokenizer_state.is_empty() {
        println!(
            "Tokenizer : character-level ({} chars)",
            m.class_names.len()
        );
    } else {
        let merges = m
            .tokenizer_state
            .split(';')
            .filter(|s| !s.is_empty())
            .count();
        println!(
            "Tokenizer : byte-level BPE ({} tokens, {} merges)",
            m.output_dim, merges
        );
    }
    println!("Layers    : {}", slm.model.len());
    Ok(())
}
