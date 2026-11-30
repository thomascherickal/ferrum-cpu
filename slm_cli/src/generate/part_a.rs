use super::*;

pub(crate) fn cmd_run(args: &Args) -> Result<(), Box<dyn std::error::Error>> {
    if args.positional.len() < 3 {
        return Err(
            "usage: train_transformer run <corpus.txt> <model.gguf> <seed text> [options]".into(),
        );
    }
    sampling_params(args, 0.8, "repetition-penalty")?; // fail before training starts
    require_resume_file(args.value("resume"), ".fckp")?; // also when the model exists and training is skipped
    let corpus_path = &args.positional[0];
    let model_path = &args.positional[1];
    let seed_text = args.positional[2..].join(" ");
    if ferrum_core::is_gguf_file(corpus_path) {
        return Err(format!(
            "{corpus_path} is a token file; `run` needs a text corpus (use `train` on the token file, then `generate`)"
        )
        .into());
    }
    let stream_disk = should_stream_text_corpus(
        corpus_path,
        args.config().vocab_size,
        crate::train::stream_threshold(),
    );
    let corpus = if stream_disk {
        String::new()
    } else {
        read_corpus(corpus_path)?
    };

    let slm = if std::path::Path::new(model_path).exists() && !args.has("force") {
        let slm = GenerativeSLM::load(model_path)?;
        println!("Loaded saved weights from {model_path} — no retraining needed.\n");
        slm
    } else if stream_disk {
        train_and_save_input(
            Input::DiskText(std::path::Path::new(corpus_path)),
            corpus_path,
            model_path,
            args,
        )?
    } else {
        train_and_save(&corpus, corpus_path, model_path, args)?
    };

    let out = generate_text(&slm, &seed_text, args)?;
    if !args.has("stream") {
        println!("{out}");
    }
    Ok(())
}

pub(crate) fn cmd_generate(args: &Args) -> Result<(), Box<dyn std::error::Error>> {
    if args.positional.len() < 2 {
        return Err("usage: train_transformer generate <model.gguf> <seed text> [options]".into());
    }
    sampling_params(args, 0.8, "repetition-penalty")?; // fail before the model loads
    let model_path = &args.positional[0];
    // Join remaining positionals so multi-word seeds work without quoting.
    let seed_text = args.positional[1..].join(" ");

    let slm = crate::util::fmt_err(
        GenerativeSLM::load(model_path),
        &format!("cannot load model {model_path}"),
    )?;
    let out = generate_text(&slm, &seed_text, args)?;
    // Streaming already printed the text live; avoid printing it twice.
    if !args.has("stream") {
        println!("{out}");
    }
    Ok(())
}
