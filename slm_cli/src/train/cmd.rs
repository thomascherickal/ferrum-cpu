use super::*;

pub(crate) fn cmd_train(args: &Args) -> Result<(), Box<dyn std::error::Error>> {
    if args.positional.len() < 2 {
        return Err(
            "usage: train_transformer train <corpus.txt | tokens.gguf> <model.gguf> [options]"
                .into(),
        );
    }
    // Before the model-exists shortcut too, so a typo'd --resume never goes unnoticed.
    require_resume_file(args.value("resume"), ".fckp")?;
    let corpus_path = &args.positional[0];
    let model_path = &args.positional[1];
    // A GGUF corpus is a pre-tokenized file (see `tokenize`); detected by content, not extension.
    let tokens = ferrum_core::is_gguf_file(corpus_path);
    let stream_disk = !tokens
        && should_stream_text_corpus(corpus_path, args.config().vocab_size, stream_threshold());
    let corpus = if tokens || stream_disk {
        String::new()
    } else {
        read_corpus(corpus_path)?
    };
    let mut token_input = tokens
        .then(|| crate::token_train::open(args, corpus_path))
        .transpose()?;

    let model_exists = std::path::Path::new(model_path).exists() && !args.has("force");
    let slm = if model_exists {
        let slm = GenerativeSLM::load(model_path)?;
        println!(
            "Model {model_path} already exists — loaded saved weights ({} layers, vocab {}).",
            slm.model.len(),
            slm.meta.output_dim
        );
        println!("Skipping training. Pass --force to retrain from scratch.");
        slm
    } else if let Some((file, tok)) = token_input.as_mut() {
        train_and_save_input(Input::Tokens(file, tok), corpus_path, model_path, args)?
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

    if args.has("sample") && !crate::interrupt::is_set() {
        match token_input.as_mut() {
            Some((file, tok)) => {
                print_sample_from(&slm, &crate::token_train::sample_seed(file, tok)?)?
            }
            None if stream_disk => {
                let prefix = read_corpus_prefix(corpus_path, 4096)?;
                print_sample(&slm, &prefix)?
            }
            None => print_sample(&slm, &corpus)?,
        }
    }
    Ok(())
}
