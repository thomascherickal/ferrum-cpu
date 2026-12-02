use crate::args::*;
use crate::cmd_prepare::cmd_prepare;
use crate::cmd_tokenize::cmd_tokenize;
use crate::eval::*;
use crate::eval_gguf::cmd_eval_gguf;
use crate::export::*;
use crate::finetune::*;
use crate::generate::*;
use crate::info::*;
use crate::run_gguf::*;
use crate::train::*;
use crate::usage::*;
use crate::{interrupt, preset};

pub(crate) fn run() -> Result<(), Box<dyn std::error::Error>> {
    let argv: Vec<String> = std::env::args().collect();
    if argv.len() < 2 {
        print_usage();
        std::process::exit(1);
    }
    let cmd = argv[1].clone();
    let Some(spec) = spec_for(&cmd) else {
        if matches!(cmd.as_str(), "-h" | "--help" | "help") {
            print_usage();
            return Ok(());
        }
        if matches!(cmd.as_str(), "-V" | "--version") {
            println!("train_transformer {}", env!("CARGO_PKG_VERSION"));
            return Ok(());
        }
        eprintln!("unknown command: {cmd} (run 'train_transformer --help' for usage)");
        std::process::exit(1);
    };
    if argv[2..].iter().any(|a| a == "--help" || a == "-h") {
        print!("{}", command_usage(&cmd, spec));
        return Ok(());
    }
    let args = Args::parse_for(&cmd, &argv[2..], spec)?;
    if let Some(extra) = max_positional(&cmd).and_then(|n| args.positional.get(n)) {
        return Err(format!("unexpected argument '{extra}' for '{cmd}'").into());
    }
    let raw_args = &argv[2..];
    preset::selected(&args)?; // an unknown --preset fails before anything else, even if the model exists
    if engine_debug(&cmd, &args) {
        ferrum_core::set_verbose(true);
    }
    if interrupt::wants_handler(&cmd) {
        let _ = interrupt::install();
    }
    match cmd.as_str() {
        "train" => cmd_train(&args),
        "run" => cmd_run(&args),
        "generate" | "gen" => cmd_generate(&args),
        "run-gguf" | "gguf" => cmd_run_gguf(&args),
        "finetune-gguf" | "finetune" => cmd_finetune_gguf(&args),
        "export-gguf" | "export" => cmd_export_gguf(&args),
        "export-ollama" => slm_cli::runtime_export::cmd_export_ollama(
            &args.positional,
            args.value("bin"),
            args.value("modelfile-only"),
        )
        .map_err(Into::into),
        "export-lmstudio" => slm_cli::runtime_export::cmd_export_lmstudio(
            &args.positional,
            args.value("repo"),
            args.value("bin"),
        )
        .map_err(Into::into),
        "eval" => cmd_eval(&args),
        "eval-gguf" => cmd_eval_gguf(&args),
        "prepare" => cmd_prepare(&args, raw_args),
        "tokenize" => cmd_tokenize(&args),
        // ponytail: `spec_for` accepted `cmd`, so after the arms above only `info` is left.
        _ => cmd_info(&args),
    }
}
