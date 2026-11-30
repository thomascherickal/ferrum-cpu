use super::*;
#[test]
fn every_flag_each_command_reads_is_accepted() {
    // Mirrors the `args.get/has/value` calls in each cmd_* function.
    let cases: &[(&str, &[&str])] = &[
        (
            "train",
            &[
                "context",
                "embed",
                "heads",
                "blocks",
                "hidden",
                "epochs",
                "lr",
                "batch",
                "vocab",
                "seed",
                "threads",
                "weight_decay",
                "dropout",
                "stride",
                "tokens",
                "cosine",
                "warmup",
                "clip",
                "tie",
                "no-qat",
                "quant",
                "debug",
                "tokenizer",
                "checkpoint",
                "checkpoint-every",
                "resume",
                "val",
                "patience",
                "force",
                "sample",
                "max-seconds",
            ],
        ),
        (
            "generate",
            &[
                "chars",
                "temp",
                "gen-seed",
                "stream",
                "top-k",
                "top-p",
                "repetition-penalty",
                "max-tokens",
                "stop",
            ],
        ),
        (
            "run",
            &["force", "stream", "chars", "context", "max-tokens", "stop"],
        ),
        (
            "run-gguf",
            &[
                "quant", "max", "temp", "gen-seed", "top-k", "top-p", "rep", "ids", "raw", "force",
                "resume",
            ],
        ),
        (
            "finetune-gguf",
            &[
                "epochs",
                "lr",
                "batch",
                "seq",
                "weight_decay",
                "dropout",
                "clip",
                "warmup",
                "qat",
                "seed",
                "threads",
                "resume",
                "sample",
                "temp",
                "max",
                "force",
                "max-seconds",
            ],
        ),
        ("export-gguf", &["quant", "resume", "force"]),
        ("export-ollama", &["bin", "modelfile-only"]),
        ("export-lmstudio", &["repo", "bin"]),
    ];
    for (cmd, flags) in cases {
        let spec = spec_for(cmd).unwrap();
        for f in *flags {
            let kind = spec.iter().find(|(n, _)| n == f).map(|(_, k)| *k);
            assert!(kind.is_some(), "{cmd} --{f}");
        }
    }
}
