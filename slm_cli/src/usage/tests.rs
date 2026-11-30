use super::*;
use crate::args::spec_for;

/// Every command `spec_for` accepts, aliases included.
const COMMANDS: [&str; 17] = [
    "train",
    "run",
    "generate",
    "gen",
    "run-gguf",
    "gguf",
    "finetune-gguf",
    "finetune",
    "export-gguf",
    "export",
    "export-ollama",
    "export-lmstudio",
    "prepare",
    "tokenize",
    "eval",
    "eval-gguf",
    "info",
];

#[test]
fn synopsis_maps_aliases_to_their_command() {
    for (alias, cmd) in [
        ("gen", "generate"),
        ("gguf", "run-gguf"),
        ("finetune", "finetune-gguf"),
        ("export", "export-gguf"),
    ] {
        assert_eq!(synopsis(alias), synopsis(cmd));
        assert!(synopsis(alias).starts_with(&format!("{cmd} ")), "{alias}");
    }
    for cmd in COMMANDS {
        assert!(spec_for(cmd).is_some(), "{cmd} is a real command");
    }
    assert_eq!(synopsis("info"), "info <model.gguf>");
}

#[test]
fn command_usage_lists_every_flag_with_its_value_kind() {
    for cmd in COMMANDS {
        let spec = spec_for(cmd).unwrap();
        let text = command_usage(cmd, spec);
        assert!(text.starts_with(&format!("usage: train_transformer {}\n", synopsis(cmd))));
        assert!(text.ends_with("see 'train_transformer --help' for all commands\n"));
        for (name, kind) in spec {
            let line = text
                .lines()
                .find(|l| l.split_whitespace().next() == Some(&format!("--{name}")))
                .expect("missing");
            let want = match kind {
                Kind::Bool => format!("  --{name}"),
                Kind::Usize | Kind::U64 => format!("  --{name} <N>"),
                Kind::F32 | Kind::F64 => format!("  --{name} <F>"),
                Kind::Str => format!("  --{name} <S>"),
                Kind::StrList => format!("  --{name} <S>  (repeatable)"),
            };
            assert_eq!(line, want, "{cmd}");
        }
        // `info` takes no flags at all, so it has no options block or --verbose line.
        let has_options = text.contains("options:\n") && text.contains("  --verbose, -v\n");
        assert_eq!(has_options, cmd != "info", "{cmd}");
    }
}

#[test]
fn the_help_text_names_every_command() {
    for cmd in COMMANDS
        .iter()
        .filter(|c| !matches!(**c, "gen" | "gguf" | "finetune" | "export"))
    {
        assert!(
            USAGE.contains(&format!("train_transformer {cmd} ")),
            "--help does not list {cmd}"
        );
    }
    // ... and every flag any command accepts.
    for cmd in COMMANDS {
        for (name, _) in spec_for(cmd).unwrap() {
            assert!(
                USAGE.contains(&format!("--{name}")),
                "--help omits --{name} ({cmd})"
            );
        }
    }
}
