use super::*;
use crate::args::spec_for;

fn args(a: &[&str]) -> Args {
    let v: Vec<String> = a.iter().map(|s| s.to_string()).collect();
    Args::parse(&v, spec_for("train").unwrap()).unwrap()
}

#[test]
fn no_preset_leaves_the_defaults() {
    let a = args(&["--epochs", "3"]);
    assert!(selected(&a).unwrap().is_none());
    let d = TransformerConfig::default();
    let c = a.config();
    assert_eq!(
        (c.context_len, c.embed_dim, c.lr),
        (d.context_len, d.embed_dim, d.lr)
    );
}

#[test]
fn each_preset_sets_the_manual_sizes() {
    let c = args(&["--preset", "small"]).config();
    assert_eq!(
        (
            c.context_len,
            c.embed_dim,
            c.num_heads,
            c.num_blocks,
            c.hidden_dim,
            c.vocab_size
        ),
        (128, 128, 4, 4, 512, 2048)
    );
    assert_eq!(c.lr, 3e-3);
    let c = args(&["--preset", "medium"]).config();
    assert_eq!(
        (c.num_blocks, c.hidden_dim, c.vocab_size, c.lr),
        (6, 1024, 4096, 1e-3)
    );
}

#[test]
fn explicit_flags_override_the_preset_in_any_order() {
    for raw in [
        ["--preset", "tiny", "--embed", "32", "--lr", "0.5"],
        ["--embed", "32", "--lr", "0.5", "--preset", "tiny"],
    ] {
        let c = args(&raw).config();
        assert_eq!((c.embed_dim, c.lr), (32, 0.5), "{raw:?}");
        assert_eq!((c.context_len, c.hidden_dim, c.vocab_size), (64, 256, 512));
    }
}

#[test]
fn unknown_preset_lists_the_valid_ones() {
    let e = selected(&args(&["--preset", "huge"])).err().unwrap();
    assert_eq!(e, "unknown --preset 'huge' (valid: tiny, small, medium)");
}
