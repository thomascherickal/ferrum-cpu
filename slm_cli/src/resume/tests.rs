use super::*;

fn info() -> CheckpointInfo {
    CheckpointInfo {
        vocab: 300,
        context: 16,
        embed: 32,
        heads: 4,
        hidden: 64,
        blocks: 2,
        step: 10,
    }
}

fn args(a: &[&str]) -> Args {
    let v: Vec<String> = a.iter().map(|s| s.to_string()).collect();
    Args::parse(&v, spec_for("train").unwrap()).unwrap()
}

#[test]
fn conflicting_flags_get_one_note_each_and_matching_ones_none() {
    let n = notes(
        &args(&[
            "--embed", "64", "--heads", "4", "--blocks", "3", "--seed", "7",
        ]),
        &info(),
    );
    assert_eq!(
        n[0],
        "note: --embed 64 ignored, using 32 from the checkpoint"
    );
    assert_eq!(
        n[1],
        "note: --blocks 3 ignored, using 2 from the checkpoint"
    );
    assert!(n[2].starts_with("note: --seed 7 ignored"), "{n:?}");
    assert_eq!(n.len(), 3, "{n:?}");
    assert!(notes(&args(&[]), &info()).is_empty());
}

#[test]
fn apply_overwrites_the_architecture_shown_in_the_banner() {
    let a = args(&["--embed", "64"]);
    let mut cfg = a.config();
    apply(&a, &mut cfg, &info());
    assert_eq!(
        (cfg.embed_dim, cfg.num_heads, cfg.hidden_dim, cfg.num_blocks),
        (32, 4, 64, 2)
    );
}
