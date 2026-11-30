//! `train --resume`: the checkpoint's architecture wins over the flags, so say so.

use crate::args::*;
use ferrum_core::{CheckpointInfo, TransformerConfig, TransformerNet};

/// Header of the checkpoint a resumed run will continue from (`None` if unreadable; the trainer
/// then reports the real error itself).
pub(crate) fn read_info(path: &str) -> Option<CheckpointInfo> {
    TransformerNet::checkpoint_info(std::fs::read(path).ok()?).ok()
}

/// One `note:` line per flag the checkpoint overrides. (The corpus needs no note: the trainer
/// refuses a resume on a different one.)
pub(crate) fn notes(args: &Args, info: &CheckpointInfo) -> Vec<String> {
    let mut out = Vec::new();
    for (flag, used) in [
        ("embed", info.embed),
        ("heads", info.heads),
        ("hidden", info.hidden),
        ("blocks", info.blocks),
    ] {
        if let Some(v) = args.value(flag) {
            if v.parse::<usize>().ok() != Some(used) {
                out.push(format!(
                    "note: --{flag} {v} ignored, using {used} from the checkpoint"
                ));
            }
        }
    }
    if let Some(v) = args.value("seed") {
        out.push(format!(
            "note: --seed {v} ignored, the checkpoint's random state is used"
        ));
    }
    out
}

/// Print the notes and make `cfg` show what will really be used.
pub(crate) fn apply(args: &Args, cfg: &mut TransformerConfig, info: &CheckpointInfo) {
    for n in notes(args, info) {
        println!("{n}");
    }
    cfg.embed_dim = info.embed;
    cfg.num_heads = info.heads;
    cfg.hidden_dim = info.hidden;
    cfg.num_blocks = info.blocks;
}

#[cfg(test)]
mod tests;
