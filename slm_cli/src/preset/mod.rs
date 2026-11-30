//! `train --preset tiny|small|medium`: the starting sizes from Manual §6.7 as defaults.
//! An explicit flag always wins; without `--preset` nothing changes.

use crate::args::Args;
use ferrum_core::TransformerConfig;

pub(crate) struct Preset {
    pub(crate) name: &'static str,
    context: usize,
    embed: usize,
    heads: usize,
    blocks: usize,
    hidden: usize,
    vocab: usize,
    lr: f32,
}

pub(crate) const PRESETS: [Preset; 3] = [
    // ~0.2M parameters, minutes.
    Preset {
        name: "tiny",
        context: 64,
        embed: 64,
        heads: 4,
        blocks: 2,
        hidden: 256,
        vocab: 512,
        lr: 1e-2,
    },
    // ~1.5M parameters, hours.
    Preset {
        name: "small",
        context: 128,
        embed: 128,
        heads: 4,
        blocks: 4,
        hidden: 512,
        vocab: 2048,
        lr: 3e-3,
    },
    // ~7M parameters, a day or two.
    Preset {
        name: "medium",
        context: 256,
        embed: 256,
        heads: 8,
        blocks: 6,
        hidden: 1024,
        vocab: 4096,
        lr: 1e-3,
    },
];

/// The preset named by `--preset`, `Ok(None)` when the flag is absent.
pub(crate) fn selected(args: &Args) -> Result<Option<&'static Preset>, String> {
    let Some(name) = args.value("preset") else {
        return Ok(None);
    };
    PRESETS
        .iter()
        .find(|p| p.name == name)
        .map(Some)
        .ok_or_else(|| {
            let valid: Vec<&str> = PRESETS.iter().map(|p| p.name).collect();
            format!("unknown --preset '{name}' (valid: {})", valid.join(", "))
        })
}

impl Preset {
    /// `base` with this preset's sizes in place of its defaults.
    pub(crate) fn defaults(&self, base: TransformerConfig) -> TransformerConfig {
        TransformerConfig {
            context_len: self.context,
            embed_dim: self.embed,
            num_heads: self.heads,
            num_blocks: self.blocks,
            hidden_dim: self.hidden,
            vocab_size: self.vocab,
            lr: self.lr,
            ..base
        }
    }
}

#[cfg(test)]
mod tests;
