//! `train_transformer` — corpus → causal transformer SLM trainer & generator.
//!
//! Trains a character-level decoder-only **causal Transformer** Small
//! Language Model from any raw text corpus — entirely on CPU, with a
//! `std`-only engine (two pure-Rust Unicode table crates). Training is int8 quantization-aware (QAT) and models are
//! exported as int8 GGUF (≈4× smaller than f32) unless `--quant int4|f32` says otherwise.
//!
//! Trained weights are cached on disk: if the model file already exists,
//! `train` and `run` load it instead of retraining (use `--force` to retrain).
//!
//! ## Usage
//!
//! ```text
//! train_transformer train    <corpus.txt|tokens.gguf> <model.gguf> [options]
//! train_transformer run      <corpus.txt> <model.gguf> <seed text> [options]
//! train_transformer generate <model.gguf>  <seed text> [options]
//! train_transformer run-gguf  <model.gguf> [prompt] [--resume ckpt.flck] [options]
//! train_transformer finetune-gguf <model.gguf> <corpus.txt> <out.flck> [options]
//! train_transformer export-gguf <in.gguf> <out.gguf> [--quant q8_0|q4_0|q4_k|…] [--resume ckpt.flck]
//! train_transformer eval-gguf <model.gguf> <text.txt> [--ctx N] [--quant f32|int8|int4] [--resume ckpt.flck] [--json out.json]
//! train_transformer info     <model.gguf>
//! train_transformer prepare  --input <file|dir> --out <dir> [options]
//! train_transformer tokenize <corpus.txt|dir> --tokenizer <tok.gguf> --out <train.tok.gguf> [--doc-sep S]
//! ```
//!
//! ### `train` / `run` options
//! ```text
//!   --context <N>   context window in characters   (default 16)
//!   --embed   <N>   embedding dimension            (default 32)
//!   --heads   <N>   attention heads                (default 4)
//!   --blocks  <N>   transformer blocks             (default 2)
//!   --hidden  <N>   FFN hidden width               (default 64)
//!   --epochs  <N>   training epochs                (default 100)
//!   --lr      <F>   Adam learning rate             (default 0.01)
//!   --batch   <N>   minibatch size                 (default 16)
//!   --vocab   <N>   BPE vocab size (0 = char-level)(default 512)
//!   --seed    <N>   RNG seed                       (default 1337)
//!   --threads <N>   data-parallel worker threads   (default 0 = auto)
//!   --stride  <N>   window stride (0 = context)    (default 0)
//!   --tokens  <N>   token budget, overrides epochs (default 0 = off)
//!   --cosine / --warmup <N>  warmup + cosine LR decay
//!   --clip <F>  --tie  --no-qat  --tokenizer <path>
//!   --quant <int8|int4|f32>  on-disk precision      (default int8)
//!   --checkpoint <path>  --checkpoint-every <N>  --resume <path>
//!   --max-seconds <F>  stop cleanly after the step that crosses the budget (also: touch <model>.stop)
//!   --val <F>  --patience <N>   validation split + early stopping
//!   --preset <tiny|small|medium>  starting sizes from Manual §6.7 (explicit flags win)
//!   --force         retrain even if the model file exists
//!   --sample        print a short sample after training
//!   --metrics-csv <file>  one CSV row per optimizer step (loss, lr, grad norm, tokens/s)
//!   --verbose | -v  print a progress line every 10 steps (tokens/s, grad norm, elapsed, ETA)
//!   --debug         print all engine internals
//! ```
//!
//! ### `generate` / `run` options
//! ```text
//!   --chars <N>  characters to generate            (default 200)
//!   --temp  <F>  sampling temperature              (default 0.8)
//!   --gen-seed <N>  generation RNG seed            (default time-based)
//!   --stream     print the completion live as it is generated (also with --stop/--max-tokens;
//!                only a possible stop-string prefix is held back)
//!   --top-k <N>  --top-p <F>  --repetition-penalty <F>   sampling knobs (off by default)
//!   --max-tokens <N>  token budget (default --chars); --stop <S> ends the
//!                     output before S (repeatable). Either flag selects the
//!                     token-budgeted path: stop strings are excluded and
//!                     --chars is ignored.
//! ```

#![forbid(unsafe_code)]

mod args;
mod cmd_prepare;
mod cmd_tokenize;
mod entry;
mod eval;
mod eval_gguf;
mod export;
mod finetune;
mod generate;
mod info;
mod interrupt;
mod memory;
mod preset;
mod resume;
mod run_gguf;
mod stop;
mod token_train;
mod train;
mod usage;
mod util;
mod validate;

#[cfg(test)]
mod test_util;
#[cfg(test)]
use test_util::test_fixtures;

fn main() {
    entry::main()
}
