//! Streaming decode loops: the shared driver plus the char-level and BPE (KV-cached / full-forward) paths.
mod bpe;
mod bpe_cached;
mod bpe_full;
mod char_cached;
mod char_full;
mod driver;
mod window;

#[cfg(test)]
mod tests;
