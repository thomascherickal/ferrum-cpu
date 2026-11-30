//! Opening a `ferrum-tokens` file as a training corpus, with the tokenizer it was made with.

use crate::hash::sha256_hex;
use ferrum_core::{ByteBpeTokenizer, TokenFile};

/// Open `path` as a token file and load `tokenizer`, checking that the file's recorded tokenizer
/// sha256 and vocabulary match it. Training needs the tokenizer anyway (it is stored in the
/// model), so a missing or different one is an error here, before any training time.
/// `char_level` is the "vocab 0" request, which a BPE token file cannot honour.
pub fn open_token_file(
    path: &str,
    tokenizer: Option<&str>,
    char_level: bool,
) -> Result<(TokenFile, ByteBpeTokenizer), String> {
    let file = crate::util::err_str(TokenFile::open(path))?;
    let tok_path = tokenizer.ok_or(
        "training from a token file needs --tokenizer <tok.gguf>, the file `tokenize` used",
    )?;
    if char_level {
        return Err(
            "a token file is BPE-tokenized; --vocab 0 (character-level) cannot be used".into(),
        );
    }
    let bytes = crate::util::fmt_err(
        std::fs::read(tok_path),
        &format!("cannot read tokenizer {tok_path}"),
    )?;
    let sha = sha256_hex(&bytes);
    if sha != file.tokenizer_sha256() {
        return Err(format!(
            "{tok_path} is not the tokenizer {path} was made with (sha256 {sha}, the token file \
             recorded {}); re-run `tokenize` with it",
            file.tokenizer_sha256()
        ));
    }
    let tok = crate::util::err_str(ByteBpeTokenizer::from_gguf_bytes(&bytes))?;
    if tok.vocab_size() != file.vocab_size() {
        return Err(format!(
            "{tok_path} has a vocabulary of {} but {path} was made with {}",
            tok.vocab_size(),
            file.vocab_size()
        ));
    }
    Ok((file, tok))
}

#[cfg(test)]
mod tests;
