//! Kaggle credential resolution and standard Base64 / Basic auth encoding.

use std::path::Path;

#[derive(Clone, Debug, PartialEq)]
pub struct KaggleCreds {
    pub username: String,
    pub key: String,
}

/// Minimal parser for `~/.kaggle/kaggle.json` (`{"username":"..","key":".."}`),
/// using `serde_json` (already a dependency).
pub fn parse_kaggle_json(s: &str) -> Option<KaggleCreds> {
    let v: serde_json::Value = serde_json::from_str(s).ok()?;
    let username = v.get("username")?.as_str()?.to_string();
    let key = v.get("key")?.as_str()?.to_string();
    if username.is_empty() || key.is_empty() {
        return None;
    }
    Some(KaggleCreds { username, key })
}

/// Resolve Kaggle credentials from the environment, then from
/// `~/.kaggle/kaggle.json`.
pub fn kaggle_creds() -> Option<KaggleCreds> {
    kaggle_creds_from(|name| std::env::var(name).ok())
}

/// [`kaggle_creds`] over any environment lookup, so tests need not touch the real one.
pub(super) fn kaggle_creds_from(env: impl Fn(&str) -> Option<String>) -> Option<KaggleCreds> {
    if let (Some(username), Some(key)) = (env("KAGGLE_USERNAME"), env("KAGGLE_KEY")) {
        if !username.is_empty() && !key.is_empty() {
            return Some(KaggleCreds { username, key });
        }
    }
    let home = env("HOME").or_else(|| env("USERPROFILE"))?;
    let path = Path::new(&home).join(".kaggle").join("kaggle.json");
    let s = std::fs::read_to_string(path).ok()?;
    parse_kaggle_json(&s)
}

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Standard base64 with padding.
pub fn base64_encode(input: &[u8]) -> String {
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(B64[(n >> 18) as usize & 63] as char);
        out.push(B64[(n >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 {
            B64[(n >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            B64[n as usize & 63] as char
        } else {
            '='
        });
    }
    out
}

pub(super) fn basic_auth_header(user: &str, key: &str) -> String {
    format!(
        "Basic {}",
        base64_encode(format!("{user}:{key}").as_bytes())
    )
}

#[cfg(test)]
mod tests;
