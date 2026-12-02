//! GPT-2's byte <-> unicode tables and SentencePiece byte-fallback tokens.
use std::collections::HashMap;

/// Build GPT-2's byte→unicode table (and its inverse). Printable byte ranges map
/// to themselves; the rest map to code points ≥ 256, so every byte is a
/// printable, single-`char` token — the trick that makes byte-level BPE total.
pub(super) fn gpt2_byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::new();
    for b in b'!'..=b'~' {
        bs.push(b);
    }
    for b in 0xA1u8..=0xAC {
        bs.push(b);
    }
    for b in 0xAEu8..=0xFF {
        bs.push(b);
    }
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n: u32 = 0;
    for b in 0u16..256 {
        let b = b as u8;
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut enc = ['\0'; 256];
    for (&b, &c) in bs.iter().zip(cs.iter()) {
        enc[b as usize] = char::from_u32(c).unwrap_or('\u{FFFD}');
    }
    let mut dec = HashMap::with_capacity(256);
    for (b, &c) in enc.iter().enumerate() {
        dec.insert(c, b as u8);
    }
    (enc, dec)
}

/// Parse a SentencePiece byte-fallback token `<0xHH>` into its raw byte.
pub(super) fn parse_byte_token(tok: &str) -> Option<u8> {
    let hex = tok.strip_prefix("<0x")?.strip_suffix('>')?;
    u8::from_str_radix(hex, 16).ok()
}
