use super::*;

/// [`hand_made`] as GGUF bytes.
pub fn hand_made_bytes() -> Vec<u8> {
    let (emb, tb, ln, head, norm, meta) = hand_made();
    let model = Sequential::new()
        .with(Box::new(emb))
        .with(Box::new(tb))
        .with(Box::new(ln))
        .with(Box::new(head));
    to_bytes(&model, &norm, &meta).unwrap()
}
