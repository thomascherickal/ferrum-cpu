use super::*;

/// Map a GGUF BPE vocab onto Ferrum's id layout (256 byte tokens in byte
/// order, one token per merge in rank order, then control tokens), so a
/// foreign GPT-2 vocab (which orders its byte tokens differently) loads too.
/// Returns the tokenizer and `perm[ferrum_id] = file_id`.
pub(super) fn ferrum_vocab(
    tokens: &[String],
    merges: &[String],
    types: &[i32],
) -> Result<(ByteBpeTokenizer, Vec<usize>)> {
    if types.len() != tokens.len() {
        return Err(bad(format!(
            "gguf vocab: {} tokens but {} token types",
            tokens.len(),
            types.len()
        )));
    }
    let id: HashMap<&str, usize> = tokens
        .iter()
        .enumerate()
        .map(|(i, t)| (t.as_str(), i))
        .collect();
    let mut used = vec![false; tokens.len()];
    let mut perm = Vec::with_capacity(tokens.len());
    // Tokens never hold a raw space (byte_to_unicode maps it to 'Ġ'), so the
    // merge's single space is the separator and dropping it gives the result.
    let wanted = (0..=255u8)
        .map(|b| byte_to_unicode(b).to_string())
        .chain(merges.iter().map(|m| m.replacen(' ', "", 1)));
    for w in wanted {
        match id.get(w.as_str()) {
            Some(&i) if !used[i] => {
                used[i] = true;
                perm.push(i);
            }
            _ => return Err(bad(format!("gguf vocab: no unique token {w:?}"))),
        }
    }
    perm.extend((0..tokens.len()).filter(|&i| !used[i]));
    let ordered: Vec<String> = perm.iter().map(|&i| tokens[i].clone()).collect();
    let ordered_types: Vec<i32> = perm.iter().map(|&i| types[i]).collect();
    let tok = ByteBpeTokenizer::from_gguf_vocab(&ordered, merges, &ordered_types)?;
    Ok((tok, perm))
}

/// Reorder `ne0`-wide rows: output row `i` is input row `perm[i]`.
pub(super) fn permute_rows(data: &[f32], perm: &[usize], ne0: usize) -> Vec<f32> {
    perm.iter()
        .flat_map(|&i| &data[i * ne0..(i + 1) * ne0])
        .copied()
        .collect()
}
