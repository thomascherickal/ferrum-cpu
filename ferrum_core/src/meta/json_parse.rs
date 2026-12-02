//! The minimal JSON value readers behind `ModelMetadata::from_json`.

pub(super) fn extract<'a>(s: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{}\":", key);
    let start = s.find(&needle)? + needle.len();
    Some(s[start..].trim_start())
}
pub(super) fn str_val(s: &str) -> Option<String> {
    // Strip only the opening quote: `""` is an empty string, not `","…`.
    let s = s.strip_prefix('"')?;
    let end = s.find('"')?;
    Some(s[..end].to_string())
}
pub(super) fn usize_val(s: &str) -> Option<usize> {
    s.split([',', '}']).next()?.trim().parse().ok()
}

pub(super) fn str_arr(s: &str) -> Vec<String> {
    let inner = s.trim_start_matches('[');
    let end = inner.find(']').unwrap_or(inner.len());
    inner[..end]
        .split(',')
        .map(|t| t.trim().trim_matches('"').to_string())
        .filter(|t| !t.is_empty())
        .collect()
}
pub(super) fn f32_pair(s: &str) -> [f32; 2] {
    let inner = s.trim_start_matches('[');
    let end = inner.find(']').unwrap_or(inner.len());
    let parts: Vec<f32> = inner[..end]
        .split(',')
        .filter_map(|t| t.trim().parse().ok())
        .collect();
    [
        parts.first().copied().unwrap_or(0.0),
        parts.get(1).copied().unwrap_or(1.0),
    ]
}
pub(super) fn f32_pairs(s: &str) -> Vec<[f32; 2]> {
    // Parse an outer array of pairs `[[a,b],[c,d],...]` that may be
    // followed by more JSON. Scan from the first `[` (the outer bracket)
    // and stop at its matching close bracket, collecting each inner
    // `[...]` pair. Robust to whitespace and to later arrays in the doc.
    let bytes = s.as_bytes();
    let Some(outer_start) = bytes.iter().position(|&b| b == b'[') else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut pair_start = 0usize;
    for (i, &b) in bytes.iter().enumerate().skip(outer_start) {
        match b {
            b'[' => {
                depth += 1;
                if depth == 2 {
                    pair_start = i; // start of an inner pair
                }
            }
            b']' => {
                if depth == 2 {
                    out.push(f32_pair(&s[pair_start..=i])); // end of pair
                }
                depth -= 1;
                if depth == 0 {
                    break; // outer array closed
                }
            }
            _ => {}
        }
    }
    out
}
