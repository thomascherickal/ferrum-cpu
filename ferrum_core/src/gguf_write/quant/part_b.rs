use super::*;

/// llama.cpp-style `general.size_label` for a parameter count: two significant
/// digits below 10 ("1.5B"), whole numbers otherwise ("124M", "507K"). Counts
/// under 1000 are the plain integer; 0 has no label.
pub fn size_label(params: u64) -> Option<String> {
    if params == 0 {
        return None;
    }
    if params < 1000 {
        return Some(params.to_string());
    }
    let units = [(1e3, 'K'), (1e6, 'M'), (1e9, 'B'), (1e12, 'T')];
    let mut i = units.iter().rposition(|&(u, _)| params as f64 >= u)?;
    loop {
        let scaled = params as f64 / units[i].0;
        let r = if scaled < 10.0 {
            (scaled * 10.0).round() / 10.0
        } else {
            scaled.round()
        };
        // 999.6K rounds to 1000K: carry into the next unit.
        if r >= 1000.0 && i + 1 < units.len() {
            i += 1;
            continue;
        }
        let u = units[i].1;
        return Some(if r.fract() == 0.0 {
            format!("{r:.0}{u}")
        } else {
            format!("{r:.1}{u}")
        });
    }
}

/// Decide the on-disk type for one tensor. 1-D tensors (norms, biases) always
/// stay F32. 2-D matrices take `quant`, unless their block axis is not divisible
/// by the block size, in which case they fall back to F16. Returns
/// `(ggml_type, fell_back)`.
pub(crate) fn plan_tensor_type(is_2d: bool, block_axis: usize, quant: GgufQuant) -> (u32, bool) {
    if !is_2d {
        return (GGML_F32, false);
    }
    match quant {
        GgufQuant::F32 => (GGML_F32, false),
        GgufQuant::F16 => (GGML_F16, false),
        q if q.is_kquant() => {
            if block_axis.is_multiple_of(QK_K) {
                (q.ggml_type(), false)
            } else {
                (GGML_F16, true)
            }
        }
        q => {
            if block_axis.is_multiple_of(QK) {
                (q.ggml_type(), false)
            } else {
                (GGML_F16, true)
            }
        }
    }
}
