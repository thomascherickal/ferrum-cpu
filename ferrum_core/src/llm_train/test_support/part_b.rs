use super::*;

pub(in super::super) fn bits_of(m: &LlamaModel) -> Vec<u32> {
    param_data_ref(m)
        .into_iter()
        .flatten()
        .map(|x| x.to_bits())
        .collect()
}
