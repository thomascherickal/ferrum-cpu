//! `NumArray` -> `MetaValue`.

use super::NumArray;
use crate::gguf::MetaValue;

impl NumArray {
    /// Wrap as a [`MetaValue`]. An empty array becomes `MetaValue::Array(vec![])`,
    /// which is what the reader yields and how the writer has always encoded it.
    pub fn into_meta(self) -> MetaValue {
        if self.is_empty() {
            MetaValue::Array(Vec::new())
        } else {
            MetaValue::Nums(self)
        }
    }
}
