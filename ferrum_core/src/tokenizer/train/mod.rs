//! BPE merge learning.
mod counts;
mod docs;
mod merge;
mod reader;

pub(super) use self::merge::merge_pair;

#[cfg(test)]
mod tests;
