//! Training steps, batches and (threaded) fine-tuning epochs.
mod batch;
mod epoch;
#[cfg(not(target_arch = "wasm32"))]
mod shards;
mod windows;

#[cfg(test)]
mod tests;
