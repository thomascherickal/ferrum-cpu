//! Sequential model: an ordered pipeline of layers.
use crate::error::Result;
use crate::layer::Layer;
use crate::tensor::Tensor;
use crate::verbose;

/// An ordered pipeline of boxed [`Layer`]s applied one after another.
pub struct Sequential {
    layers: Vec<Box<dyn Layer>>,
}

impl Sequential {
    /// An empty pipeline.
    pub fn new() -> Self {
        Self { layers: Vec::new() }
    }

    /// Builder form of [`Sequential::push`]: append a layer and return `self`.
    pub fn with(mut self, l: Box<dyn Layer>) -> Self {
        vprintln!("[model::Sequential::with] Adding layer: {}", l.name());
        self.layers.push(l);
        self
    }
    /// Append a layer at the end of the pipeline.
    pub fn push(&mut self, l: Box<dyn Layer>) {
        vprintln!("[model::Sequential::push] Adding layer: {}", l.name());
        self.layers.push(l);
    }

    /// Number of layers.
    pub fn len(&self) -> usize {
        self.layers.len()
    }
    /// `true` when the pipeline has no layers.
    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }
    /// The layers in execution order.
    pub fn layers(&self) -> &[Box<dyn Layer>] {
        &self.layers
    }

    /// Count of distinct trainable parameters across all layers. A weight-tied
    /// head shares the token embedding's values and adds none (see
    /// [`crate::layer::Linear::tied_head`]).
    pub fn num_params(&self) -> usize {
        self.layers.iter().map(|l| l.num_params()).sum()
    }

    /// Run `input` through every layer in order and return the final output.
    pub fn forward(&self, input: &Tensor) -> Result<Tensor> {
        vprintln!(
            "[model::Sequential::forward] input shape={:?}, {} layers",
            input.shape,
            self.layers.len()
        );
        let mut cur = input.clone();
        for (i, l) in self.layers.iter().enumerate() {
            cur = l.forward(&cur)?;
            if verbose::is_verbose() {
                let (vmin, vmax, vmean) = verbose::stats(&cur.data);
                vprintln!("[model::Sequential::forward]   [{}/{}] {} → shape={:?}, stats: min={:.6}, max={:.6}, mean={:.6}",
                    i+1, self.layers.len(), l.name(), cur.shape, vmin, vmax, vmean);
                verbose::check_nan_inf(
                    &cur.data,
                    &format!("Sequential::forward layer[{}] {}", i, l.name()),
                );
            }
        }
        Ok(cur)
    }

    /// One line per layer (index and name) under a header giving the layer count.
    pub fn summary(&self) -> String {
        let mut s = format!("Sequential ({} layers)\n", self.layers.len());
        for (i, l) in self.layers.iter().enumerate() {
            s.push_str(&format!("  [{i}] {}\n", l.name()));
        }
        s
    }
}

impl Default for Sequential {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests;
