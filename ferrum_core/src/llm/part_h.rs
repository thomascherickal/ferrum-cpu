use super::*;

impl LlamaModel {
    /// [`LlamaModel::generate`] that asks `cancelled()` before every prompt token and before
    /// every sampled token, and returns what it has produced so far (nothing, if it was
    /// cancelled while reading the prompt) as soon as it answers `true`. With `|| false` it is
    /// bit-for-bit [`LlamaModel::generate`]. A GUI's Cancel button sets the flag behind it.
    pub fn generate_cancellable(
        &self,
        prompt: &[usize],
        max_new: usize,
        params: &SamplingParams,
        stops: &[usize],
        rng: &mut Rng,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Vec<usize>> {
        self.generate_inner(prompt, max_new, params, stops, rng, cancelled, &mut |_| {
            false
        })
    }

    /// [`LlamaModel::generate`] that hands the tokens generated so far to `stop_after` after
    /// every sampled token that is not in `stops`, and ends the generation (keeping that
    /// token) as soon as it answers `true`: the hook for text-level stop strings, which only
    /// the caller's tokenizer can see. With `|_| false` it is bit-for-bit
    /// [`LlamaModel::generate`].
    pub fn generate_until(
        &self,
        prompt: &[usize],
        max_new: usize,
        params: &SamplingParams,
        stops: &[usize],
        rng: &mut Rng,
        stop_after: &mut dyn FnMut(&[usize]) -> bool,
    ) -> Result<Vec<usize>> {
        self.generate_inner(prompt, max_new, params, stops, rng, &|| false, stop_after)
    }

    /// [`LlamaModel::generate_until`] that also asks `cancelled()` like
    /// [`LlamaModel::generate_cancellable`] (before every prompt and sampled token).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_until_cancellable(
        &self,
        prompt: &[usize],
        max_new: usize,
        params: &SamplingParams,
        stops: &[usize],
        rng: &mut Rng,
        cancelled: &dyn Fn() -> bool,
        stop_after: &mut dyn FnMut(&[usize]) -> bool,
    ) -> Result<Vec<usize>> {
        self.generate_inner(prompt, max_new, params, stops, rng, cancelled, stop_after)
    }
}
