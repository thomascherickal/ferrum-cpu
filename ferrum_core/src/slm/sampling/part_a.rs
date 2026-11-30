use super::*;

/// Decoding controls for generation (I2). Beyond temperature, these add the
/// standard knobs that tame the repetition loops a temperature-only sampler
/// falls into at low temperature:
///
/// - `top_k`: keep only the `k` highest-probability tokens (`0` disables).
/// - `top_p`: nucleus sampling — keep the smallest set of tokens whose
///   cumulative probability reaches `top_p` (`1.0` disables).
/// - `repetition_penalty`: down-weight tokens already present in the recent
///   context (`1.0` disables; typical values 1.05–1.3).
///
/// [`SamplingParams::with_temperature`] reproduces the previous temperature-only
/// behaviour exactly (all other knobs disabled), so `generate(.., temp, ..)` is
/// unchanged.
///
/// `cancel` is a cooperative stop for the decode loops: set the flag (from any
/// thread) and every [`crate::GenerativeSLM`] decode loop, and
/// [`crate::llm::LlamaModel::generate_cancellable`], stops before its next token
/// and returns what it has. It is a plain flag, not a clock, so it works on
/// `wasm32-unknown-unknown`. `Clone` shares the flag, so a stream made from these
/// params still sees it. `PartialEq` ignores it (it is a control, not a setting).
#[derive(Clone, Debug)]
pub struct SamplingParams {
    /// Softmax temperature; `<= 0` selects greedy argmax decoding.
    pub temperature: f32,
    /// Keep only the `top_k` most likely tokens (`0` disables).
    pub top_k: usize,
    /// Nucleus cutoff: smallest token set whose cumulative probability reaches it (`1.0` disables).
    pub top_p: f32,
    /// Penalty applied to recently seen tokens (`1.0` disables).
    pub repetition_penalty: f32,
    /// Cooperative cancel flag, checked once per token (`None`: never cancelled).
    pub cancel: Option<Arc<AtomicBool>>,
}

impl PartialEq for SamplingParams {
    fn eq(&self, o: &Self) -> bool {
        // Destructured, so a new field is a compile error here until it is compared or ignored.
        let Self {
            temperature,
            top_k,
            top_p,
            repetition_penalty,
            cancel: _,
        } = self;
        (temperature, top_k, top_p, repetition_penalty)
            == (&o.temperature, &o.top_k, &o.top_p, &o.repetition_penalty)
    }
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            repetition_penalty: 1.0,
            cancel: None,
        }
    }
}

impl SamplingParams {
    /// Has the `cancel` flag been set?
    pub fn is_cancelled(&self) -> bool {
        self.cancel
            .as_ref()
            .is_some_and(|c| c.load(Ordering::Relaxed))
    }

    /// Temperature-only sampling (top-k / top-p / repetition penalty disabled) —
    /// identical to the pre-I2 sampler.
    pub fn with_temperature(temperature: f32) -> Self {
        Self {
            temperature,
            ..Self::default()
        }
    }
}
