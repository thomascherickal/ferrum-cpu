//! The crate-root re-exports (`ferrum_core::X` for every public item users name directly).

pub use crate::activation::Activation;
pub use crate::chat_format::ChatFormat;
pub use crate::dataset::{
    clean_corpus, corpus_stats, gutenberg_bodies, normalize_nfkc, squeeze_spaces, strip_invisible,
    validate_for_training, CleanOptions, CorpusStats,
};
pub use crate::error::{InferError, Result};
pub use crate::fs_atomic::atomic_write;
pub use crate::gguf::{f16_to_f32, Gguf, MetaValue, NumArray, TensorInfo};
pub use crate::gguf_tokenizer::{GgufTokenizer, TokModel};
pub use crate::gguf_write::{llama_gguf_bytes, write_llama_gguf, GgufBuilder, GgufQuant};
pub use crate::layer::{
    ActivationLayer, Embedding, Flatten, KvCache, Layer, LayerNorm, Linear, TransformerBlock,
};
pub use crate::llm::{
    apply_rope, Attention, FeedForward, LlamaBlock, LlamaCache, LlamaConfig, LlamaModel, RmsNorm,
    RopeScaling, RopeType,
};
pub use crate::llm_score::LlamaScore;
pub use crate::llm_train::{apply_checkpoint_weights, FinetuneRun, LlamaTrainer};
pub use crate::loader::{
    from_bytes, from_gguf, gguf_format, gguf_quant, load, save, save_quantized,
    save_quantized_int4, to_bytes, to_bytes_quantized, to_bytes_quantized_int4, to_gguf, QPrec,
};
pub use crate::loss::{mse, softmax_cross_entropy};
pub use crate::meta::{ModelMetadata, Normalizer, TaskType};
pub use crate::model::Sequential;
pub use crate::ops::argmax_rows;
pub use crate::optim::{clip_grad_norm, Adam, LrDecay, LrSchedule, Sgd};
pub use crate::parallel::num_threads;
pub use crate::quant::{fake_quantize_int8, QKind, QWeight, QUANT_MIN_LEN};
pub use crate::rng::Rng;
pub use crate::slm::{
    stream_text_to_token_file, Evaluation, GenStream, Generation, GenerativeSLM, SamplingParams,
    Score, StopReason, TransformerConfig, ValidationConfig, ValidationProgress,
    STREAM_CORPUS_THRESHOLD,
};
pub use crate::stop::{StopCause, StopCondition};
pub use crate::tensor::Tensor;
pub use crate::token_file::{
    is_gguf_file, write_token_file, TokenFile, TokenFileMeta, TokenFileStats, TokenSink,
};
pub use crate::tokenizer::{ByteBpeTokenizer, DOC_SEP, TOK_BOS, TOK_EOS, TOK_PAD, TOK_UNK};
pub use crate::train_transformer::{
    train_transformer_epoch, train_transformer_epoch_threaded, train_transformer_steps,
    CheckpointInfo, StepHook, StepMetrics, TransformerNet,
};
pub use crate::verbose::{clear_log_sink, is_verbose, log_line, set_log_sink, set_verbose};
