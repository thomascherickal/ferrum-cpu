//! Mock-runtime IPC tests for the failure paths: bad arguments for every command, and each
//! refusal a command makes before or while it works. Tiny hand-built GGUFs stand in for models.

mod arg_table;
mod fixtures;
mod part_args;
mod part_finetune;
mod part_finetune_budget;
mod part_finetune_corpus;
mod part_finetune_models;
mod part_finetune_resume;
mod part_gguf_info;
mod part_gguf_run;
mod part_train;
mod part_train_resume;

/// The fixtures above shape every call in this file; these pin them to the command types.
#[cfg(test)]
mod tests;
