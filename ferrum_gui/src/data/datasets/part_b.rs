use super::*;

/// The curated catalog of small, CPU-friendly text datasets.
pub fn catalog() -> Vec<DatasetEntry> {
    vec![
        e(
            "tinystories-valid",
            "TinyStories (validation)",
            "huggingface",
            "Short synthetic children's stories — ideal tiny LM corpus.",
            20,
            "roneneldan/TinyStories",
            "TinyStories-valid.txt",
            "text",
        ),
        e(
            "tinystories-v2-valid",
            "TinyStories V2 GPT-4 (validation)",
            "huggingface",
            "GPT-4-generated TinyStories, validation split.",
            22,
            "roneneldan/TinyStories",
            "TinyStoriesV2-GPT4-valid.txt",
            "text",
        ),
        e(
            "wikitext2-raw-train",
            "WikiText-2 (raw, train)",
            "huggingface",
            "Lightly-processed Wikipedia text; a classic small LM benchmark.",
            12,
            "mindchain/wikitext2",
            "wikitext-2-raw/wiki.train.raw",
            "text",
        ),
        e(
            "shakespeare-plays",
            "Shakespeare Plays",
            "kaggle",
            "All of Shakespeare's plays as lines of dialogue.",
            10,
            "kingburrito666/shakespeare-plays",
            "Shakespeare_data.csv",
            "csv",
        ),
        e(
            "poetry-foundation",
            "Poetry Foundation Poems",
            "kaggle",
            "~13k English poems — compact, stylistically rich corpus.",
            6,
            "tgdivy/poetry-foundation-poems",
            "PoetryFoundationData.csv",
            "csv",
        ),
    ]
}

/// The catalog filtered to entries within the CPU size budget.
pub fn cpu_catalog() -> Vec<DatasetEntry> {
    catalog()
        .into_iter()
        .filter(|d| d.approx_mb <= CPU_MAX_MB)
        .collect()
}

/// List the curated, CPU-sized datasets available to download.
#[tauri::command]
pub fn list_datasets() -> Vec<DatasetEntry> {
    cpu_catalog()
}

pub(super) const NEEDS_KAGGLE_CREDS: &str =
    "Kaggle needs credentials: set KAGGLE_USERNAME and KAGGLE_KEY, \
     or place kaggle.json in ~/.kaggle/";
