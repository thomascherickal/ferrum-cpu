use super::*;

#[test]
fn tokenizer_state_survives_json_roundtrip() {
    // BPE merge lists ("a,b;c,d;…") must round-trip through the metadata
    // JSON unchanged; a model with no tokenizer keeps an empty string.
    let mut meta = ModelMetadata {
        tokenizer_state: "256,257;258,32;100,200".into(),
        output_dim: 300,
        ..Default::default()
    };
    let back = ModelMetadata::from_json(&meta.to_json()).unwrap();
    assert_eq!(back.tokenizer_state, meta.tokenizer_state);
    assert_eq!(back.output_dim, 300);

    meta.tokenizer_state = String::new();
    let back2 = ModelMetadata::from_json(&meta.to_json()).unwrap();
    assert!(back2.tokenizer_state.is_empty());
}

#[test]
fn empty_string_fields_survive_json_roundtrip() {
    let meta = ModelMetadata {
        dataset_name: String::new(),
        target_name: String::new(),
        ..Default::default()
    };
    let back = ModelMetadata::from_json(&meta.to_json()).unwrap();
    assert_eq!(back.dataset_name, "");
    assert_eq!(back.target_name, "");
    assert_eq!(back.to_json(), meta.to_json());
    // A non-string where a string belongs is treated as absent.
    let json = meta
        .to_json()
        .replace("\"target_name\":\"\"", "\"target_name\":7");
    assert_eq!(ModelMetadata::from_json(&json).unwrap().target_name, "");
}

#[test]
fn pre_bpe_metadata_json_defaults_tokenizer_state_empty() {
    // Older models serialized before the tokenizer_state field must still
    // parse, defaulting to character-level (empty tokenizer state).
    let json = r#"{"dataset_name":"old","task":"transformer_slm","feature_names":[],"feature_ranges":[],"class_names":["61","62"],"target_name":"next_char","target_range":[0.000000,2.000000],"input_dim":4,"output_dim":2}"#;
    let meta = ModelMetadata::from_json(json).unwrap();
    assert!(meta.tokenizer_state.is_empty());
    assert_eq!(meta.output_dim, 2);
    assert_eq!(meta.class_names, vec!["61", "62"]);
}

#[test]
fn task_type_names_roundtrip_and_unknown_is_none() {
    for t in [
        TaskType::Classification,
        TaskType::Regression,
        TaskType::TransformerSLM,
    ] {
        assert_eq!(TaskType::from_str(t.as_str()), Some(t));
    }
    assert_eq!(TaskType::Regression.as_str(), "regression");
    assert_eq!(TaskType::from_str("clustering"), None);
}

#[test]
fn from_json_tolerates_missing_fields_and_rejects_bad_tasks() {
    // A document with only a task: everything else takes its default, and a
    // `feature_ranges` that is not an array yields no ranges.
    let m = ModelMetadata::from_json(r#"{"task":"regression","feature_ranges":5}"#).unwrap();
    assert_eq!(m.task, TaskType::Regression);
    assert!(m.feature_ranges.is_empty());
    assert_eq!((m.input_dim, m.output_dim), (0, 1));
    assert_eq!(m.target_range, [0.0, 1.0]);
    assert!(m.tokenizer_state.is_empty());
    assert!(ModelMetadata::from_json("{}").is_err());
    let e = ModelMetadata::from_json(r#"{"task":"nope"}"#).unwrap_err();
    assert!(e.to_string().contains("unknown task"), "{e}");
}
