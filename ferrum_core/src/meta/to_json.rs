//! Serialising `ModelMetadata` to compact JSON.
use super::ModelMetadata;

impl ModelMetadata {
    /// Serialise to a compact JSON string (no external deps).
    pub fn to_json(&self) -> String {
        let feat_names = self
            .feature_names
            .iter()
            .map(|n| format!("\"{}\"", n.replace('"', "\\\"")))
            .collect::<Vec<_>>()
            .join(",");
        let feat_ranges = self
            .feature_ranges
            .iter()
            .map(|[lo, hi]| format!("[{lo:.6},{hi:.6}]"))
            .collect::<Vec<_>>()
            .join(",");
        let class_names = self
            .class_names
            .iter()
            .map(|n| format!("\"{}\"", n.replace('"', "\\\"")))
            .collect::<Vec<_>>()
            .join(",");
        let tok_state = self
            .tokenizer_state
            .replace('\\', "\\\\")
            .replace('"', "\\\"");
        format!(
            concat!(
                r#"{{"dataset_name":"{dn}","task":"{task}","feature_names":[{fn_}],"#,
                r#""feature_ranges":[{fr}],"class_names":[{cn}],"#,
                r#""target_name":"{tn}","target_range":[{tlo:.6},{thi:.6}],"#,
                r#""input_dim":{id},"output_dim":{od},"tokenizer_state":"{ts}"}}"#
            ),
            dn = self.dataset_name.replace('"', "\\\""),
            task = self.task.as_str(),
            fn_ = feat_names,
            fr = feat_ranges,
            cn = class_names,
            tn = self.target_name.replace('"', "\\\""),
            tlo = self.target_range[0],
            thi = self.target_range[1],
            id = self.input_dim,
            od = self.output_dim,
            ts = tok_state,
        )
    }
}
