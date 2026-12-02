use super::*;

pub(crate) fn state_strings() -> Vec<String> {
    let mut v: Vec<String> = [
        "",
        ";",
        ",",
        "1,2",
        "256,256",
        "0,0;256,256;257,257;258,258;259,259;260,260;261,261;262,262;263,263;264,264;265,265;266,266;267,267;268,268;269,269;270,270;271,271;272,272;273,273;274,274;275,275;276,276;277,277;278,278;279,279;280,280;281,281;282,282;283,283;284,284;285,285;286,286;287,287;288,288;289,289;290,290;291,291;292,292;293,293;294,294;295,295",
        "4294967295,0",
        "-1,2",
        "a,b",
        "\n",
        "\n,,,",
        "1,1\n<|endoftext|>,<|endoftext|>",
        "\n<|endoftext|>\n<|endoftext|>",
    ]
    .map(String::from)
    .to_vec();
    v.push(format!("{}\n{}", "0,1;".repeat(5000), "x,".repeat(5000)));
    v.push(",".repeat(100_000));
    v.push(";".repeat(100_000));
    v
}

/// Text cleaners: `n * 4` random mixes; a panic is recorded in `failures` and ends the loop.
pub(crate) fn fuzz_text(n: usize, failures: &mut Vec<String>) {
    // Text cleaners: random mixes of invisible / combining / marker / multi-byte pieces.
    let pieces = [
        "a",
        " ",
        "\n",
        "\r\n",
        "\u{feff}",
        "\u{200b}",
        "\u{200d}",
        "\u{301}",
        "\u{ff21}",
        "\u{fb01}",
        "\u{1f600}",
        "\t",
        "é",
        "\u{0}",
        "*** START OF THE PROJECT GUTENBERG EBOOK X ***",
        "*** END OF THE PROJECT GUTENBERG EBOOK X ***",
        "<|endoftext|>",
        "\"",
        "\\",
    ];
    let mut tr = Xs(77);
    for case in 0..n * 4 {
        let text: String = (0..tr.below(60))
            .map(|_| pieces[tr.below(pieces.len())])
            .collect();
        // Fields are drawn in this order; the struct literal evaluates them in the same order.
        let opts = ferrum_core::CleanOptions {
            strip_gutenberg: tr.below(2) == 0,
            lowercase: tr.below(2) == 0,
            collapse_whitespace: tr.below(2) == 0,
            normalize_punctuation: tr.below(2) == 0,
            strip_control_chars: tr.below(2) == 0,
            max_chars: if tr.below(2) == 0 {
                None
            } else {
                Some(tr.below(40))
            },
        };
        if let Err(p) = catch_unwind(AssertUnwindSafe(|| {
            let c = ferrum_core::clean_corpus(&text, &opts);
            let _ = ferrum_core::corpus_stats(&c);
            let _ = ferrum_core::validate_for_training(&c, tr.below(10));
            let _ = ferrum_core::squeeze_spaces(&ferrum_core::strip_invisible(&text));
            let _ = ferrum_core::normalize_nfkc(&text);
            for b in ferrum_core::gutenberg_bodies(&text) {
                let _ = ferrum_core::clean_corpus(b, &opts);
            }
        })) {
            let msg = p.downcast_ref::<String>().cloned().unwrap_or_default();
            failures.push(format!("text case {case} {text:?}: panic: {msg}"));
            break;
        }
    }
}
