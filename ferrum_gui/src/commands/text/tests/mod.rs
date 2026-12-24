use super::*;

fn opts(all: bool, max: Option<usize>) -> CleanOpts {
    CleanOpts {
        strip_gutenberg: all,
        lowercase: all,
        collapse_whitespace: all,
        normalize_punctuation: all,
        strip_control_chars: all,
        max_chars: max,
    }
}

const SAMPLE: &str = "\u{feff}Intro\r\n*** START OF THE PROJECT GUTENBERG EBOOK X ***\r\n\
    Hello\u{a0}\u{201c}World\u{201d}   \r\n\r\n\r\n\r\nSecond \u{2014} line\x01  \n\n\n\nThird…\n\
    *** END OF THE PROJECT GUTENBERG EBOOK X ***\nTail";

mod part_a;
mod part_b;
mod part_c;
mod url_guard;
