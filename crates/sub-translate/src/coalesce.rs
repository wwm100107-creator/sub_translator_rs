use sub_types::AsrSegment;

pub const DEFAULT_COALESCE_MAX_GAP_MS: u64 = 600;
pub const DEFAULT_COALESCE_MAX_DURATION_MS: u64 = 12_000;
pub const DEFAULT_COALESCE_MAX_CHARS: usize = 160;

const JA_CONTINUATIVE_SUFFIXES: &[&str] = &[
    "けれども",
    "けれど",
    "ながら",
    "のに",
    "けど",
    "から",
    "ので",
    "たり",
    "って",
    "たら",
    "なら",
    "ても",
    "でも",
    "て",
    "で",
    "が",
    "し",
    "と",
    "ば",
    "、",
    ",",
    "・",
];

const TERMINAL_CHARS: &[char] = &['.', '!', '?', '。', '！', '？', '…', '」', '』', '”', '"'];

/// Coalesces adjacent ASR fragments into complete-sentence segments before translation.
///
/// Adjacent non-empty segments with gap `<= max_gap_ms` (default `600ms`) are merged when the
/// preceding segment ends mid-clause (e.g. Japanese continuative particles `て`, `で`, `けど`,
/// `のに`, `から`, `が`, `し`, `ながら`, `たり`, `、`, `,` or any fragment lacking a sentence
/// terminator `.`, `!`, `?`, `。`, `！`, `？`, `…`), provided the merged duration does not exceed
/// `12_000ms` and the merged character length does not exceed `160` characters.
pub fn coalesce_asr_segments(segments: &[AsrSegment], max_gap_ms: u64) -> Vec<AsrSegment> {
    coalesce_asr_segments_with_limits(
        segments,
        max_gap_ms,
        DEFAULT_COALESCE_MAX_DURATION_MS,
        DEFAULT_COALESCE_MAX_CHARS,
    )
}

pub fn coalesce_asr_segments_with_limits(
    segments: &[AsrSegment],
    max_gap_ms: u64,
    max_duration_ms: u64,
    max_chars: usize,
) -> Vec<AsrSegment> {
    let mut cleaned: Vec<AsrSegment> = segments
        .iter()
        .filter_map(|seg| {
            let trimmed = seg.text.trim();
            if trimmed.is_empty() {
                return None;
            }
            let mut copy = seg.clone();
            copy.text = trimmed.to_string();
            if copy.end_ms < copy.start_ms {
                copy.end_ms = copy.start_ms;
            }
            Some(copy)
        })
        .collect();

    if cleaned.is_empty() {
        return Vec::new();
    }

    cleaned.sort_by_key(|s| (s.start_ms, s.end_ms));

    let mut out: Vec<AsrSegment> = Vec::with_capacity(cleaned.len());
    let mut current = cleaned.remove(0);

    for next in cleaned {
        let gap_ms = next.start_ms.saturating_sub(current.end_ms);
        let combined_duration_ms = next
            .end_ms
            .max(current.end_ms)
            .saturating_sub(current.start_ms);

        let should_merge = gap_ms <= max_gap_ms
            && combined_duration_ms <= max_duration_ms
            && ends_mid_clause(&current.text);

        if should_merge {
            let joined = join_segment_texts(&current.text, &next.text);
            if joined.chars().count() <= max_chars {
                current.end_ms = current.end_ms.max(next.end_ms);
                current.text = joined;
                if current.language.trim().is_empty() && !next.language.trim().is_empty() {
                    current.language = next.language;
                }
                current.avg_logprob = avg_opt(current.avg_logprob, next.avg_logprob);
                current.no_speech_prob = max_opt(current.no_speech_prob, next.no_speech_prob);
                current.compression_ratio =
                    max_opt(current.compression_ratio, next.compression_ratio);
                continue;
            }
        }

        out.push(current);
        current = next;
    }

    out.push(current);
    out
}

pub fn ends_mid_clause(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return false;
    }

    if JA_CONTINUATIVE_SUFFIXES
        .iter()
        .any(|suffix| trimmed.ends_with(suffix))
    {
        return true;
    }

    !has_sentence_terminator(trimmed)
}

pub fn has_sentence_terminator(text: &str) -> bool {
    let trimmed = text.trim();
    let Some(last) = trimmed.chars().last() else {
        return false;
    };
    if TERMINAL_CHARS.contains(&last) {
        return true;
    }
    // Handle closing bracket after terminal punctuation, e.g. "そうだよ。)"
    if matches!(last, ')' | '）') {
        return trimmed
            .chars()
            .rev()
            .nth(1)
            .is_some_and(|prev| TERMINAL_CHARS.contains(&prev));
    }
    false
}

fn join_segment_texts(left: &str, right: &str) -> String {
    let l = left.trim_end();
    let r = right.trim_start();
    if l.is_empty() {
        return r.to_string();
    }
    if r.is_empty() {
        return l.to_string();
    }

    let left_last = l.chars().last().unwrap_or(' ');
    let right_first = r.chars().next().unwrap_or(' ');

    if is_cjk_or_ja_punct(left_last) || is_cjk_or_ja_punct(right_first) {
        format!("{l}{r}")
    } else {
        format!("{l} {r}")
    }
}

fn is_cjk_or_ja_punct(ch: char) -> bool {
    matches!(
        ch as u32,
        0x3000..=0x303F // CJK Symbols and Punctuation (、。・「」『』)
            | 0x3040..=0x309F // Hiragana
            | 0x30A0..=0x30FF // Katakana
            | 0x31F0..=0x31FF // Katakana Phonetic Extensions
            | 0x4E00..=0x9FFF // CJK Unified Ideographs
            | 0xFF00..=0xFFEF // Halfwidth and Fullwidth Forms
    )
}

fn avg_opt(a: Option<f32>, b: Option<f32>) -> Option<f32> {
    match (a, b) {
        (Some(x), Some(y)) => Some((x + y) * 0.5),
        (Some(x), None) | (None, Some(x)) => Some(x),
        (None, None) => None,
    }
}

fn max_opt(a: Option<f32>, b: Option<f32>) -> Option<f32> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x.max(y)),
        (Some(x), None) | (None, Some(x)) => Some(x),
        (None, None) => None,
    }
}
