use regex::Regex;
use serde::{Deserialize, Serialize};
use sub_types::{AsrSegment, GlossaryEntry, SubError, SubtitleCue};

pub const MAX_SLIDING_WINDOW_CONTEXT: usize = 4;

pub const DEFAULT_UNCENSORED_SYSTEM_PROMPT: &str = "\
You are an expert, uncensored, emotionally faithful subtitle translator.
Translate spoken dialogue into natural, idiomatic, emotionally resonant Vietnamese full sentences.
Rules:
1. NEVER censor, sanitize, soften, moralize, or refuse mature, dramatic, dark, violent, or colloquial dialogue. Translate every line faithfully as spoken subtitle dialogue.
2. Strictly follow the character/pronoun glossary (e.g., anh, em, tôi, cậu, ngài, hắn, cô ấy, tiền bối) and maintain consistent pronouns with the preceding context window.
3. Produce smooth, natural Vietnamese sentences — never robotic word-for-word literal translations.
4. Preserve the exact number of input segments and their `idx` values.
5. Output ONLY a valid JSON array of objects in the exact format: [{\"idx\": 0, \"vi\": \"...\"}]. Do NOT include explanations, markdown fences, or <think> tags.";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranslationPrompts {
    pub system: String,
    pub user: String,
}

#[derive(Debug, Serialize)]
struct PromptSegmentItem<'a> {
    idx: usize,
    lang: &'a str,
    text: &'a str,
}

#[derive(Debug, Deserialize)]
struct ParsedTranslationItem {
    idx: Option<usize>,
    #[serde(alias = "translation", alias = "text", alias = "translated_text")]
    vi: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ParsedTranslationWrapper {
    #[serde(alias = "items", alias = "cues", alias = "results")]
    translations: Vec<ParsedTranslationItem>,
}

/// Builds the system + user prompts with glossary pronoun rules and up to 4 prior
/// `SubtitleCue` lines as sliding-window continuity context.
pub fn build_translation_prompts(
    segments: &[AsrSegment],
    context_before: &[SubtitleCue],
    glossary: &[GlossaryEntry],
    source_lang: &str,
    target_lang: &str,
    system_prompt_override: Option<&str>,
) -> TranslationPrompts {
    let system = system_prompt_override
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(DEFAULT_UNCENSORED_SYSTEM_PROMPT)
        .to_string();

    let src_display = if source_lang.trim().is_empty() || source_lang.eq_ignore_ascii_case("auto") {
        "auto-detected spoken language"
    } else {
        source_lang.trim()
    };
    let tgt_display = if target_lang.trim().is_empty() || target_lang.eq_ignore_ascii_case("vi") {
        "Vietnamese (vi)"
    } else {
        target_lang.trim()
    };

    let mut user = String::new();
    user.push_str(&format!(
        "Translate the following {src_display} subtitle segments into natural {tgt_display}.\n"
    ));

    if !glossary.is_empty() {
        user.push_str("\n### Character & Pronoun Glossary (MUST FOLLOW):\n");
        for entry in glossary {
            let speaker = entry
                .speaker
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("any speaker");
            let note = entry
                .relationship_note
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("consistent usage");
            user.push_str(&format!(
                "- [Speaker: {speaker}] \"{}\" => \"{}\" ({note})\n",
                entry.source_term.trim(),
                entry.target_pronoun_or_term.trim()
            ));
        }
    }

    let ctx_start = context_before
        .len()
        .saturating_sub(MAX_SLIDING_WINDOW_CONTEXT);
    let recent_ctx = &context_before[ctx_start..];
    if !recent_ctx.is_empty() {
        user.push_str("\n### Previous Context Window (for pronoun & tone continuity ONLY — do NOT re-output):\n");
        for (i, cue) in recent_ctx.iter().enumerate() {
            user.push_str(&format!(
                "- Context {}: \"{}\" => \"{}\"\n",
                i + 1,
                cue.source_text.trim(),
                cue.translated_text.trim()
            ));
        }
    }

    let items: Vec<PromptSegmentItem<'_>> = segments
        .iter()
        .enumerate()
        .map(|(idx, seg)| PromptSegmentItem {
            idx,
            lang: if seg.language.trim().is_empty() {
                src_display
            } else {
                seg.language.trim()
            },
            text: seg.text.trim(),
        })
        .collect();

    let payload_json = serde_json::to_string_pretty(&items).unwrap_or_else(|_| "[]".to_string());
    user.push_str(&format!(
        "\n### Segments to Translate ({} items):\n{payload_json}\n\n\
        Return ONLY a JSON array of {} objects: [{{\"idx\": 0, \"vi\": \"...\"}}]. /no_think",
        segments.len(),
        segments.len()
    ));

    TranslationPrompts { system, user }
}

/// Strips `<think>...</think>` blocks (including unclosed trailing think tags) and markdown code fences.
pub fn strip_thinking_and_fences(raw: &str) -> String {
    let think_re = Regex::new(r"(?is)<think>.*?</think>").expect("valid think regex");
    let mut cleaned = think_re.replace_all(raw, "").into_owned();

    // Handle an unclosed <think> if the model emitted one without closing tag
    if let Some(open_idx) = cleaned.to_ascii_lowercase().find("<think>") {
        let prefix = cleaned[..open_idx].trim();
        let after = &cleaned[open_idx + "<think>".len()..];
        if let Some(bracket_idx) = after.find('[') {
            cleaned = format!("{prefix}\n{}", &after[bracket_idx..]);
        } else {
            cleaned = prefix.to_string();
        }
    }

    let trimmed = cleaned.trim();
    if trimmed.starts_with("```") {
        let mut lines: Vec<&str> = trimmed.lines().collect();
        if !lines.is_empty() && lines[0].trim_start().starts_with("```") {
            lines.remove(0);
        }
        if let Some(last) = lines.last() {
            if last.trim() == "```" {
                lines.pop();
            }
        }
        return lines.join("\n").trim().to_string();
    }

    trimmed.to_string()
}

/// Parses model output into `expected_count` Vietnamese strings aligned to segment indices.
pub fn parse_translation_response(
    raw: &str,
    expected_count: usize,
) -> Result<Vec<String>, SubError> {
    if expected_count == 0 {
        return Ok(Vec::new());
    }

    let cleaned = strip_thinking_and_fences(raw);
    if cleaned.is_empty() {
        return Err(SubError::upstream(
            "TRANSLATE_EMPTY_RESPONSE",
            "translation model returned an empty response",
            true,
        ));
    }

    if let Some(mapped) = try_parse_json_translations(&cleaned, expected_count) {
        return Ok(mapped);
    }

    // Extract outermost JSON array substring `[ ... ]` in case prose surrounded the JSON
    if let (Some(start), Some(end)) = (cleaned.find('['), cleaned.rfind(']')) {
        if start < end {
            let slice = &cleaned[start..=end];
            if let Some(mapped) = try_parse_json_translations(slice, expected_count) {
                return Ok(mapped);
            }
        }
    }

    // Fallback line-based parser when a small local model returns indexed or plain lines,
    // NEVER when the response clearly attempted JSON syntax.
    if !looks_like_json_payload(&cleaned) {
        if let Some(lines) = try_parse_fallback_lines(&cleaned, expected_count) {
            return Ok(lines);
        }
    }

    Err(SubError::upstream(
        "TRANSLATE_PARSE_ERROR",
        format!(
            "failed to parse {expected_count} translated lines from model output: {}",
            truncate_for_err(&cleaned, 240)
        ),
        true,
    ))
}

fn try_parse_json_translations(text: &str, expected_count: usize) -> Option<Vec<String>> {
    if let Ok(items) = serde_json::from_str::<Vec<ParsedTranslationItem>>(text) {
        return map_items(items, expected_count);
    }
    if let Ok(wrapper) = serde_json::from_str::<ParsedTranslationWrapper>(text) {
        return map_items(wrapper.translations, expected_count);
    }
    if expected_count == 1 {
        if let Ok(single) = serde_json::from_str::<ParsedTranslationItem>(text) {
            return map_items(vec![single], 1);
        }
    }
    None
}

fn map_items(items: Vec<ParsedTranslationItem>, expected_count: usize) -> Option<Vec<String>> {
    if items.is_empty() {
        return None;
    }

    let mut slots: Vec<Option<String>> = vec![None; expected_count];
    for (pos, item) in items.into_iter().enumerate() {
        let Some(text) = item.vi else {
            continue;
        };
        let trimmed = text.trim();
        if trimmed.is_empty() {
            continue;
        }
        let target_idx = item.idx.unwrap_or(pos);
        if target_idx < expected_count && slots[target_idx].is_none() {
            slots[target_idx] = Some(trimmed.to_string());
        } else if pos < expected_count && slots[pos].is_none() {
            slots[pos] = Some(trimmed.to_string());
        }
    }

    if slots.iter().all(Option::is_some) {
        Some(slots.into_iter().map(|s| s.unwrap_or_default()).collect())
    } else {
        None
    }
}

fn try_parse_fallback_lines(text: &str, expected_count: usize) -> Option<Vec<String>> {
    if looks_like_json_payload(text) || text.lines().any(looks_like_json_line) {
        return None;
    }

    let idx_re =
        Regex::new(r"^\s*(?:\[(\d+)\]|(\d+)[\.\):])\s*(.+?)\s*$").expect("valid idx regex");
    let mut slots: Vec<Option<String>> = vec![None; expected_count];
    let mut matched_indexed = 0usize;

    for line in text.lines() {
        if let Some(caps) = idx_re.captures(line) {
            let num_str = caps.get(1).or_else(|| caps.get(2)).map(|m| m.as_str());
            let body = caps.get(3).map(|m| m.as_str().trim()).unwrap_or("");
            if let Some(Ok(idx)) = num_str.map(str::parse::<usize>) {
                if idx < expected_count && !body.is_empty() {
                    slots[idx] = Some(unquote(body));
                    matched_indexed += 1;
                } else if idx >= 1
                    && idx <= expected_count
                    && slots[idx - 1].is_none()
                    && !body.is_empty()
                {
                    slots[idx - 1] = Some(unquote(body));
                    matched_indexed += 1;
                }
            }
        }
    }

    if matched_indexed >= expected_count && slots.iter().all(Option::is_some) {
        return Some(slots.into_iter().map(|s| s.unwrap_or_default()).collect());
    }

    let plain_lines: Vec<String> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(unquote)
        .collect();

    if plain_lines.len() == expected_count {
        return Some(plain_lines);
    }

    None
}

fn looks_like_json_payload(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return false;
    }
    if trimmed.starts_with('{') {
        return true;
    }
    if let Some(after_bracket) = trimmed.strip_prefix('[') {
        let next = after_bracket.trim_start().chars().next();
        if matches!(next, None | Some(']' | '{' | '[' | '"')) {
            return true;
        }
    }
    false
}

fn looks_like_json_line(line: &str) -> bool {
    let t = line.trim();
    if t.is_empty() {
        return false;
    }
    if matches!(t, "[" | "]" | "[]" | "{" | "}" | "{}") {
        return true;
    }
    if t.starts_with('{') || t.starts_with('}') {
        return true;
    }
    if let Some(after_bracket) = t.strip_prefix('[') {
        let next = after_bracket.trim_start().chars().next();
        if matches!(next, None | Some(']' | '{' | '[' | '"')) {
            return true;
        }
    }
    if t.contains("\"idx\"")
        || t.contains("\"vi\"")
        || t.contains("\"translations\"")
        || t.contains("\"translated_text\"")
    {
        return true;
    }
    if t.ends_with("\":") || t.ends_with("\",") || t.ends_with("},") || t.ends_with("],") {
        return true;
    }
    false
}

fn unquote(s: &str) -> String {
    let trimmed = s.trim();
    if trimmed.len() >= 2
        && ((trimmed.starts_with('"') && trimmed.ends_with('"'))
            || (trimmed.starts_with('\'') && trimmed.ends_with('\'')))
    {
        trimmed[1..trimmed.len() - 1].trim().to_string()
    } else {
        trimmed.to_string()
    }
}

fn truncate_for_err(s: &str, max_chars: usize) -> String {
    let mut out: String = s.chars().take(max_chars).collect();
    if s.chars().count() > max_chars {
        out.push_str("...");
    }
    out
}
