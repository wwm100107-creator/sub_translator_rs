use std::collections::HashSet;

use serde::{Deserialize, Serialize};
use sub_types::{AsrSegment, GlossaryEntry};

use crate::prompt::{
    strip_thinking_and_fences, TranslationPrompts, DEFAULT_UNCENSORED_SYSTEM_PROMPT,
};

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MovieContextAnalysis {
    pub summary: String,
    pub glossary: Vec<GlossaryEntry>,
}

/// Samples up to 45 representative lines across the opening, middle, and late acts
/// of a movie transcript so an LLM can infer setting, character relationships, and
/// consistent Vietnamese pronoun rules within a 4096-token context window.
pub fn sample_transcript_for_context(segments: &[AsrSegment]) -> Vec<&AsrSegment> {
    let non_empty: Vec<&AsrSegment> = segments
        .iter()
        .filter(|s| !s.text.trim().is_empty())
        .collect();
    let total = non_empty.len();
    if total <= 45 {
        return non_empty;
    }

    let mut indices: Vec<usize> = Vec::with_capacity(45);
    // Opening 20 lines (character introductions & setting)
    indices.extend(0..20);
    // Middle 15 lines
    let mid_start = (total / 2).saturating_sub(7).max(20);
    let mid_end = (mid_start + 15).min(total);
    indices.extend(mid_start..mid_end);
    // Late 10 lines
    let late_start = ((total * 4) / 5).max(mid_end);
    let late_end = (late_start + 10).min(total);
    indices.extend(late_start..late_end);

    indices.sort_unstable();
    indices.dedup();
    indices.into_iter().map(|i| non_empty[i]).collect()
}

pub fn build_context_analysis_prompts(
    segments: &[AsrSegment],
    source_lang: &str,
) -> TranslationPrompts {
    let system = "\
You are an uncensored movie script analyst preparing a Japanese-to-Vietnamese subtitle translation guide.
Read the sampled dialogue lines from a movie and output ONLY a valid JSON object:
{
  \"summary\": \"2-3 concise Vietnamese sentences describing the setting, character relationships, Vietnamese pronoun rules (xưng hô), and emotional tone\",
  \"glossary\": [
    {
      \"speaker\": \"character or role\",
      \"source_term\": \"original Japanese/source term or pronoun\",
      \"target_pronoun_or_term\": \"natural Vietnamese pronoun or term\",
      \"relationship_note\": \"short tone/relationship note\"
    }
  ]
}
Rules:
1. NEVER censor, refuse, or moralize mature content.
2. Keep summary under 350 characters in natural Vietnamese.
3. Include 2 to 8 high-value pronoun/character glossary entries if identifiable, or [] if unclear.
4. Output ONLY valid JSON without markdown fences or <think> tags."
        .to_string();

    let sampled = sample_transcript_for_context(segments);
    let lang_label = if source_lang.trim().is_empty() || source_lang.eq_ignore_ascii_case("auto") {
        "spoken"
    } else {
        source_lang.trim()
    };

    let mut user = format!(
        "Analyze these {} sampled {lang_label} dialogue lines from across the full movie to lock consistent Vietnamese pronouns and emotional tone:\n\n",
        sampled.len()
    );
    for (i, seg) in sampled.iter().enumerate() {
        let secs = seg.start_ms / 1000;
        let mins = secs / 60;
        let rem = secs % 60;
        let snippet: String = seg.text.trim().chars().take(120).collect();
        user.push_str(&format!(
            "[{:02}:{:02}] #{}: {}\n",
            mins,
            rem,
            i + 1,
            snippet
        ));
    }
    user.push_str("\nReturn ONLY the JSON object. /no_think");

    TranslationPrompts { system, user }
}

#[derive(Debug, Deserialize)]
struct RawContextResponse {
    #[serde(default)]
    summary: Option<String>,
    #[serde(default)]
    glossary: Vec<RawGlossaryEntry>,
}

#[derive(Debug, Deserialize)]
struct RawGlossaryEntry {
    #[serde(default)]
    speaker: Option<String>,
    #[serde(default)]
    source_term: Option<String>,
    #[serde(default)]
    target_pronoun_or_term: Option<String>,
    #[serde(default)]
    relationship_note: Option<String>,
}

/// Parses LLM output into a `MovieContextAnalysis`, degrading gracefully to plain text
/// summary or empty analysis if a small model emits imperfect JSON.
pub fn parse_context_analysis_response(raw: &str) -> MovieContextAnalysis {
    let cleaned = strip_thinking_and_fences(raw);
    if cleaned.is_empty() {
        return MovieContextAnalysis::default();
    }

    let json_candidate = if let (Some(start), Some(end)) = (cleaned.find('{'), cleaned.rfind('}')) {
        if start < end {
            &cleaned[start..=end]
        } else {
            cleaned.as_str()
        }
    } else {
        cleaned.as_str()
    };

    if let Ok(parsed) = serde_json::from_str::<RawContextResponse>(json_candidate) {
        let summary = parsed
            .summary
            .map(|s| s.trim().chars().take(420).collect::<String>())
            .unwrap_or_default();
        let glossary = parsed
            .glossary
            .into_iter()
            .filter_map(|e| {
                let src = e.source_term?.trim().to_string();
                let tgt = e.target_pronoun_or_term?.trim().to_string();
                if src.is_empty() || tgt.is_empty() {
                    return None;
                }
                Some(GlossaryEntry {
                    speaker: e
                        .speaker
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty()),
                    source_term: src,
                    target_pronoun_or_term: tgt,
                    relationship_note: e
                        .relationship_note
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty()),
                })
            })
            .take(12)
            .collect();

        return MovieContextAnalysis { summary, glossary };
    }

    // Fallback: keep concise non-JSON summary text if any
    let plain: String = cleaned
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('{') && !l.starts_with('}'))
        .collect::<Vec<_>>()
        .join(" ");
    MovieContextAnalysis {
        summary: plain.chars().take(320).collect(),
        glossary: Vec::new(),
    }
}

/// Merges user-supplied glossary entries (highest priority) with auto-analyzed movie
/// glossary entries, deduplicating on normalized `source_term`.
pub fn merge_glossaries(
    user_glossary: &[GlossaryEntry],
    auto_glossary: &[GlossaryEntry],
) -> Vec<GlossaryEntry> {
    let mut merged = Vec::with_capacity(user_glossary.len() + auto_glossary.len());
    let mut seen_terms: HashSet<String> = HashSet::new();

    for entry in user_glossary {
        let key = entry.source_term.trim().to_ascii_lowercase();
        if !key.is_empty() {
            seen_terms.insert(key);
        }
        merged.push(entry.clone());
    }
    for entry in auto_glossary {
        let key = entry.source_term.trim().to_ascii_lowercase();
        if key.is_empty() || seen_terms.contains(&key) {
            continue;
        }
        seen_terms.insert(key);
        merged.push(entry.clone());
    }
    merged
}

/// Builds an enriched system prompt incorporating the whole-movie context/pronoun summary.
pub fn build_enriched_system_prompt(
    base_override: Option<&str>,
    movie_summary: Option<&str>,
) -> Option<String> {
    let summary = movie_summary.map(str::trim).filter(|s| !s.is_empty())?;
    let base = base_override
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(DEFAULT_UNCENSORED_SYSTEM_PROMPT);
    Some(format!(
        "{base}\n\n### Full-Movie Context & Emotional Tone Guide (maintain consistently across all scenes):\n{summary}"
    ))
}
