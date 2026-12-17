use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GlossaryEntry {
    pub speaker: Option<String>,
    pub source_term: String,
    pub target_pronoun_or_term: String,
    pub relationship_note: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GlossaryDocument {
    pub id: String,
    pub entries: Vec<GlossaryEntry>,
}

fn feed_opt_str(hasher: &mut blake3::Hasher, value: Option<&str>) {
    match value {
        Some(s) => {
            hasher.update(&[1]);
            hasher.update(&(s.len() as u64).to_le_bytes());
            hasher.update(s.as_bytes());
        }
        None => {
            hasher.update(&[0]);
        }
    }
}

fn feed_str(hasher: &mut blake3::Hasher, value: &str) {
    hasher.update(&(value.len() as u64).to_le_bytes());
    hasher.update(value.as_bytes());
}

/// Computes a deterministic BLAKE3 hex hash for a slice of glossary entries.
/// Order-independent so identical glossaries produce identical cache keys.
pub fn glossary_hash(entries: &[GlossaryEntry]) -> String {
    let mut normalized: Vec<&GlossaryEntry> = entries.iter().collect();
    normalized.sort_by(|a, b| {
        a.source_term
            .cmp(&b.source_term)
            .then_with(|| a.target_pronoun_or_term.cmp(&b.target_pronoun_or_term))
            .then_with(|| a.speaker.cmp(&b.speaker))
            .then_with(|| a.relationship_note.cmp(&b.relationship_note))
    });

    let mut hasher = blake3::Hasher::new();
    hasher.update(&(normalized.len() as u64).to_le_bytes());
    for entry in normalized {
        feed_opt_str(&mut hasher, entry.speaker.as_deref());
        feed_str(&mut hasher, &entry.source_term);
        feed_str(&mut hasher, &entry.target_pronoun_or_term);
        feed_opt_str(&mut hasher, entry.relationship_note.as_deref());
    }
    hasher.finalize().to_hex().to_string()
}
