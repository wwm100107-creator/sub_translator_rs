use serde::{Deserialize, Serialize};

use crate::tier::TranslationTier;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AsrSegment {
    pub start_ms: u64,
    pub end_ms: u64,
    pub language: String,
    pub text: String,
    pub avg_logprob: Option<f32>,
    pub no_speech_prob: Option<f32>,
    pub compression_ratio: Option<f32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubtitleCue {
    pub id: String,
    pub media_id: String,
    pub start_ms: u64,
    pub end_ms: u64,
    pub source_lang: String,
    pub source_text: String,
    pub translated_text: String,
    pub tier: TranslationTier,
    pub warning_code: Option<String>,
    pub is_partial: bool,
}

impl SubtitleCue {
    /// Computes a deterministic BLAKE3 identifier from `(media_id, start_ms, end_ms, tier)`.
    pub fn compute_id(media_id: &str, start_ms: u64, end_ms: u64, tier: TranslationTier) -> String {
        let mut hasher = blake3::Hasher::new();
        hasher.update(&(media_id.len() as u64).to_le_bytes());
        hasher.update(media_id.as_bytes());
        hasher.update(&start_ms.to_le_bytes());
        hasher.update(&end_ms.to_le_bytes());
        let tier_str = tier.as_str();
        hasher.update(&(tier_str.len() as u64).to_le_bytes());
        hasher.update(tier_str.as_bytes());
        hasher.finalize().to_hex().to_string()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TimeRangeMs {
    pub start_ms: u64,
    pub end_ms: u64,
}

impl TimeRangeMs {
    pub fn new(start_ms: u64, end_ms: u64) -> Self {
        Self { start_ms, end_ms }
    }

    pub fn is_empty(&self) -> bool {
        self.start_ms >= self.end_ms
    }

    pub fn duration_ms(&self) -> u64 {
        self.end_ms.saturating_sub(self.start_ms)
    }

    /// Returns the overflow-safe midpoint `(start_ms + end_ms) / 2` (or `start_ms` if inverted).
    pub fn midpoint_ms(&self) -> u64 {
        if self.end_ms <= self.start_ms {
            self.start_ms
        } else {
            self.start_ms + (self.end_ms - self.start_ms) / 2
        }
    }

    /// Checks whether two half-open intervals `[start_ms, end_ms)` intersect.
    pub fn overlaps(&self, other: &Self) -> bool {
        !self.is_empty()
            && !other.is_empty()
            && self.start_ms < other.end_ms
            && other.start_ms < self.end_ms
    }

    /// Merges overlapping or contiguous (`next.start_ms <= cur.end_ms`) non-empty ranges.
    pub fn merge_ranges(ranges: &[Self]) -> Vec<Self> {
        let mut sorted: Vec<Self> = ranges.iter().copied().filter(|r| !r.is_empty()).collect();
        if sorted.is_empty() {
            return Vec::new();
        }
        sorted.sort_by_key(|r| (r.start_ms, r.end_ms));

        let mut merged = Vec::with_capacity(sorted.len());
        let mut current = sorted[0];
        for next in sorted.into_iter().skip(1) {
            if next.start_ms <= current.end_ms {
                current.end_ms = current.end_ms.max(next.end_ms);
            } else {
                merged.push(current);
                current = next;
            }
        }
        merged.push(current);
        merged
    }
}
