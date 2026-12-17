use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TranslationTier {
    LocalGguf,
    UserLlmApi,
    TraditionalMt,
}

impl TranslationTier {
    pub fn canonical_warning(self) -> TierWarning {
        canonical_tier_warning(self)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::LocalGguf => "local_gguf",
            Self::UserLlmApi => "user_llm_api",
            Self::TraditionalMt => "traditional_mt",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WarningSeverity {
    Info,
    Warning,
    Critical,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TierWarning {
    pub tier: TranslationTier,
    pub code: String,
    pub severity: WarningSeverity,
    pub title_vi: String,
    pub message_vi: String,
    pub title_en: String,
    pub message_en: String,
    /// ALWAYS `false`: all three translation tiers remain selectable without blocking.
    pub blocks_selection: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UserLlmProvider {
    OpenAi,
    Anthropic,
    Gemini,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TraditionalMtProvider {
    Google,
    Deepl,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "tier", rename_all = "snake_case")]
pub enum TierConfig {
    LocalGguf {
        model_id: Option<String>,
        model_path: Option<String>,
        context_size: Option<u32>,
        system_prompt_override: Option<String>,
    },
    UserLlmApi {
        provider: UserLlmProvider,
        model: String,
        api_key: String,
        base_url: Option<String>,
    },
    TraditionalMt {
        provider: TraditionalMtProvider,
        api_key: Option<String>,
        base_url: Option<String>,
    },
}

impl TierConfig {
    pub fn tier(&self) -> TranslationTier {
        match self {
            Self::LocalGguf { .. } => TranslationTier::LocalGguf,
            Self::UserLlmApi { .. } => TranslationTier::UserLlmApi,
            Self::TraditionalMt { .. } => TranslationTier::TraditionalMt,
        }
    }
}

pub fn canonical_tier_warning(tier: TranslationTier) -> TierWarning {
    match tier {
        TranslationTier::LocalGguf => TierWarning {
            tier: TranslationTier::LocalGguf,
            code: "LOCAL_GGUF_PRIVATE_UNCENSORED".to_string(),
            severity: WarningSeverity::Info,
            title_vi: "AI GGUF cục bộ không kiểm duyệt (Riêng tư & Giàu ngữ cảnh)".to_string(),
            message_vi: "Chạy hoàn toàn cục bộ bằng mô hình GGUF không kiểm duyệt (uncensored/abliterated), kết hợp bảng thuật ngữ nhân vật/đại từ xưng hô và cửa sổ ngữ cảnh trượt để dịch câu tiếng Việt trọn vẹn, giàu cảm xúc. Dữ liệu không rời khỏi máy của bạn.".to_string(),
            title_en: "Local Uncensored GGUF AI (Private & Contextual)".to_string(),
            message_en: "Runs privately on your local machine using an uncensored/abliterated GGUF model with your character/pronoun glossary and sliding-window context to produce polished, emotionally faithful Vietnamese subtitles. No dialogue leaves your machine.".to_string(),
            blocks_selection: false,
        },
        TranslationTier::UserLlmApi => TierWarning {
            tier: TranslationTier::UserLlmApi,
            code: "USER_LLM_API_CENSORSHIP_RATE_PRIVACY".to_string(),
            severity: WarningSeverity::Warning,
            title_vi: "API LLM bên thứ ba: Cảnh báo kiểm duyệt, giới hạn tốc độ & quyền riêng tư".to_string(),
            message_vi: "Cảnh báo khi dùng API LLM bên ngoài: (1) Bộ lọc an toàn / kiểm duyệt của nhà cung cấp có thể từ chối hoặc làm nhạt lời thoại nhạy cảm/kịch tính; (2) Giới hạn tốc độ API (rate limit) hoặc tăng độ trễ có thể làm chậm tiến trình đệm trước; (3) Quyền riêng tư dữ liệu bên ngoài — lời thoại và ngữ cảnh sẽ rời khỏi máy cục bộ để gửi tới máy chủ bên thứ ba.".to_string(),
            title_en: "User LLM API: Safety Filters, Rate Limits & Data Privacy Warning".to_string(),
            message_en: "Warning for external LLM APIs: (1) Provider safety filters and censorship may refuse or sanitize mature or dramatic dialogue; (2) API rate limits and latency spikes can stall lookahead buffering; (3) External data privacy risk — dialogue and context leave your local machine to the third-party provider.".to_string(),
            blocks_selection: false,
        },
        TranslationTier::TraditionalMt => TierWarning {
            tier: TranslationTier::TraditionalMt,
            code: "TRADITIONAL_MT_LITERAL_SOULLESS".to_string(),
            severity: WarningSeverity::Warning,
            title_vi: "Dịch máy truyền thống (Không bị chặn — Dịch sát nghĩa, thiếu cảm xúc)".to_string(),
            message_vi: "Lưu ý: Google Translate / DeepL KHÔNG bị chặn và vẫn luôn có thể chọn dùng, nhưng dịch word-by-word hoặc từng câu rời rạc không có ngữ cảnh nhân vật/mối quan hệ. Phụ đề tiếng Việt có thể dịch sát nghĩa, vô hồn, cứng nhắc, sai đại từ xưng hô hoặc tối nghĩa.".to_string(),
            title_en: "Traditional MT Fallback (Not Blocked — Literal & Non-Contextual)".to_string(),
            message_en: "Notice: Traditional MT (Google Translate / DeepL) is NOT blocked and remains selectable, but it translates word-by-word or in isolated sentences without character/relationship context. Vietnamese subtitles may be literal, soulless, stiff, use wrong pronouns, or become nonsensical.".to_string(),
            blocks_selection: false,
        },
    }
}

pub fn all_tier_warnings() -> Vec<TierWarning> {
    vec![
        canonical_tier_warning(TranslationTier::LocalGguf),
        canonical_tier_warning(TranslationTier::UserLlmApi),
        canonical_tier_warning(TranslationTier::TraditionalMt),
    ]
}
