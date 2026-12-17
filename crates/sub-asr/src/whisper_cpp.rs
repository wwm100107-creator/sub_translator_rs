use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use serde::Deserialize;
use sub_audio::PCM_SAMPLE_RATE_HZ;
use sub_types::{AsrSegment, SubError, TimeRangeMs};
use tokio::process::Command;

use crate::engine::{align_and_filter_segments, slice_vad_speech_ranges, AsrEngine};

pub const DEFAULT_WHISPER_CPP_TIMEOUT: Duration = Duration::from_secs(60);

static TEMP_WAV_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone)]
pub struct WhisperCppConfig {
    pub cli_exe: PathBuf,
    pub model_path: PathBuf,
    pub model_id: String,
    pub tmp_dir: PathBuf,
    pub request_timeout: Duration,
    /// Optional arguments inserted before `-m` (e.g. a Python script path when running a mock CLI in tests).
    pub extra_prefix_args: Vec<String>,
}

impl WhisperCppConfig {
    pub fn new(cli_exe: PathBuf, model_path: PathBuf, tmp_dir: PathBuf) -> Self {
        let model_id = model_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("whisper.cpp")
            .to_string();
        Self {
            cli_exe,
            model_path,
            model_id,
            tmp_dir,
            request_timeout: DEFAULT_WHISPER_CPP_TIMEOUT,
            extra_prefix_args: Vec::new(),
        }
    }
}

#[derive(Debug, Deserialize)]
struct WhisperCppJsonOutput {
    #[serde(default)]
    result: Option<WhisperCppResultMeta>,
    #[serde(default)]
    transcription: Vec<WhisperCppTranscriptionItem>,
}

#[derive(Debug, Deserialize)]
struct WhisperCppResultMeta {
    #[serde(default)]
    language: Option<String>,
}

#[derive(Debug, Deserialize)]
struct WhisperCppTranscriptionItem {
    #[serde(default)]
    offsets: Option<WhisperCppOffsets>,
    #[serde(default)]
    text: String,
}

#[derive(Debug, Deserialize)]
struct WhisperCppOffsets {
    from: u64,
    to: u64,
}

struct TempWavGuard(PathBuf);

impl Drop for TempWavGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Optional external `whisper.cpp` CLI adapter (`whisper-cli.exe --no-context -of - -oj`).
pub struct WhisperCppAdapter {
    config: WhisperCppConfig,
}

impl WhisperCppAdapter {
    pub fn new(config: WhisperCppConfig) -> Self {
        Self { config }
    }

    pub fn config(&self) -> &WhisperCppConfig {
        &self.config
    }

    fn validate_binaries(&self) -> Result<(), SubError> {
        if !self.config.cli_exe.is_file() {
            return Err(SubError::unavailable(
                "WHISPER_CPP_CLI_MISSING",
                format!(
                    "whisper-cli executable not found at '{}'",
                    self.config.cli_exe.display()
                ),
                false,
            ));
        }
        if !self.config.model_path.is_file() {
            return Err(SubError::not_found(
                "WHISPER_CPP_MODEL_MISSING",
                format!(
                    "whisper.cpp model file not found at '{}'",
                    self.config.model_path.display()
                ),
            ));
        }
        Ok(())
    }

    async fn run_cli_on_wav(
        &self,
        wav_path: &Path,
        language: &str,
    ) -> Result<Vec<AsrSegment>, SubError> {
        let lang_arg = normalize_whisper_cpp_language(language);

        let mut cmd = Command::new(&self.config.cli_exe);
        for extra in &self.config.extra_prefix_args {
            cmd.arg(extra);
        }
        cmd.arg("-m")
            .arg(&self.config.model_path)
            .arg("--no-context")
            .arg("-l")
            .arg(lang_arg)
            .arg("-of")
            .arg("-")
            .arg("-oj")
            .arg("-f")
            .arg(wav_path)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        #[cfg(windows)]
        {
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        let output = tokio::time::timeout(self.config.request_timeout, cmd.output())
            .await
            .map_err(|_| {
                SubError::timeout(
                    "WHISPER_CPP_TIMEOUT",
                    format!(
                        "whisper-cli timed out after {}s",
                        self.config.request_timeout.as_secs()
                    ),
                )
            })?
            .map_err(|err| {
                if err.kind() == std::io::ErrorKind::NotFound {
                    SubError::unavailable(
                        "WHISPER_CPP_CLI_MISSING",
                        format!("failed to launch whisper-cli: {err}"),
                        false,
                    )
                } else {
                    SubError::upstream(
                        "WHISPER_CPP_SPAWN_FAILED",
                        format!("failed to run whisper-cli: {err}"),
                        true,
                    )
                }
            })?;

        if !output.status.success() {
            let stderr_text = String::from_utf8_lossy(&output.stderr);
            return Err(SubError::upstream(
                "WHISPER_CPP_FAILED",
                format!(
                    "whisper-cli exited with {}: {}",
                    output.status,
                    stderr_text.trim()
                ),
                true,
            ));
        }

        let stdout_text = String::from_utf8_lossy(&output.stdout);
        parse_whisper_cpp_json(&stdout_text, lang_arg)
    }
}

#[async_trait]
impl AsrEngine for WhisperCppAdapter {
    async fn transcribe_chunk(
        &self,
        pcm_16k: &[f32],
        speech_ranges: &[TimeRangeMs],
        chunk_offset_ms: u64,
        language: &str,
    ) -> Result<Vec<AsrSegment>, SubError> {
        if speech_ranges.is_empty() {
            return Ok(Vec::new());
        }

        let slices = slice_vad_speech_ranges(pcm_16k, speech_ranges);
        if slices.is_empty() {
            return Ok(Vec::new());
        }

        self.validate_binaries()?;
        std::fs::create_dir_all(&self.config.tmp_dir)?;

        let mut all_segments = Vec::new();
        for slice in slices {
            let seq = TEMP_WAV_SEQ.fetch_add(1, Ordering::Relaxed);
            let wav_path = self.config.tmp_dir.join(format!(
                "whisper_cpp_slice_{}_{}.wav",
                std::process::id(),
                seq
            ));
            let _guard = TempWavGuard(wav_path.clone());
            write_pcm16_wav(&wav_path, slice.pcm)?;

            let local_segments = self.run_cli_on_wav(&wav_path, language).await?;
            all_segments.extend(align_and_filter_segments(
                local_segments,
                slice.range,
                chunk_offset_ms,
                slice.rms,
            ));
        }

        all_segments.sort_by_key(|s| (s.start_ms, s.end_ms));
        Ok(all_segments)
    }

    fn model_id(&self) -> &str {
        &self.config.model_id
    }

    async fn warmup(&self) -> Result<(), SubError> {
        self.validate_binaries()
    }
}

pub fn parse_whisper_cpp_json(
    raw_json: &str,
    fallback_lang: &str,
) -> Result<Vec<AsrSegment>, SubError> {
    let parsed: WhisperCppJsonOutput = serde_json::from_str(raw_json.trim()).map_err(|err| {
        SubError::upstream(
            "WHISPER_CPP_BAD_JSON",
            format!("invalid JSON output from whisper-cli: {err}"),
            false,
        )
    })?;

    let lang = parsed
        .result
        .and_then(|r| r.language)
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| fallback_lang.to_string());

    let segments = parsed
        .transcription
        .into_iter()
        .filter_map(|item| {
            let offsets = item.offsets?;
            let start_ms = offsets.from;
            let end_ms = offsets.to.max(start_ms);
            Some(AsrSegment {
                start_ms,
                end_ms,
                language: lang.clone(),
                text: item.text.trim().to_string(),
                avg_logprob: None,
                no_speech_prob: None,
                compression_ratio: None,
            })
        })
        .collect();

    Ok(segments)
}

fn normalize_whisper_cpp_language(language: &str) -> &str {
    let trimmed = language.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
        "auto"
    } else {
        trimmed
    }
}

fn write_pcm16_wav(path: &Path, samples: &[f32]) -> Result<(), SubError> {
    let sample_rate = PCM_SAMPLE_RATE_HZ as u32;
    let num_channels: u16 = 1;
    let bits_per_sample: u16 = 16;
    let byte_rate = sample_rate * u32::from(num_channels) * u32::from(bits_per_sample / 8);
    let block_align = num_channels * (bits_per_sample / 8);
    let data_bytes_len = (samples.len() as u32).saturating_mul(2);
    let riff_size = 36_u32.saturating_add(data_bytes_len);

    let mut buf = Vec::with_capacity(44 + data_bytes_len as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&riff_size.to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16_u32.to_le_bytes());
    buf.extend_from_slice(&1_u16.to_le_bytes()); // PCM
    buf.extend_from_slice(&num_channels.to_le_bytes());
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&byte_rate.to_le_bytes());
    buf.extend_from_slice(&block_align.to_le_bytes());
    buf.extend_from_slice(&bits_per_sample.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes_len.to_le_bytes());

    for &s in samples {
        let clamped = if s.is_finite() {
            s.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let i16_val = (clamped * 32767.0).round() as i16;
        buf.extend_from_slice(&i16_val.to_le_bytes());
    }

    std::fs::write(path, buf)?;
    Ok(())
}
