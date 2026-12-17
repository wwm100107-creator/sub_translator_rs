use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use sub_audio::{encode_f32le_base64, PCM_SAMPLE_RATE_HZ};
use sub_config::{AppConfig, ModelDiscovery};
use sub_device::{DeviceManager, EngineKind};
use sub_types::{ActiveDevice, AsrSegment, EngineHealth, SubError, TimeRangeMs};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, BufWriter};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::Mutex;
use tracing::{debug, info, warn};

use crate::engine::{align_and_filter_segments, slice_vad_speech_ranges, AsrEngine};

pub const DEFAULT_ASR_REQUEST_TIMEOUT: Duration = Duration::from_secs(60);
pub const DEFAULT_ASR_WARMUP_TIMEOUT: Duration = Duration::from_secs(90);
pub const DEFAULT_MAX_RESTART_ATTEMPTS: u32 = 3;

#[derive(Debug, Clone)]
pub struct FasterWhisperConfig {
    pub python_exe: PathBuf,
    pub worker_script: PathBuf,
    pub model_ja: String,
    pub model_multi: String,
    pub model_fast: String,
    pub use_fast_for_multi: bool,
    pub model_discovery: ModelDiscovery,
    pub request_timeout: Duration,
    pub warmup_timeout: Duration,
    pub max_restart_attempts: u32,
}

impl FasterWhisperConfig {
    pub fn from_app_config(config: &AppConfig) -> Option<Self> {
        let worker_script = discover_asr_worker_script()?;
        let model_discovery = config.discover_models();
        Some(Self {
            python_exe: config.python_exe.clone(),
            worker_script,
            model_ja: config.asr_default_model_ja.clone(),
            model_multi: config.asr_default_model_multi.clone(),
            model_fast: config.asr_fast_model.clone(),
            use_fast_for_multi: false,
            model_discovery,
            request_timeout: DEFAULT_ASR_REQUEST_TIMEOUT,
            warmup_timeout: DEFAULT_ASR_WARMUP_TIMEOUT,
            max_restart_attempts: DEFAULT_MAX_RESTART_ATTEMPTS,
        })
    }

    /// Convenience constructor for tests using a single fast model (e.g. `Systran/faster-whisper-small`).
    pub fn with_single_model(config: &AppConfig, model_id: impl Into<String>) -> Option<Self> {
        let mut cfg = Self::from_app_config(config)?;
        let id = model_id.into();
        cfg.model_ja = id.clone();
        cfg.model_multi = id.clone();
        cfg.model_fast = id;
        Some(cfg)
    }
}

/// Discovers `workers/asr_worker.py` relative to the current directory, executable,
/// or workspace manifest directory.
pub fn discover_asr_worker_script() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("workers").join("asr_worker.py"));
    }
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors().skip(1).take(5) {
            candidates.push(ancestor.join("workers").join("asr_worker.py"));
        }
    }
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    if let Some(workspace_root) = manifest_dir.parent().and_then(Path::parent) {
        candidates.push(workspace_root.join("workers").join("asr_worker.py"));
    }

    candidates.into_iter().find(|p| p.is_file())
}

#[derive(Debug, Serialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
enum WorkerRequest<'a> {
    Ping {
        id: u64,
    },
    Warmup {
        id: u64,
        model: &'a str,
        device: &'a str,
        compute_type: &'a str,
    },
    Transcribe {
        id: u64,
        model: &'a str,
        device: &'a str,
        compute_type: &'a str,
        language: &'a str,
        sample_rate: u64,
        pcm_f32_b64: &'a str,
    },
    Shutdown {
        id: u64,
    },
}

#[derive(Debug, Deserialize)]
struct WorkerSegmentDto {
    start_ms: u64,
    end_ms: u64,
    language: String,
    text: String,
    #[serde(default)]
    avg_logprob: Option<f32>,
    #[serde(default)]
    no_speech_prob: Option<f32>,
    #[serde(default)]
    compression_ratio: Option<f32>,
}

#[derive(Debug, Deserialize)]
struct WorkerResponse {
    id: Option<u64>,
    ok: bool,
    #[serde(default)]
    pong: bool,
    #[serde(default)]
    active_device: Option<String>,
    #[serde(default)]
    compute_type: Option<String>,
    #[serde(default)]
    fallback_reason: Option<String>,
    #[serde(default)]
    cuda_device_count: Option<u64>,
    #[serde(default)]
    default_device: Option<String>,
    #[serde(default)]
    segments: Vec<WorkerSegmentDto>,
    #[serde(default)]
    error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PingResult {
    pub cuda_device_count: u64,
    pub default_device: String,
}

struct LiveChild {
    child: Child,
    stdin: BufWriter<ChildStdin>,
    stdout: BufReader<ChildStdout>,
    stderr_task: tokio::task::JoinHandle<()>,
    spawned_cuda_dll_dir: Option<PathBuf>,
}

impl LiveChild {
    async fn terminate(mut self) {
        let _ = self.child.kill().await;
        let _ = self.child.wait().await;
        self.stderr_task.abort();
    }
}

/// Persistent async JSONL client for `workers/asr_worker.py` (Faster-Whisper / CTranslate2).
pub struct FasterWhisperWorkerAdapter {
    config: FasterWhisperConfig,
    device_manager: DeviceManager,
    state: Mutex<Option<LiveChild>>,
    next_id: AtomicU64,
    healthy: AtomicBool,
}

impl FasterWhisperWorkerAdapter {
    pub fn new(config: FasterWhisperConfig, device_manager: DeviceManager) -> Self {
        Self {
            config,
            device_manager,
            state: Mutex::new(None),
            next_id: AtomicU64::new(1),
            healthy: AtomicBool::new(false),
        }
    }

    pub fn config(&self) -> &FasterWhisperConfig {
        &self.config
    }

    pub fn device_manager(&self) -> &DeviceManager {
        &self.device_manager
    }

    pub fn is_healthy(&self) -> bool {
        self.healthy.load(Ordering::Relaxed)
    }

    /// Selects the logical model ID (`kotoba-tech/kotoba-whisper-v2.0-faster` for Japanese,
    /// `model_multi` / `model_fast` otherwise) and resolves any pre-cached local CT2 snapshot path.
    pub fn resolve_model_for_language(&self, language: &str) -> (&str, String) {
        let logical_id = if is_japanese_language(language) {
            self.config.model_ja.as_str()
        } else if self.config.use_fast_for_multi {
            self.config.model_fast.as_str()
        } else {
            self.config.model_multi.as_str()
        };

        let resolved = self
            .config
            .model_discovery
            .resolve_ct2_model_path(logical_id)
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|| logical_id.to_string());

        (logical_id, resolved)
    }

    /// Sends a lightweight `ping` request to verify worker startup and CUDA DLL visibility.
    pub async fn ping(&self) -> Result<PingResult, SubError> {
        let resp = self
            .execute_with_restart(self.config.request_timeout, || {
                let id = self.next_id.fetch_add(1, Ordering::Relaxed);
                Ok((id, serde_json::to_string(&WorkerRequest::Ping { id })?))
            })
            .await?;

        if !resp.pong {
            return Err(SubError::upstream(
                "ASR_WORKER_BAD_PING",
                "asr_worker.py did not acknowledge ping",
                true,
            ));
        }
        self.healthy.store(true, Ordering::Relaxed);
        Ok(PingResult {
            cuda_device_count: resp.cuda_device_count.unwrap_or(0),
            default_device: resp.default_device.unwrap_or_else(|| "cpu".to_string()),
        })
    }

    /// Pre-loads the model for a specific language (`"ja"`, `"en"`, `"auto"`, etc.).
    pub async fn warmup_language(&self, language: &str) -> Result<ActiveDevice, SubError> {
        let (logical_id, model_arg) = self.resolve_model_for_language(language);
        let requested_device = self.device_manager.active_device();
        let (device_str, compute_type_str) = device_and_compute_args(requested_device);

        let res = self
            .execute_with_restart(self.config.warmup_timeout, || {
                let id = self.next_id.fetch_add(1, Ordering::Relaxed);
                let json = serde_json::to_string(&WorkerRequest::Warmup {
                    id,
                    model: &model_arg,
                    device: device_str,
                    compute_type: compute_type_str,
                })?;
                Ok((id, json))
            })
            .await;

        match res {
            Ok(resp) => {
                self.healthy.store(true, Ordering::Relaxed);
                let effective =
                    self.sync_device_health_from_response(requested_device, logical_id, &resp);
                info!(
                    model = %logical_id,
                    active_device = ?effective,
                    compute_type = ?resp.compute_type,
                    fallback_reason = ?resp.fallback_reason,
                    "Faster-Whisper ASR warmed up"
                );
                Ok(effective)
            }
            Err(err) => {
                self.healthy.store(false, Ordering::Relaxed);
                self.device_manager.set_engine_health(
                    EngineKind::Asr,
                    EngineHealth {
                        ready: false,
                        active_device: requested_device,
                        detail: Some(err.to_string()),
                    },
                );
                Err(err)
            }
        }
    }

    /// Gracefully shuts down the persistent worker process if running.
    pub async fn shutdown(&self) {
        let mut guard = self.state.lock().await;
        if let Some(mut live) = guard.take() {
            let id = self.next_id.fetch_add(1, Ordering::Relaxed);
            if let Ok(line) = serde_json::to_string(&WorkerRequest::Shutdown { id }) {
                let _ = tokio::time::timeout(Duration::from_millis(500), async {
                    live.stdin.write_all(line.as_bytes()).await?;
                    live.stdin.write_all(b"\n").await?;
                    live.stdin.flush().await
                })
                .await;
            }
            if tokio::time::timeout(Duration::from_millis(500), live.child.wait())
                .await
                .is_err()
            {
                live.terminate().await;
            } else {
                live.stderr_task.abort();
            }
        }
        self.healthy.store(false, Ordering::Relaxed);
    }

    /// Force-kills the underlying child process (exposed for restart resilience tests).
    pub async fn force_kill_worker_for_test(&self) {
        let mut guard = self.state.lock().await;
        if let Some(live) = guard.take() {
            live.terminate().await;
        }
        self.healthy.store(false, Ordering::Relaxed);
    }

    fn sync_device_health_from_response(
        &self,
        requested_device: ActiveDevice,
        logical_model_id: &str,
        resp: &WorkerResponse,
    ) -> ActiveDevice {
        let reported_device = match resp.active_device.as_deref() {
            Some("cuda") => ActiveDevice::Cuda,
            Some("cpu") => ActiveDevice::Cpu,
            _ => requested_device,
        };

        if let Some(reason) = &resp.fallback_reason {
            self.device_manager.record_runtime_fallback(reason);
            self.device_manager.set_engine_health(
                EngineKind::Asr,
                EngineHealth {
                    ready: true,
                    active_device: ActiveDevice::Cpu,
                    detail: Some(format!("model={logical_model_id}; fallback={reason}")),
                },
            );
            return ActiveDevice::Cpu;
        }

        if requested_device == ActiveDevice::Cuda && reported_device == ActiveDevice::Cpu {
            let reason = "ASR worker fell back from CUDA to CPU int8";
            self.device_manager.record_runtime_fallback(reason);
            self.device_manager.set_engine_health(
                EngineKind::Asr,
                EngineHealth {
                    ready: true,
                    active_device: ActiveDevice::Cpu,
                    detail: Some(format!("model={logical_model_id}; fallback={reason}")),
                },
            );
            return ActiveDevice::Cpu;
        }

        self.device_manager.set_engine_health(
            EngineKind::Asr,
            EngineHealth {
                ready: true,
                active_device: reported_device,
                detail: Some(format!(
                    "model={logical_model_id} ({})",
                    resp.compute_type.as_deref().unwrap_or("default")
                )),
            },
        );
        reported_device
    }

    async fn execute_with_restart<F>(
        &self,
        timeout: Duration,
        build_req: F,
    ) -> Result<WorkerResponse, SubError>
    where
        F: Fn() -> Result<(u64, String), SubError>,
    {
        let mut guard = self.state.lock().await;
        let desired_cuda_dll_dir = self.device_manager.cuda_dll_dir();

        // If device preference switched from CPU -> CUDA since spawn, respawn with --cuda-dll-dir.
        if let Some(live) = guard.as_ref() {
            if desired_cuda_dll_dir.is_some() && live.spawned_cuda_dll_dir != desired_cuda_dll_dir {
                if let Some(old) = guard.take() {
                    old.terminate().await;
                }
            }
        }

        let max_attempts = self.config.max_restart_attempts.max(1);
        let mut last_err: Option<SubError> = None;

        for attempt in 0..max_attempts {
            if attempt > 0 {
                let backoff_ms = 150_u64.saturating_mul(1_u64 << (attempt - 1).min(4));
                tokio::time::sleep(Duration::from_millis(backoff_ms)).await;
            }

            if guard.is_none() {
                match self.spawn_child().await {
                    Ok(live) => *guard = Some(live),
                    Err(err) => {
                        self.healthy.store(false, Ordering::Relaxed);
                        last_err = Some(err);
                        continue;
                    }
                }
            }

            let (req_id, payload) = build_req()?;
            let live = guard.as_mut().expect("child must be present");

            match tokio::time::timeout(timeout, send_and_recv(live, req_id, &payload)).await {
                Ok(Ok(resp)) => {
                    if resp.ok {
                        return Ok(resp);
                    }
                    let msg = resp
                        .error
                        .unwrap_or_else(|| "unknown asr_worker error".to_string());
                    return Err(SubError::upstream("ASR_WORKER_ERROR", msg, false));
                }
                Ok(Err(err)) => {
                    warn!(
                        attempt = attempt + 1,
                        error = %err,
                        "Faster-Whisper ASR worker I/O failure; restarting worker"
                    );
                    self.healthy.store(false, Ordering::Relaxed);
                    if let Some(dead) = guard.take() {
                        dead.terminate().await;
                    }
                    last_err = Some(err);
                }
                Err(_) => {
                    warn!(
                        attempt = attempt + 1,
                        timeout_s = timeout.as_secs(),
                        "Faster-Whisper ASR worker timed out; restarting worker"
                    );
                    self.healthy.store(false, Ordering::Relaxed);
                    if let Some(dead) = guard.take() {
                        dead.terminate().await;
                    }
                    last_err = Some(SubError::timeout(
                        "ASR_WORKER_TIMEOUT",
                        format!(
                            "Faster-Whisper ASR worker timed out after {}s",
                            timeout.as_secs()
                        ),
                    ));
                }
            }
        }

        Err(last_err.unwrap_or_else(|| {
            SubError::unavailable(
                "ASR_WORKER_UNAVAILABLE",
                "Faster-Whisper ASR worker failed after restart attempts",
                true,
            )
        }))
    }

    async fn spawn_child(&self) -> Result<LiveChild, SubError> {
        if !self.config.worker_script.is_file() {
            return Err(SubError::not_found(
                "ASR_WORKER_SCRIPT_NOT_FOUND",
                format!(
                    "asr_worker.py not found at '{}'",
                    self.config.worker_script.display()
                ),
            ));
        }

        let active_device = self.device_manager.active_device();
        let cuda_dll_dir = self.device_manager.cuda_dll_dir();

        let mut cmd = Command::new(&self.config.python_exe);
        cmd.arg("-X")
            .arg("utf8")
            .arg(&self.config.worker_script)
            .arg("--default-device")
            .arg(match active_device {
                ActiveDevice::Cuda => "cuda",
                ActiveDevice::Cpu => "cpu",
            });

        if let Some(dir) = &cuda_dll_dir {
            cmd.arg("--cuda-dll-dir").arg(dir);
        }

        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        #[cfg(windows)]
        {
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        let mut child = cmd.spawn().map_err(|err| {
            if err.kind() == std::io::ErrorKind::NotFound {
                SubError::unavailable(
                    "PYTHON_NOT_FOUND",
                    format!(
                        "Python executable not found at '{}'",
                        self.config.python_exe.display()
                    ),
                    false,
                )
            } else {
                SubError::unavailable(
                    "ASR_WORKER_SPAWN_FAILED",
                    format!("failed to spawn asr_worker.py: {err}"),
                    true,
                )
            }
        })?;

        let stdin = child.stdin.take().ok_or_else(|| {
            SubError::internal("ASR_WORKER_PIPE_ERROR", "failed to capture worker stdin")
        })?;
        let stdout = child.stdout.take().ok_or_else(|| {
            SubError::internal("ASR_WORKER_PIPE_ERROR", "failed to capture worker stdout")
        })?;
        let stderr = child.stderr.take().ok_or_else(|| {
            SubError::internal("ASR_WORKER_PIPE_ERROR", "failed to capture worker stderr")
        })?;

        let stderr_task = tokio::spawn(async move {
            let mut reader = BufReader::new(stderr);
            let mut line = String::new();
            loop {
                line.clear();
                match reader.read_line(&mut line).await {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {
                        let trimmed = line.trim();
                        if !trimmed.is_empty() {
                            debug!(target: "sub_asr::asr_worker", "{trimmed}");
                        }
                    }
                }
            }
        });

        Ok(LiveChild {
            child,
            stdin: BufWriter::new(stdin),
            stdout: BufReader::new(stdout),
            stderr_task,
            spawned_cuda_dll_dir: cuda_dll_dir,
        })
    }
}

#[async_trait]
impl AsrEngine for FasterWhisperWorkerAdapter {
    async fn transcribe_chunk(
        &self,
        pcm_16k: &[f32],
        speech_ranges: &[TimeRangeMs],
        chunk_offset_ms: u64,
        language: &str,
    ) -> Result<Vec<AsrSegment>, SubError> {
        // Strict VAD-gated execution: never invoke Whisper when speech_ranges is empty.
        if speech_ranges.is_empty() {
            return Ok(Vec::new());
        }

        let slices = slice_vad_speech_ranges(pcm_16k, speech_ranges);
        if slices.is_empty() {
            return Ok(Vec::new());
        }

        let (logical_id, model_arg) = self.resolve_model_for_language(language);
        let lang_arg = normalize_language_arg(language);

        let mut all_segments = Vec::new();
        for slice in slices {
            let b64 = encode_f32le_base64(slice.pcm);
            let requested_device = self.device_manager.active_device();
            let (device_str, compute_type_str) = device_and_compute_args(requested_device);

            let resp = self
                .execute_with_restart(self.config.request_timeout, || {
                    let id = self.next_id.fetch_add(1, Ordering::Relaxed);
                    let json = serde_json::to_string(&WorkerRequest::Transcribe {
                        id,
                        model: &model_arg,
                        device: device_str,
                        compute_type: compute_type_str,
                        language: lang_arg,
                        sample_rate: PCM_SAMPLE_RATE_HZ,
                        pcm_f32_b64: &b64,
                    })?;
                    Ok((id, json))
                })
                .await?;

            self.healthy.store(true, Ordering::Relaxed);
            self.sync_device_health_from_response(requested_device, logical_id, &resp);

            let local_segments: Vec<AsrSegment> = resp
                .segments
                .into_iter()
                .map(|dto| AsrSegment {
                    start_ms: dto.start_ms,
                    end_ms: dto.end_ms,
                    language: dto.language,
                    text: dto.text,
                    avg_logprob: dto.avg_logprob,
                    no_speech_prob: dto.no_speech_prob,
                    compression_ratio: dto.compression_ratio,
                })
                .collect();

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
        &self.config.model_ja
    }

    async fn warmup(&self) -> Result<(), SubError> {
        self.warmup_language("ja").await.map(|_| ())
    }
}

async fn send_and_recv(
    live: &mut LiveChild,
    expected_id: u64,
    payload: &str,
) -> Result<WorkerResponse, SubError> {
    live.stdin.write_all(payload.as_bytes()).await?;
    live.stdin.write_all(b"\n").await?;
    live.stdin.flush().await?;

    let mut line = String::new();
    loop {
        line.clear();
        let n = live.stdout.read_line(&mut line).await?;
        if n == 0 {
            return Err(SubError::upstream(
                "ASR_WORKER_EOF",
                "asr_worker.py closed stdout unexpectedly",
                true,
            ));
        }

        let resp: WorkerResponse = serde_json::from_str(line.trim()).map_err(|err| {
            SubError::upstream(
                "ASR_WORKER_BAD_JSON",
                format!("invalid JSON from asr_worker.py: {err}"),
                true,
            )
        })?;
        match resp.id {
            Some(got) if got == expected_id => return Ok(resp),
            Some(got) if got < expected_id => {
                debug!(
                    expected_id,
                    got, "discarding stale response from previously cancelled ASR request"
                );
                continue;
            }
            other => {
                return Err(SubError::upstream(
                    "ASR_WORKER_ID_MISMATCH",
                    format!("expected response id {expected_id}, got {other:?}"),
                    true,
                ));
            }
        }
    }
}

fn device_and_compute_args(device: ActiveDevice) -> (&'static str, &'static str) {
    match device {
        ActiveDevice::Cuda => ("cuda", "float16"),
        ActiveDevice::Cpu => ("cpu", "int8"),
    }
}

fn is_japanese_language(language: &str) -> bool {
    matches!(
        language.trim().to_ascii_lowercase().as_str(),
        "ja" | "jp" | "jpn" | "japanese"
    )
}

fn normalize_language_arg(language: &str) -> &str {
    let trimmed = language.trim();
    if trimmed.is_empty() {
        "auto"
    } else {
        trimmed
    }
}
