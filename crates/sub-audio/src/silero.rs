use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use sub_config::AppConfig;
use sub_types::{SubError, TimeRangeMs};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, BufWriter};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::Mutex;
use tracing::{debug, warn};

use crate::energy_vad::EnergyVadDetector;
use crate::vad::{postprocess_vad_ranges, samples_to_duration_ms, VadDetector, PCM_SAMPLE_RATE_HZ};

pub const DEFAULT_VAD_REQUEST_TIMEOUT: Duration = Duration::from_secs(15);
pub const DEFAULT_MAX_RESTART_ATTEMPTS: u32 = 3;

#[derive(Debug, Clone)]
pub struct SileroVadConfig {
    pub python_exe: PathBuf,
    pub worker_script: PathBuf,
    pub model_path: PathBuf,
    pub request_timeout: Duration,
    pub max_restart_attempts: u32,
}

impl SileroVadConfig {
    pub fn from_app_config(config: &AppConfig) -> Option<Self> {
        let model_path = config.silero_vad_path()?;
        let worker_script = discover_vad_worker_script()?;
        Some(Self {
            python_exe: config.python_exe.clone(),
            worker_script,
            model_path,
            request_timeout: DEFAULT_VAD_REQUEST_TIMEOUT,
            max_restart_attempts: DEFAULT_MAX_RESTART_ATTEMPTS,
        })
    }
}

/// Discovers `workers/vad_worker.py` relative to the current directory, executable,
/// or workspace manifest directory.
pub fn discover_vad_worker_script() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("workers").join("vad_worker.py"));
    }
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors().skip(1).take(5) {
            candidates.push(ancestor.join("workers").join("vad_worker.py"));
        }
    }
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    if let Some(workspace_root) = manifest_dir.parent().and_then(Path::parent) {
        candidates.push(workspace_root.join("workers").join("vad_worker.py"));
    }

    candidates.into_iter().find(|p| p.is_file())
}

#[derive(Debug, Serialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
enum WorkerRequest<'a> {
    Ping {
        id: u64,
    },
    Detect {
        id: u64,
        sample_rate: u64,
        pcm_f32_b64: &'a str,
    },
    Shutdown {
        id: u64,
    },
}

#[derive(Debug, Deserialize)]
struct WorkerRangeDto {
    start_ms: u64,
    end_ms: u64,
}

#[derive(Debug, Deserialize)]
struct WorkerResponse {
    id: Option<u64>,
    ok: bool,
    #[serde(default)]
    pong: bool,
    #[serde(default)]
    provider: Option<String>,
    #[serde(default)]
    ranges: Vec<WorkerRangeDto>,
    #[serde(default)]
    error: Option<String>,
}

struct LiveChild {
    child: Child,
    stdin: BufWriter<ChildStdin>,
    stdout: BufReader<ChildStdout>,
    stderr_task: tokio::task::JoinHandle<()>,
}

impl LiveChild {
    async fn terminate(mut self) {
        let _ = self.child.kill().await;
        let _ = self.child.wait().await;
        self.stderr_task.abort();
    }
}

/// Persistent async JSONL client for `workers/vad_worker.py` (Silero VAD v6 ONNX on CPU).
pub struct SileroVadWorker {
    config: SileroVadConfig,
    state: Mutex<Option<LiveChild>>,
    next_id: AtomicU64,
    healthy: AtomicBool,
}

impl SileroVadWorker {
    pub fn new(config: SileroVadConfig) -> Self {
        Self {
            config,
            state: Mutex::new(None),
            next_id: AtomicU64::new(1),
            healthy: AtomicBool::new(false),
        }
    }

    pub fn config(&self) -> &SileroVadConfig {
        &self.config
    }

    pub fn is_healthy(&self) -> bool {
        self.healthy.load(Ordering::Relaxed)
    }

    /// Spawns (if needed) and verifies the persistent worker responds to `ping`.
    pub async fn warmup(&self) -> Result<String, SubError> {
        self.ping().await
    }

    /// Sends a `ping` request and returns the active ONNX provider name (e.g. `CPUExecutionProvider`).
    pub async fn ping(&self) -> Result<String, SubError> {
        let resp = self
            .execute_with_restart(|| {
                let id = self.next_id.fetch_add(1, Ordering::Relaxed);
                Ok((id, serde_json::to_string(&WorkerRequest::Ping { id })?))
            })
            .await?;

        if !resp.pong {
            return Err(SubError::upstream(
                "VAD_WORKER_BAD_PING",
                "vad_worker.py did not acknowledge ping",
                true,
            ));
        }
        self.healthy.store(true, Ordering::Relaxed);
        Ok(resp
            .provider
            .unwrap_or_else(|| "CPUExecutionProvider".to_string()))
    }

    /// Detects speech segments on 16 kHz mono `f32` PCM and applies `postprocess_vad_ranges`.
    pub async fn detect_speech_ranges(
        &self,
        pcm_16k: &[f32],
    ) -> Result<Vec<TimeRangeMs>, SubError> {
        if pcm_16k.is_empty() {
            return Ok(Vec::new());
        }
        let total_ms = samples_to_duration_ms(pcm_16k.len());
        if total_ms == 0 {
            return Ok(Vec::new());
        }

        let b64 = encode_f32le_base64(pcm_16k);
        let resp = self
            .execute_with_restart(|| {
                let id = self.next_id.fetch_add(1, Ordering::Relaxed);
                let json = serde_json::to_string(&WorkerRequest::Detect {
                    id,
                    sample_rate: PCM_SAMPLE_RATE_HZ,
                    pcm_f32_b64: &b64,
                })?;
                Ok((id, json))
            })
            .await?;

        self.healthy.store(true, Ordering::Relaxed);
        let raw = resp
            .ranges
            .into_iter()
            .map(|r| TimeRangeMs::new(r.start_ms, r.end_ms))
            .collect();
        Ok(postprocess_vad_ranges(raw, total_ms))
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

    /// Force-kills the underlying child process (exposed primarily for restart resilience tests).
    pub async fn force_kill_worker_for_test(&self) {
        let mut guard = self.state.lock().await;
        if let Some(live) = guard.take() {
            live.terminate().await;
        }
        self.healthy.store(false, Ordering::Relaxed);
    }

    async fn execute_with_restart<F>(&self, build_req: F) -> Result<WorkerResponse, SubError>
    where
        F: Fn() -> Result<(u64, String), SubError>,
    {
        let mut guard = self.state.lock().await;
        let max_attempts = self.config.max_restart_attempts.max(1);
        let mut last_err: Option<SubError> = None;

        for attempt in 0..max_attempts {
            if attempt > 0 {
                let backoff_ms = 100_u64.saturating_mul(1_u64 << (attempt - 1).min(4));
                tokio::time::sleep(Duration::from_millis(backoff_ms)).await;
            }

            if guard.is_none() {
                match self.spawn_child().await {
                    Ok(live) => *guard = Some(live),
                    Err(err) => {
                        self.healthy.store(false, Ordering::Relaxed);
                        let is_permanent = matches!(
                            err,
                            SubError::NotFound { .. }
                                | SubError::ServiceUnavailable {
                                    retryable: false,
                                    ..
                                }
                        );
                        last_err = Some(err);
                        if is_permanent {
                            break;
                        }
                        continue;
                    }
                }
            }

            let (req_id, payload) = build_req()?;
            let live = guard.as_mut().expect("child must be present");

            match tokio::time::timeout(
                self.config.request_timeout,
                send_and_recv(live, req_id, &payload),
            )
            .await
            {
                Ok(Ok(resp)) => {
                    if resp.ok {
                        return Ok(resp);
                    }
                    let msg = resp
                        .error
                        .unwrap_or_else(|| "unknown vad_worker error".to_string());
                    return Err(SubError::upstream("VAD_WORKER_ERROR", msg, false));
                }
                Ok(Err(err)) => {
                    warn!(
                        attempt = attempt + 1,
                        error = %err,
                        "Silero VAD worker I/O failure; restarting worker"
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
                        timeout_s = self.config.request_timeout.as_secs(),
                        "Silero VAD worker timed out; restarting worker"
                    );
                    self.healthy.store(false, Ordering::Relaxed);
                    if let Some(dead) = guard.take() {
                        dead.terminate().await;
                    }
                    last_err = Some(SubError::timeout(
                        "VAD_WORKER_TIMEOUT",
                        format!(
                            "Silero VAD worker timed out after {}s",
                            self.config.request_timeout.as_secs()
                        ),
                    ));
                }
            }
        }

        Err(last_err.unwrap_or_else(|| {
            SubError::unavailable(
                "VAD_WORKER_UNAVAILABLE",
                "Silero VAD worker failed after restart attempts",
                true,
            )
        }))
    }

    async fn spawn_child(&self) -> Result<LiveChild, SubError> {
        if !self.config.worker_script.is_file() {
            return Err(SubError::not_found(
                "VAD_WORKER_SCRIPT_NOT_FOUND",
                format!(
                    "vad_worker.py not found at '{}'",
                    self.config.worker_script.display()
                ),
            ));
        }
        if !self.config.model_path.is_file() {
            return Err(SubError::not_found(
                "SILERO_VAD_MODEL_NOT_FOUND",
                format!(
                    "silero_vad_v6.onnx not found at '{}'",
                    self.config.model_path.display()
                ),
            ));
        }

        let mut cmd = Command::new(&self.config.python_exe);
        cmd.arg("-X")
            .arg("utf8")
            .arg(&self.config.worker_script)
            .arg("--model")
            .arg(&self.config.model_path)
            .stdin(Stdio::piped())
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
                    "VAD_WORKER_SPAWN_FAILED",
                    format!("failed to spawn vad_worker.py: {err}"),
                    true,
                )
            }
        })?;

        let stdin = child.stdin.take().ok_or_else(|| {
            SubError::internal("VAD_WORKER_PIPE_ERROR", "failed to capture worker stdin")
        })?;
        let stdout = child.stdout.take().ok_or_else(|| {
            SubError::internal("VAD_WORKER_PIPE_ERROR", "failed to capture worker stdout")
        })?;
        let stderr = child.stderr.take().ok_or_else(|| {
            SubError::internal("VAD_WORKER_PIPE_ERROR", "failed to capture worker stderr")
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
                            debug!(target: "sub_audio::vad_worker", "{trimmed}");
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
        })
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
                "VAD_WORKER_EOF",
                "vad_worker.py closed stdout unexpectedly",
                true,
            ));
        }

        let resp: WorkerResponse = serde_json::from_str(line.trim()).map_err(|err| {
            SubError::upstream(
                "VAD_WORKER_BAD_JSON",
                format!("invalid JSON from vad_worker.py: {err}"),
                true,
            )
        })?;
        match resp.id {
            Some(got) if got == expected_id => return Ok(resp),
            Some(got) if got < expected_id => {
                debug!(
                    expected_id,
                    got, "discarding stale response from previously cancelled VAD request"
                );
                continue;
            }
            other => {
                return Err(SubError::upstream(
                    "VAD_WORKER_ID_MISMATCH",
                    format!("expected response id {expected_id}, got {other:?}"),
                    true,
                ));
            }
        }
    }
}

#[async_trait]
impl VadDetector for SileroVadWorker {
    async fn detect_speech(&self, pcm_16k: &[f32]) -> Result<Vec<TimeRangeMs>, SubError> {
        self.detect_speech_ranges(pcm_16k).await
    }

    fn name(&self) -> &'static str {
        "silero_vad_onnx"
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveVadBackend {
    SileroOnnx,
    EnergyFallback,
}

/// Primary VAD detector used by the pipeline: delegates to persistent `SileroVadWorker`
/// when available and falls back cleanly to `EnergyVadDetector` on unavailability or failure.
pub struct HybridVadDetector {
    silero: Option<Arc<SileroVadWorker>>,
    fallback: EnergyVadDetector,
    silero_available: AtomicBool,
}

impl HybridVadDetector {
    pub fn from_app_config(config: &AppConfig) -> Self {
        let silero =
            SileroVadConfig::from_app_config(config).map(|c| Arc::new(SileroVadWorker::new(c)));
        Self::with_silero(silero)
    }

    pub fn with_silero(silero: Option<Arc<SileroVadWorker>>) -> Self {
        let has_silero = silero
            .as_ref()
            .is_some_and(|w| w.config().worker_script.is_file() && w.config().model_path.is_file());
        Self {
            silero,
            fallback: EnergyVadDetector::default(),
            silero_available: AtomicBool::new(has_silero),
        }
    }

    pub async fn warmup(&self) -> ActiveVadBackend {
        let Some(worker) = &self.silero else {
            self.silero_available.store(false, Ordering::Relaxed);
            return ActiveVadBackend::EnergyFallback;
        };

        match worker.warmup().await {
            Ok(_) => {
                self.silero_available.store(true, Ordering::Relaxed);
                ActiveVadBackend::SileroOnnx
            }
            Err(err) => {
                warn!(
                    error = %err,
                    "Silero VAD warmup failed; falling back to pure-Rust EnergyVadDetector"
                );
                self.silero_available.store(false, Ordering::Relaxed);
                ActiveVadBackend::EnergyFallback
            }
        }
    }

    pub fn active_backend(&self) -> ActiveVadBackend {
        if self.silero.is_some() && self.silero_available.load(Ordering::Relaxed) {
            ActiveVadBackend::SileroOnnx
        } else {
            ActiveVadBackend::EnergyFallback
        }
    }

    pub fn silero_worker(&self) -> Option<&Arc<SileroVadWorker>> {
        self.silero.as_ref()
    }
}

#[async_trait]
impl VadDetector for HybridVadDetector {
    async fn detect_speech(&self, pcm_16k: &[f32]) -> Result<Vec<TimeRangeMs>, SubError> {
        if samples_to_duration_ms(pcm_16k.len()) == 0 {
            return Ok(Vec::new());
        }

        if let Some(worker) = &self.silero {
            if self.silero_available.load(Ordering::Relaxed) {
                match worker.detect_speech_ranges(pcm_16k).await {
                    Ok(ranges) => {
                        self.silero_available.store(true, Ordering::Relaxed);
                        return Ok(ranges);
                    }
                    Err(err) => {
                        warn!(
                            error = %err,
                            "Silero VAD execution failed; falling back to EnergyVadDetector"
                        );
                        self.silero_available.store(false, Ordering::Relaxed);
                    }
                }
            }
        }

        self.fallback.detect_speech(pcm_16k).await
    }

    fn name(&self) -> &'static str {
        match self.active_backend() {
            ActiveVadBackend::SileroOnnx => "silero_vad_onnx",
            ActiveVadBackend::EnergyFallback => "energy_zcr_vad",
        }
    }
}

/// Encodes `f32` PCM samples as little-endian bytes and then standard RFC 4648 base64.
pub fn encode_f32le_base64(samples: &[f32]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    if samples.is_empty() {
        return String::new();
    }

    let mut bytes = Vec::with_capacity(samples.len() * 4);
    for &sample in samples {
        let clean = if sample.is_finite() { sample } else { 0.0 };
        bytes.extend_from_slice(&clean.to_le_bytes());
    }

    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    let mut i = 0;
    while i + 3 <= bytes.len() {
        let b0 = bytes[i] as usize;
        let b1 = bytes[i + 1] as usize;
        let b2 = bytes[i + 2] as usize;
        out.push(TABLE[b0 >> 2] as char);
        out.push(TABLE[((b0 & 0x03) << 4) | (b1 >> 4)] as char);
        out.push(TABLE[((b1 & 0x0F) << 2) | (b2 >> 6)] as char);
        out.push(TABLE[b2 & 0x3F] as char);
        i += 3;
    }

    let rem = bytes.len() - i;
    if rem == 1 {
        let b0 = bytes[i] as usize;
        out.push(TABLE[b0 >> 2] as char);
        out.push(TABLE[(b0 & 0x03) << 4] as char);
        out.push('=');
        out.push('=');
    } else if rem == 2 {
        let b0 = bytes[i] as usize;
        let b1 = bytes[i + 1] as usize;
        out.push(TABLE[b0 >> 2] as char);
        out.push(TABLE[((b0 & 0x03) << 4) | (b1 >> 4)] as char);
        out.push(TABLE[(b1 & 0x0F) << 2] as char);
        out.push('=');
    }
    out
}
