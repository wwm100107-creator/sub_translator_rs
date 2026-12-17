use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use sub_config::{
    AppConfig, ModelDiscovery, DEFAULT_GGUF_CONTEXT_SIZE, DEFAULT_GGUF_PARALLEL_SLOTS,
};
use sub_device::{DeviceManager, EngineKind};
use sub_types::{
    canonical_tier_warning, ActiveDevice, EngineHealth, SubError, SubtitleCue, TierConfig,
    TranslationTier,
};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::Mutex;
use tracing::{debug, info, warn};

use crate::coalesce::{coalesce_asr_segments, DEFAULT_COALESCE_MAX_GAP_MS};
use crate::context::{
    build_context_analysis_prompts, parse_context_analysis_response, MovieContextAnalysis,
};
use crate::prompt::{build_translation_prompts, parse_translation_response};
use crate::translator::{build_subtitle_cues, TranslateRequest, TranslateResponse, Translator};

pub const DEFAULT_LOCAL_GGUF_TIMEOUT: Duration = Duration::from_secs(60);
pub const DEFAULT_LLAMA_STARTUP_TIMEOUT: Duration = Duration::from_secs(90);
pub const DEFAULT_CUDA_GPU_LAYERS: i32 = 99;
pub const MAX_LLM_BATCH_CUES: usize = 4;
const MAX_STDERR_TAIL_LINES: usize = 64;

#[derive(Debug, Clone)]
pub struct LocalGgufConfig {
    pub default_model_path: Option<PathBuf>,
    pub default_context_size: u32,
    pub parallel_slots: u32,
    pub gpu_layers: i32,
    pub request_timeout: Duration,
    pub startup_timeout: Duration,
    pub coalesce_max_gap_ms: u64,
    pub python_exe: PathBuf,
    pub model_discovery: ModelDiscovery,
}

impl LocalGgufConfig {
    pub fn from_app_config(config: &AppConfig) -> Self {
        let model_discovery = config.discover_models();
        let default_model_path = config
            .gguf_model_path
            .clone()
            .or_else(|| model_discovery.preferred_gguf_path.clone());

        Self {
            default_model_path,
            default_context_size: config.gguf_context_size.max(512),
            parallel_slots: config.gguf_parallel_slots.max(1),
            gpu_layers: DEFAULT_CUDA_GPU_LAYERS,
            request_timeout: DEFAULT_LOCAL_GGUF_TIMEOUT,
            startup_timeout: DEFAULT_LLAMA_STARTUP_TIMEOUT,
            coalesce_max_gap_ms: DEFAULT_COALESCE_MAX_GAP_MS,
            python_exe: config.python_exe.clone(),
            model_discovery,
        }
    }
}

impl Default for LocalGgufConfig {
    fn default() -> Self {
        Self {
            default_model_path: None,
            default_context_size: DEFAULT_GGUF_CONTEXT_SIZE,
            parallel_slots: DEFAULT_GGUF_PARALLEL_SLOTS,
            gpu_layers: DEFAULT_CUDA_GPU_LAYERS,
            request_timeout: DEFAULT_LOCAL_GGUF_TIMEOUT,
            startup_timeout: DEFAULT_LLAMA_STARTUP_TIMEOUT,
            coalesce_max_gap_ms: DEFAULT_COALESCE_MAX_GAP_MS,
            python_exe: PathBuf::from("python"),
            model_discovery: ModelDiscovery::default(),
        }
    }
}

struct LiveLlamaServer {
    child: Child,
    port: u16,
    model_path: PathBuf,
    context_size: u32,
    device: ActiveDevice,
    exe_path: PathBuf,
    stderr_tail: Arc<std::sync::Mutex<VecDeque<String>>>,
    stdout_task: tokio::task::JoinHandle<()>,
    stderr_task: tokio::task::JoinHandle<()>,
}

impl LiveLlamaServer {
    fn base_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    fn stderr_summary(&self) -> String {
        let guard = self.stderr_tail.lock().unwrap_or_else(|e| e.into_inner());
        let lines: Vec<&str> = guard.iter().map(String::as_str).collect();
        lines.join(" | ")
    }

    async fn terminate(mut self) {
        let _ = self.child.kill().await;
        let _ = self.child.wait().await;
        self.stdout_task.abort();
        self.stderr_task.abort();
    }
}

impl Drop for LiveLlamaServer {
    fn drop(&mut self) {
        let _ = self.child.start_kill();
        self.stdout_task.abort();
        self.stderr_task.abort();
    }
}

#[derive(Debug, Serialize)]
struct ChatCompletionRequest<'a> {
    model: &'a str,
    messages: Vec<ChatMessage<'a>>,
    temperature: f32,
    max_tokens: u32,
    stream: bool,
    chat_template_kwargs: ChatTemplateKwargs,
}

#[derive(Debug, Serialize)]
struct ChatTemplateKwargs {
    enable_thinking: bool,
}

#[derive(Debug, Serialize)]
struct ChatMessage<'a> {
    role: &'a str,
    content: &'a str,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionResponse {
    #[serde(default)]
    choices: Vec<ChatChoice>,
}

#[derive(Debug, Deserialize)]
struct ChatChoice {
    message: Option<ChatChoiceMessage>,
    text: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ChatChoiceMessage {
    content: Option<String>,
}

pub struct LocalGgufTranslator {
    config: LocalGgufConfig,
    device_manager: DeviceManager,
    http: reqwest::Client,
    server: Mutex<Option<LiveLlamaServer>>,
}

impl Drop for LocalGgufTranslator {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.server.try_lock() {
            if let Some(mut live) = guard.take() {
                let _ = live.child.start_kill();
                live.stdout_task.abort();
                live.stderr_task.abort();
            }
        }
    }
}

impl LocalGgufTranslator {
    pub fn new(config: LocalGgufConfig, device_manager: DeviceManager) -> Result<Self, SubError> {
        let http = reqwest::Client::builder()
            .no_proxy()
            .build()
            .map_err(|err| {
                SubError::internal(
                    "HTTP_CLIENT_INIT_FAILED",
                    format!("failed to build reqwest client for llama-server: {err}"),
                )
            })?;

        Ok(Self {
            config,
            device_manager,
            http,
            server: Mutex::new(None),
        })
    }

    pub fn config(&self) -> &LocalGgufConfig {
        &self.config
    }

    pub fn device_manager(&self) -> &DeviceManager {
        &self.device_manager
    }

    pub async fn active_port(&self) -> Option<u16> {
        self.server.lock().await.as_ref().map(|s| s.port)
    }

    pub async fn active_server_device(&self) -> Option<ActiveDevice> {
        self.server.lock().await.as_ref().map(|s| s.device)
    }

    pub async fn shutdown(&self) {
        let mut guard = self.server.lock().await;
        if let Some(live) = guard.take() {
            live.terminate().await;
        }
        self.device_manager
            .update_engine_health(EngineKind::Gguf, |h| {
                h.ready = false;
                h.detail = Some("llama-server stopped".to_string());
            });
    }

    fn resolve_model_path(&self, tier_cfg: Option<&TierConfig>) -> Result<PathBuf, SubError> {
        let configured = match tier_cfg {
            Some(TierConfig::LocalGguf { model_path, .. }) => model_path
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(PathBuf::from),
            _ => None,
        };

        let path = configured
            .or_else(|| self.config.default_model_path.clone())
            .or_else(|| self.config.model_discovery.preferred_gguf_path.clone())
            .ok_or_else(|| {
                SubError::unavailable(
                    "GGUF_MODEL_NOT_FOUND",
                    "no local GGUF model configured or discovered in runtime/models or HuggingFace cache",
                    false,
                )
            })?;

        if !path.is_file() {
            return Err(SubError::not_found(
                "GGUF_MODEL_NOT_FOUND",
                format!("GGUF model file not found at '{}'", path.display()),
            ));
        }

        Ok(path)
    }

    fn resolve_model_id_from_cfg(&self, tier_cfg: &TierConfig) -> String {
        if let TierConfig::LocalGguf {
            model_id,
            model_path,
            ..
        } = tier_cfg
        {
            if let Some(id) = model_id.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                return id.to_string();
            }
            if let Some(p) = model_path
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                if let Some(name) = Path::new(p).file_name().and_then(|n| n.to_str()) {
                    return name.to_string();
                }
            }
        }
        if let Some(p) = &self.config.default_model_path {
            if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                return name.to_string();
            }
        }
        "local-gguf".to_string()
    }

    fn resolve_launch_target(&self) -> Result<(ActiveDevice, PathBuf, Option<PathBuf>), SubError> {
        let requested_device = self.device_manager.active_device();
        let report = self.device_manager.probe_report();

        if requested_device == ActiveDevice::Cuda {
            if let Some(cuda_exe) = report.llama_cuda_exe.as_ref().filter(|p| p.is_file()) {
                return Ok((
                    ActiveDevice::Cuda,
                    cuda_exe.clone(),
                    self.device_manager.cuda_dll_dir(),
                ));
            }

            let reason = "runtime/llama_cuda/llama-server.exe missing; falling back to CPU";
            warn!("{reason}");
            self.device_manager.record_runtime_fallback(reason);
        }

        let cpu_exe = report
            .llama_cpu_exe
            .as_ref()
            .filter(|p| p.is_file())
            .cloned()
            .or_else(|| {
                self.config
                    .model_discovery
                    .llama_cpu_exe
                    .as_ref()
                    .filter(|p| p.is_file())
                    .cloned()
            })
            .ok_or_else(|| {
                SubError::unavailable(
                    "LLAMA_SERVER_NOT_FOUND",
                    "llama-server.exe not found in runtime/llama_cpu or runtime/llama_cuda",
                    false,
                )
            })?;

        Ok((ActiveDevice::Cpu, cpu_exe, None))
    }

    async fn ensure_server_running(
        &self,
        model_path: &Path,
        context_size: u32,
    ) -> Result<(String, ActiveDevice), SubError> {
        let mut guard = self.server.lock().await;
        let (target_device, target_exe, cuda_dll_dir) = self.resolve_launch_target()?;

        if let Some(live) = guard.as_mut() {
            let alive = matches!(live.child.try_wait(), Ok(None));
            let same_spec = live.model_path == model_path
                && live.context_size == context_size
                && live.device == target_device
                && live.exe_path == target_exe;

            if alive && same_spec && self.check_health(&live.base_url()).await {
                return Ok((live.base_url(), live.device));
            }

            if let Some(old) = guard.take() {
                old.terminate().await;
            }
        }

        // First launch attempt (CUDA or CPU based on DeviceManager)
        match self
            .spawn_and_wait_healthy(
                model_path,
                context_size,
                target_device,
                &target_exe,
                cuda_dll_dir.as_deref(),
            )
            .await
        {
            Ok(live) => {
                let url = live.base_url();
                let dev = live.device;
                self.device_manager.set_engine_health(
                    EngineKind::Gguf,
                    EngineHealth {
                        ready: true,
                        active_device: dev,
                        detail: Some(format!(
                            "model={}; port={}",
                            model_path
                                .file_name()
                                .and_then(|n| n.to_str())
                                .unwrap_or("gguf"),
                            live.port
                        )),
                    },
                );
                *guard = Some(live);
                Ok((url, dev))
            }
            Err(err) if target_device == ActiveDevice::Cuda => {
                let fallback_reason =
                    format!("CUDA llama-server startup failed ({err}); falling back to CPU");
                warn!("{fallback_reason}");
                self.device_manager
                    .record_runtime_fallback(&fallback_reason);

                let (cpu_dev, cpu_exe, _) = self.resolve_launch_target()?;
                match self
                    .spawn_and_wait_healthy(model_path, context_size, cpu_dev, &cpu_exe, None)
                    .await
                {
                    Ok(live) => {
                        let url = live.base_url();
                        self.device_manager.set_engine_health(
                            EngineKind::Gguf,
                            EngineHealth {
                                ready: true,
                                active_device: ActiveDevice::Cpu,
                                detail: Some(format!(
                                    "model={}; port={}; fallback={fallback_reason}",
                                    model_path
                                        .file_name()
                                        .and_then(|n| n.to_str())
                                        .unwrap_or("gguf"),
                                    live.port
                                )),
                            },
                        );
                        *guard = Some(live);
                        Ok((url, ActiveDevice::Cpu))
                    }
                    Err(cpu_err) => {
                        self.device_manager.set_engine_health(
                            EngineKind::Gguf,
                            EngineHealth {
                                ready: false,
                                active_device: ActiveDevice::Cpu,
                                detail: Some(cpu_err.to_string()),
                            },
                        );
                        Err(cpu_err)
                    }
                }
            }
            Err(err) => {
                self.device_manager.set_engine_health(
                    EngineKind::Gguf,
                    EngineHealth {
                        ready: false,
                        active_device: target_device,
                        detail: Some(err.to_string()),
                    },
                );
                Err(err)
            }
        }
    }

    async fn spawn_and_wait_healthy(
        &self,
        model_path: &Path,
        context_size: u32,
        device: ActiveDevice,
        exe_path: &Path,
        cuda_dll_dir: Option<&Path>,
    ) -> Result<LiveLlamaServer, SubError> {
        let port = bind_ephemeral_port()?;
        let ngl = match device {
            ActiveDevice::Cuda => self.config.gpu_layers.to_string(),
            ActiveDevice::Cpu => "0".to_string(),
        };
        let ctx_str = context_size.to_string();
        let slots_str = self.config.parallel_slots.to_string();
        let port_str = port.to_string();
        let model_str = model_path.to_string_lossy().into_owned();

        let is_python_script = exe_path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("py"));

        let mut cmd = if is_python_script {
            let mut c = Command::new(&self.config.python_exe);
            c.arg("-X").arg("utf8").arg(exe_path);
            c
        } else {
            Command::new(exe_path)
        };

        cmd.args([
            "-m",
            &model_str,
            "--host",
            "127.0.0.1",
            "--port",
            &port_str,
            "-c",
            &ctx_str,
            "-np",
            &slots_str,
            "-ngl",
            &ngl,
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

        if let Some(parent) = exe_path.parent() {
            let mut path_entries: Vec<PathBuf> = Vec::new();
            if let Some(cuda_dir) = cuda_dll_dir {
                path_entries.push(cuda_dir.to_path_buf());
            }
            path_entries.push(parent.to_path_buf());
            if let Some(existing) = std::env::var_os("PATH") {
                path_entries.extend(std::env::split_paths(&existing));
            }
            if let Ok(joined) = std::env::join_paths(path_entries) {
                cmd.env("PATH", joined);
            }
        }

        #[cfg(windows)]
        {
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        let mut child = cmd.spawn().map_err(|err| {
            SubError::unavailable(
                "LLAMA_SERVER_SPAWN_FAILED",
                format!(
                    "failed to spawn llama-server at '{}': {err}",
                    exe_path.display()
                ),
                true,
            )
        })?;

        let stdout = child.stdout.take().ok_or_else(|| {
            SubError::internal("LLAMA_PIPE_ERROR", "failed to capture llama-server stdout")
        })?;
        let stderr = child.stderr.take().ok_or_else(|| {
            SubError::internal("LLAMA_PIPE_ERROR", "failed to capture llama-server stderr")
        })?;

        let stderr_tail = Arc::new(std::sync::Mutex::new(VecDeque::with_capacity(
            MAX_STDERR_TAIL_LINES,
        )));
        let tail_clone = Arc::clone(&stderr_tail);

        let stdout_task = tokio::spawn(async move {
            let mut reader = BufReader::new(stdout);
            let mut line = String::new();
            loop {
                line.clear();
                match reader.read_line(&mut line).await {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {
                        let trimmed = line.trim();
                        if !trimmed.is_empty() {
                            debug!(target: "sub_translate::llama_stdout", "{trimmed}");
                        }
                    }
                }
            }
        });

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
                            debug!(target: "sub_translate::llama_stderr", "{trimmed}");
                            let mut guard = tail_clone.lock().unwrap_or_else(|e| e.into_inner());
                            if guard.len() >= MAX_STDERR_TAIL_LINES {
                                guard.pop_front();
                            }
                            guard.push_back(trimmed.to_string());
                        }
                    }
                }
            }
        });

        let mut live = LiveLlamaServer {
            child,
            port,
            model_path: model_path.to_path_buf(),
            context_size,
            device,
            exe_path: exe_path.to_path_buf(),
            stderr_tail,
            stdout_task,
            stderr_task,
        };

        let deadline = tokio::time::Instant::now() + self.config.startup_timeout;
        let base_url = live.base_url();

        loop {
            match live.child.try_wait() {
                Ok(Some(status)) => {
                    tokio::time::sleep(Duration::from_millis(50)).await;
                    let stderr_msg = live.stderr_summary();
                    return Err(SubError::unavailable(
                        "LLAMA_SERVER_EXITED",
                        format!("llama-server exited prematurely ({status}): {stderr_msg}"),
                        true,
                    ));
                }
                Ok(None) => {}
                Err(err) => {
                    return Err(SubError::internal(
                        "LLAMA_SERVER_WAIT_ERROR",
                        format!("failed to poll llama-server status: {err}"),
                    ));
                }
            }

            if self.check_health(&base_url).await {
                info!(
                    port = live.port,
                    device = ?live.device,
                    model = %model_path.display(),
                    "llama-server ready"
                );
                return Ok(live);
            }

            if tokio::time::Instant::now() >= deadline {
                let stderr_msg = live.stderr_summary();
                live.terminate().await;
                return Err(SubError::timeout(
                    "LLAMA_SERVER_STARTUP_TIMEOUT",
                    format!(
                        "llama-server did not become healthy within {}s: {stderr_msg}",
                        self.config.startup_timeout.as_secs()
                    ),
                ));
            }

            tokio::time::sleep(Duration::from_millis(150)).await;
        }
    }

    async fn check_health(&self, base_url: &str) -> bool {
        let url = format!("{base_url}/health");
        let Ok(Ok(resp)) =
            tokio::time::timeout(Duration::from_secs(2), self.http.get(&url).send()).await
        else {
            return false;
        };
        resp.status().is_success()
    }

    async fn send_chat_completion(
        &self,
        base_url: &str,
        model_id: &str,
        system_prompt: &str,
        user_prompt: &str,
    ) -> Result<String, SubError> {
        let url = format!("{base_url}/v1/chat/completions");
        let payload = ChatCompletionRequest {
            model: model_id,
            messages: vec![
                ChatMessage {
                    role: "system",
                    content: system_prompt,
                },
                ChatMessage {
                    role: "user",
                    content: user_prompt,
                },
            ],
            temperature: 0.3,
            max_tokens: 1536,
            stream: false,
            chat_template_kwargs: ChatTemplateKwargs {
                enable_thinking: false,
            },
        };

        let resp = tokio::time::timeout(
            self.config.request_timeout,
            self.http.post(&url).json(&payload).send(),
        )
        .await
        .map_err(|_| {
            SubError::timeout(
                "LLAMA_REQUEST_TIMEOUT",
                format!(
                    "llama-server request timed out after {}s",
                    self.config.request_timeout.as_secs()
                ),
            )
        })?
        .map_err(|err| {
            SubError::upstream(
                "LLAMA_HTTP_ERROR",
                format!("failed to reach llama-server: {err}"),
                true,
            )
        })?;

        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            return Err(SubError::upstream(
                "LLAMA_SERVER_HTTP_ERROR",
                format!("llama-server returned HTTP {status}: {body}"),
                status.is_server_error() || status.as_u16() == 429,
            ));
        }

        let parsed: ChatCompletionResponse = serde_json::from_str(&body).map_err(|err| {
            SubError::upstream(
                "LLAMA_BAD_JSON",
                format!("invalid chat completion JSON from llama-server: {err}"),
                true,
            )
        })?;

        let content = parsed
            .choices
            .into_iter()
            .next()
            .and_then(|c| c.message.and_then(|m| m.content).or(c.text))
            .unwrap_or_default();

        if content.trim().is_empty() {
            return Err(SubError::upstream(
                "LLAMA_EMPTY_COMPLETION",
                "llama-server returned empty completion content",
                true,
            ));
        }

        Ok(content)
    }

    async fn infer_with_cuda_fallback(
        &self,
        model_path: &Path,
        context_size: u32,
        model_id: &str,
        system_prompt: &str,
        user_prompt: &str,
    ) -> Result<String, SubError> {
        let (base_url, active_dev) = self.ensure_server_running(model_path, context_size).await?;
        match self
            .send_chat_completion(&base_url, model_id, system_prompt, user_prompt)
            .await
        {
            Ok(text) => Ok(text),
            Err(err) => {
                let err_msg = err.to_string();
                let should_fallback_to_cpu = active_dev == ActiveDevice::Cuda
                    && (is_cuda_or_oom_error(&err_msg) || self.server_crashed().await);

                if should_fallback_to_cpu {
                    let reason = format!(
                        "Runtime CUDA failure during GGUF inference ({err_msg}); falling back to CPU"
                    );
                    warn!("{reason}");
                    self.device_manager.record_runtime_fallback(&reason);
                    self.shutdown_silent().await;

                    let (cpu_url, cpu_dev) =
                        self.ensure_server_running(model_path, context_size).await?;
                    debug_assert_eq!(cpu_dev, ActiveDevice::Cpu);
                    return self
                        .send_chat_completion(&cpu_url, model_id, system_prompt, user_prompt)
                        .await;
                }

                // If server crashed while on CPU, restart once cleanly
                if self.server_crashed().await {
                    warn!("CPU llama-server crashed ({err_msg}); restarting once");
                    self.shutdown_silent().await;
                    let (retry_url, _) =
                        self.ensure_server_running(model_path, context_size).await?;
                    return self
                        .send_chat_completion(&retry_url, model_id, system_prompt, user_prompt)
                        .await;
                }

                Err(err)
            }
        }
    }

    async fn server_crashed(&self) -> bool {
        let mut guard = self.server.lock().await;
        if let Some(live) = guard.as_mut() {
            !matches!(live.child.try_wait(), Ok(None))
        } else {
            true
        }
    }

    async fn shutdown_silent(&self) {
        let mut guard = self.server.lock().await;
        if let Some(live) = guard.take() {
            live.terminate().await;
        }
    }
}

#[async_trait]
impl Translator for LocalGgufTranslator {
    async fn translate_batch(&self, req: TranslateRequest) -> Result<TranslateResponse, SubError> {
        let (context_size, system_prompt_override) = match &req.tier_config {
            TierConfig::LocalGguf {
                context_size,
                system_prompt_override,
                ..
            } => (
                context_size
                    .unwrap_or(self.config.default_context_size)
                    .max(512),
                system_prompt_override.as_deref(),
            ),
            other => {
                return Err(SubError::invalid_input(
                    "TIER_MISMATCH",
                    format!(
                        "LocalGgufTranslator received incompatible tier {:?}",
                        other.tier()
                    ),
                ));
            }
        };

        let model_id = self.model_id(&req.tier_config);
        let warning = canonical_tier_warning(TranslationTier::LocalGguf);

        let coalesced = coalesce_asr_segments(&req.cues, self.config.coalesce_max_gap_ms);
        if coalesced.is_empty() {
            return Ok(TranslateResponse {
                cues: Vec::new(),
                warning,
                model_id,
            });
        }

        let model_path = self.resolve_model_path(Some(&req.tier_config))?;

        let mut all_cues: Vec<SubtitleCue> = Vec::with_capacity(coalesced.len());
        let mut rolling_context = req.context_before.clone();

        for chunk in coalesced.chunks(MAX_LLM_BATCH_CUES) {
            let prompts = build_translation_prompts(
                chunk,
                &rolling_context,
                &req.glossary,
                &req.source_lang,
                &req.target_lang,
                system_prompt_override,
            );

            let raw_output = self
                .infer_with_cuda_fallback(
                    &model_path,
                    context_size,
                    &model_id,
                    &prompts.system,
                    &prompts.user,
                )
                .await?;

            let translated_lines = match parse_translation_response(&raw_output, chunk.len()) {
                Ok(lines) => lines,
                Err(parse_err) if chunk.len() > 1 => {
                    warn!(
                        error = %parse_err,
                        batch_len = chunk.len(),
                        "Batch JSON parse failed; retrying segments individually to avoid dropping window"
                    );
                    let mut recovered = Vec::with_capacity(chunk.len());
                    let mut single_ctx = rolling_context.clone();
                    for seg in chunk {
                        let single_slice = std::slice::from_ref(seg);
                        let single_prompts = build_translation_prompts(
                            single_slice,
                            &single_ctx,
                            &req.glossary,
                            &req.source_lang,
                            &req.target_lang,
                            system_prompt_override,
                        );
                        let single_raw = self
                            .infer_with_cuda_fallback(
                                &model_path,
                                context_size,
                                &model_id,
                                &single_prompts.system,
                                &single_prompts.user,
                            )
                            .await?;
                        let line = parse_translation_response(&single_raw, 1)
                            .ok()
                            .and_then(|mut v| v.pop())
                            .unwrap_or_else(|| {
                                let cleaned = crate::prompt::strip_thinking_and_fences(&single_raw);
                                let first = cleaned
                                    .lines()
                                    .find(|l| !l.trim().is_empty())
                                    .unwrap_or(seg.text.trim());
                                first.trim().trim_matches('"').to_string()
                            });
                        let tmp_cues = build_subtitle_cues(
                            &req.media_id,
                            &req.source_lang,
                            TranslationTier::LocalGguf,
                            &warning,
                            single_slice,
                            vec![line.clone()],
                        );
                        single_ctx.extend(tmp_cues);
                        recovered.push(line);
                    }
                    recovered
                }
                Err(err) => return Err(err),
            };
            let batch_cues = build_subtitle_cues(
                &req.media_id,
                &req.source_lang,
                TranslationTier::LocalGguf,
                &warning,
                chunk,
                translated_lines,
            );

            rolling_context.extend(batch_cues.iter().cloned());
            all_cues.extend(batch_cues);
        }

        Ok(TranslateResponse {
            cues: all_cues,
            warning,
            model_id,
        })
    }

    fn tier(&self) -> TranslationTier {
        TranslationTier::LocalGguf
    }

    fn model_id(&self, cfg: &TierConfig) -> String {
        self.resolve_model_id_from_cfg(cfg)
    }

    async fn warmup(&self) -> Result<(), SubError> {
        let model_path = self.resolve_model_path(None)?;
        let (_url, _dev) = self
            .ensure_server_running(&model_path, self.config.default_context_size)
            .await?;
        Ok(())
    }

    async fn analyze_movie_context(
        &self,
        segments: &[sub_types::AsrSegment],
        source_lang: &str,
        tier_config: &TierConfig,
    ) -> Result<MovieContextAnalysis, SubError> {
        if segments.is_empty() {
            return Ok(MovieContextAnalysis::default());
        }
        let context_size = match tier_config {
            TierConfig::LocalGguf { context_size, .. } => context_size
                .unwrap_or(self.config.default_context_size)
                .max(512),
            _ => self.config.default_context_size.max(512),
        };
        let model_path = self.resolve_model_path(Some(tier_config))?;
        let model_id = self.model_id(tier_config);
        let prompts = build_context_analysis_prompts(segments, source_lang);
        let raw = self
            .infer_with_cuda_fallback(
                &model_path,
                context_size,
                &model_id,
                &prompts.system,
                &prompts.user,
            )
            .await?;
        Ok(parse_context_analysis_response(&raw))
    }
}

fn bind_ephemeral_port() -> Result<u16, SubError> {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").map_err(|err| {
        SubError::internal(
            "PORT_BIND_FAILED",
            format!("failed to bind ephemeral loopback port for llama-server: {err}"),
        )
    })?;
    let port = listener
        .local_addr()
        .map_err(|err| SubError::internal("PORT_ADDR_FAILED", err.to_string()))?
        .port();
    drop(listener);
    Ok(port)
}

fn is_cuda_or_oom_error(msg: &str) -> bool {
    let lower = msg.to_ascii_lowercase();
    lower.contains("cuda")
        || lower.contains("out of memory")
        || lower.contains("oom")
        || lower.contains("vram")
        || lower.contains("cublas")
        || lower.contains("cudamalloc")
        || lower.contains("ggml_cuda")
        || lower.contains("http 500")
        || lower.contains("500 internal server error")
}
