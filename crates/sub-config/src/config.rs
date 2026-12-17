use std::path::PathBuf;

use clap::{Parser, ValueEnum};
use serde::{Deserialize, Serialize};
use sub_types::{DevicePreference, SubError};

use crate::discovery::{
    discover_python_exe, discover_tool_exe, DiscoveryRoots, ModelDiscovery, DEFAULT_ASR_MODEL_FAST,
    DEFAULT_ASR_MODEL_JA, DEFAULT_ASR_MODEL_MULTI,
};
use crate::validation::{validate_host, validate_port};

pub const DEFAULT_HOST: &str = "127.0.0.1";
pub const DEFAULT_PORT: u16 = 8765;
pub const DEFAULT_GGUF_CONTEXT_SIZE: u32 = 4096;
pub const DEFAULT_GGUF_PARALLEL_SLOTS: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliDevicePreference {
    Auto,
    Cuda,
    Cpu,
}

impl From<CliDevicePreference> for DevicePreference {
    fn from(value: CliDevicePreference) -> Self {
        match value {
            CliDevicePreference::Auto => DevicePreference::Auto,
            CliDevicePreference::Cuda => DevicePreference::Cuda,
            CliDevicePreference::Cpu => DevicePreference::Cpu,
        }
    }
}

#[derive(Debug, Clone, Parser)]
#[command(
    name = "sub-server",
    about = "Hybrid local video & HLS subtitle translation server"
)]
pub struct CliArgs {
    /// Server bind host address
    #[arg(long, env = "SUB_HOST", default_value = DEFAULT_HOST)]
    pub host: String,

    /// Server bind TCP port
    #[arg(long, env = "SUB_PORT", default_value_t = DEFAULT_PORT)]
    pub port: u16,

    /// Compute device preference (auto, cuda, cpu)
    #[arg(long, env = "SUB_DEVICE", value_enum, default_value_t = CliDevicePreference::Auto)]
    pub device: CliDevicePreference,

    /// Base directory for SQLite cache, uploads, and temp files
    #[arg(long, env = "SUB_DATA_DIR")]
    pub data_dir: Option<PathBuf>,

    /// Explicit SQLite cache database file path
    #[arg(long, env = "SUB_CACHE_DB_PATH")]
    pub cache_db_path: Option<PathBuf>,

    /// Explicit directory for uploaded media files
    #[arg(long, env = "SUB_UPLOADS_DIR")]
    pub uploads_dir: Option<PathBuf>,

    /// Explicit temporary working directory
    #[arg(long, env = "SUB_TMP_DIR")]
    pub tmp_dir: Option<PathBuf>,

    /// Runtime directory containing cuda/, llama_cuda/, llama_cpu/, models/
    #[arg(long, env = "SUB_RUNTIME_DIR")]
    pub runtime_dir: Option<PathBuf>,

    /// Path to Python executable used for VAD / ASR workers
    #[arg(long, env = "SUB_PYTHON_EXE")]
    pub python_exe: Option<PathBuf>,

    /// Path to ffmpeg executable
    #[arg(long, env = "SUB_FFMPEG_EXE")]
    pub ffmpeg_exe: Option<PathBuf>,

    /// Path to ffprobe executable
    #[arg(long, env = "SUB_FFPROBE_EXE")]
    pub ffprobe_exe: Option<PathBuf>,

    /// Explicit path to local uncensored/abliterated GGUF model file
    #[arg(long, env = "SUB_GGUF_PATH")]
    pub gguf_path: Option<PathBuf>,

    /// Context window size for llama-server (default 4096 for 8 GiB VRAM safety)
    #[arg(long, env = "SUB_GGUF_CONTEXT_SIZE", default_value_t = DEFAULT_GGUF_CONTEXT_SIZE)]
    pub gguf_context_size: u32,

    /// Parallel decoding slots for llama-server
    #[arg(long, env = "SUB_GGUF_PARALLEL_SLOTS", default_value_t = DEFAULT_GGUF_PARALLEL_SLOTS)]
    pub gguf_parallel_slots: u32,

    /// Default ASR model override (applies to Japanese-first default unless --asr-model-ja is set)
    #[arg(long, env = "SUB_ASR_MODEL")]
    pub asr_model: Option<String>,

    /// Japanese-first ASR model ID or local CT2 snapshot path
    #[arg(long, env = "SUB_ASR_MODEL_JA")]
    pub asr_model_ja: Option<String>,

    /// Multi-language ASR model ID or local CT2 snapshot path
    #[arg(long, env = "SUB_ASR_MODEL_MULTI")]
    pub asr_model_multi: Option<String>,

    /// Fast/lightweight ASR model ID or local CT2 snapshot path
    #[arg(long, env = "SUB_ASR_FAST_MODEL")]
    pub asr_fast_model: Option<String>,

    /// Static local Web UI directory
    #[arg(long, env = "SUB_WEB_UI_DIR")]
    pub web_ui_dir: Option<PathBuf>,

    /// Disable automatic worker pre-warming on server startup
    #[arg(long = "no-warmup", env = "SUB_NO_WARMUP", default_value_t = false)]
    pub no_warmup: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppConfig {
    pub host: String,
    pub port: u16,
    pub device: DevicePreference,
    pub data_dir: PathBuf,
    pub cache_db_path: PathBuf,
    pub uploads_dir: PathBuf,
    pub tmp_dir: PathBuf,
    pub runtime_dir: PathBuf,
    pub python_exe: PathBuf,
    pub ffmpeg_exe: PathBuf,
    pub ffprobe_exe: PathBuf,
    pub gguf_model_path: Option<PathBuf>,
    pub gguf_context_size: u32,
    pub gguf_parallel_slots: u32,
    pub asr_default_model_ja: String,
    pub asr_default_model_multi: String,
    pub asr_fast_model: String,
    pub web_ui_dir: PathBuf,
    pub warmup_on_start: bool,
}

impl Default for AppConfig {
    fn default() -> Self {
        let base_dir = default_base_dir();
        let data_dir = base_dir.join("data");
        let runtime_dir = base_dir.join("runtime");

        let python_exe =
            discover_python_exe(&base_dir, &runtime_dir).unwrap_or_else(|| PathBuf::from("python"));
        let ffmpeg_exe =
            discover_tool_exe(&runtime_dir, "ffmpeg").unwrap_or_else(|| PathBuf::from("ffmpeg"));
        let ffprobe_exe =
            discover_tool_exe(&runtime_dir, "ffprobe").unwrap_or_else(|| PathBuf::from("ffprobe"));

        Self {
            host: DEFAULT_HOST.to_string(),
            port: DEFAULT_PORT,
            device: DevicePreference::Auto,
            cache_db_path: data_dir.join("cache.sqlite"),
            uploads_dir: data_dir.join("uploads"),
            tmp_dir: data_dir.join("tmp"),
            data_dir,
            runtime_dir,
            python_exe,
            ffmpeg_exe,
            ffprobe_exe,
            gguf_model_path: None,
            gguf_context_size: DEFAULT_GGUF_CONTEXT_SIZE,
            gguf_parallel_slots: DEFAULT_GGUF_PARALLEL_SLOTS,
            asr_default_model_ja: DEFAULT_ASR_MODEL_JA.to_string(),
            asr_default_model_multi: DEFAULT_ASR_MODEL_MULTI.to_string(),
            asr_fast_model: DEFAULT_ASR_MODEL_FAST.to_string(),
            web_ui_dir: default_web_ui_dir(&base_dir),
            warmup_on_start: true,
        }
    }
}

impl AppConfig {
    /// Parses CLI arguments and environment variables from the current process.
    pub fn from_cli() -> Result<Self, SubError> {
        let args = CliArgs::parse();
        Self::from_cli_args(args)
    }

    /// Parses CLI arguments from an explicit iterator (useful for tests).
    pub fn try_from_args_iter<I, T>(iter: I) -> Result<Self, SubError>
    where
        I: IntoIterator<Item = T>,
        T: Into<std::ffi::OsString> + Clone,
    {
        let args = CliArgs::try_parse_from(iter)
            .map_err(|err| SubError::invalid_input("CLI_PARSE_ERROR", err.to_string()))?;
        Self::from_cli_args(args)
    }

    /// Builds and validates `AppConfig` from parsed `CliArgs`, running runtime
    /// and model auto-discovery.
    pub fn from_cli_args(args: CliArgs) -> Result<Self, SubError> {
        let host = validate_host(&args.host)?;
        let port = validate_port(args.port)?;
        if args.gguf_context_size == 0 {
            return Err(SubError::invalid_input(
                "INVALID_GGUF_CONTEXT_SIZE",
                "gguf_context_size must be greater than 0",
            ));
        }
        if args.gguf_parallel_slots == 0 {
            return Err(SubError::invalid_input(
                "INVALID_GGUF_PARALLEL_SLOTS",
                "gguf_parallel_slots must be greater than 0",
            ));
        }

        let base_dir = default_base_dir();
        let data_dir = args.data_dir.unwrap_or_else(|| base_dir.join("data"));
        let cache_db_path = args
            .cache_db_path
            .unwrap_or_else(|| data_dir.join("cache.sqlite"));
        let uploads_dir = args.uploads_dir.unwrap_or_else(|| data_dir.join("uploads"));
        let tmp_dir = args.tmp_dir.unwrap_or_else(|| data_dir.join("tmp"));
        let runtime_dir = args.runtime_dir.unwrap_or_else(|| base_dir.join("runtime"));

        let discovery =
            ModelDiscovery::discover(&base_dir, &runtime_dir, args.python_exe.as_deref());

        let python_exe = args
            .python_exe
            .or_else(|| discovery.python_exe.clone())
            .unwrap_or_else(|| PathBuf::from("python"));
        let ffmpeg_exe = args
            .ffmpeg_exe
            .or_else(|| discovery.ffmpeg_exe.clone())
            .unwrap_or_else(|| PathBuf::from("ffmpeg"));
        let ffprobe_exe = args
            .ffprobe_exe
            .or_else(|| discovery.ffprobe_exe.clone())
            .unwrap_or_else(|| PathBuf::from("ffprobe"));

        let gguf_model_path = args
            .gguf_path
            .or_else(|| discovery.preferred_gguf_path.clone());

        let asr_default_model_ja = args
            .asr_model_ja
            .filter(|s| !s.trim().is_empty())
            .or_else(|| args.asr_model.filter(|s| !s.trim().is_empty()))
            .unwrap_or_else(|| DEFAULT_ASR_MODEL_JA.to_string());
        let asr_default_model_multi = args
            .asr_model_multi
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_ASR_MODEL_MULTI.to_string());
        let asr_fast_model = args
            .asr_fast_model
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_ASR_MODEL_FAST.to_string());

        let web_ui_dir = args
            .web_ui_dir
            .unwrap_or_else(|| default_web_ui_dir(&base_dir));

        Ok(Self {
            host,
            port,
            device: args.device.into(),
            data_dir,
            cache_db_path,
            uploads_dir,
            tmp_dir,
            runtime_dir,
            python_exe,
            ffmpeg_exe,
            ffprobe_exe,
            gguf_model_path,
            gguf_context_size: args.gguf_context_size,
            gguf_parallel_slots: args.gguf_parallel_slots,
            asr_default_model_ja,
            asr_default_model_multi,
            asr_fast_model,
            web_ui_dir,
            warmup_on_start: !args.no_warmup,
        })
    }

    /// Creates `data_dir`, `uploads_dir`, `tmp_dir`, and the parent directory of
    /// `cache_db_path` if they do not already exist.
    pub fn ensure_directories(&self) -> Result<(), SubError> {
        std::fs::create_dir_all(&self.data_dir)?;
        if let Some(parent) = self.cache_db_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::create_dir_all(&self.uploads_dir)?;
        std::fs::create_dir_all(&self.tmp_dir)?;
        Ok(())
    }

    /// Runs model & runtime auto-discovery against this config's `runtime_dir`,
    /// `python_exe`, and the active environment's HuggingFace cache.
    pub fn discover_models(&self) -> ModelDiscovery {
        let base_dir = default_base_dir();
        ModelDiscovery::discover(&base_dir, &self.runtime_dir, Some(&self.python_exe))
    }

    /// Runs model & runtime auto-discovery against explicit roots (for tests).
    pub fn discover_models_in(&self, roots: DiscoveryRoots) -> ModelDiscovery {
        ModelDiscovery::discover_in(roots)
    }

    /// Returns the discovered `runtime/cuda` DLL directory if present.
    pub fn cuda_dll_dir(&self) -> Option<PathBuf> {
        let dir = self.runtime_dir.join("cuda");
        dir.is_dir().then_some(dir)
    }

    /// Returns the discovered `runtime/llama_cuda/llama-server.exe` path if present.
    pub fn llama_cuda_exe(&self) -> Option<PathBuf> {
        self.discover_models().llama_cuda_exe
    }

    /// Returns the discovered `runtime/llama_cpu/llama-server.exe` path if present.
    pub fn llama_cpu_exe(&self) -> Option<PathBuf> {
        self.discover_models().llama_cpu_exe
    }

    /// Returns the discovered `silero_vad_v6.onnx` path if present.
    pub fn silero_vad_path(&self) -> Option<PathBuf> {
        self.discover_models().silero_vad_path
    }
}

fn has_project_markers(dir: &std::path::Path) -> bool {
    dir.join("runtime").is_dir() || dir.join("web_ui").is_dir()
}

fn default_base_dir() -> PathBuf {
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    if has_project_markers(&cwd) {
        return cwd;
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent();
        for _ in 0..5 {
            let Some(dir) = cur else {
                break;
            };
            if has_project_markers(dir) {
                return dir.to_path_buf();
            }
            cur = dir.parent();
        }
    }
    cwd
}

fn default_web_ui_dir(base_dir: &std::path::Path) -> PathBuf {
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    if base_dir == cwd {
        PathBuf::from("web_ui")
    } else {
        base_dir.join("web_ui")
    }
}
