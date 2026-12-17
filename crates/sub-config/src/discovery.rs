use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

pub const DEFAULT_ASR_MODEL_JA: &str = "kotoba-tech/kotoba-whisper-v2.0-faster";
pub const DEFAULT_ASR_MODEL_MULTI: &str = "mobiuslabsgmbh/faster-whisper-large-v3-turbo";
pub const DEFAULT_ASR_MODEL_FAST: &str = "Systran/faster-whisper-small";

const KNOWN_CT2_WHISPER_MODELS: &[&str] = &[
    DEFAULT_ASR_MODEL_JA,
    DEFAULT_ASR_MODEL_MULTI,
    DEFAULT_ASR_MODEL_FAST,
];

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscoveredGguf {
    pub path: PathBuf,
    pub file_name: String,
    pub is_abliterated_or_uncensored: bool,
    pub source: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscoveredCt2Model {
    pub model_id: String,
    pub repo_dir_name: String,
    pub snapshot_path: PathBuf,
}

#[derive(Debug, Clone, Default)]
pub struct DiscoveryRoots {
    pub base_dir: PathBuf,
    pub runtime_dir: PathBuf,
    pub hf_hub_dirs: Vec<PathBuf>,
    pub python_exe: Option<PathBuf>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelDiscovery {
    pub hf_hub_dirs: Vec<PathBuf>,
    pub runtime_models_dir: PathBuf,
    pub gguf_models: Vec<DiscoveredGguf>,
    pub preferred_gguf_path: Option<PathBuf>,
    pub ct2_whisper_models: Vec<DiscoveredCt2Model>,
    pub silero_vad_path: Option<PathBuf>,
    pub llama_cuda_exe: Option<PathBuf>,
    pub llama_cpu_exe: Option<PathBuf>,
    pub cuda_dll_dir: Option<PathBuf>,
    pub python_exe: Option<PathBuf>,
    pub ffmpeg_exe: Option<PathBuf>,
    pub ffprobe_exe: Option<PathBuf>,
}

impl ModelDiscovery {
    /// Runs model and runtime discovery using the active process environment.
    pub fn discover(base_dir: &Path, runtime_dir: &Path, explicit_python: Option<&Path>) -> Self {
        let mut hf_hub_dirs = Vec::new();
        if let Some(hub_dir) = resolve_hf_hub_cache_dir() {
            hf_hub_dirs.push(hub_dir);
        }

        let resolved_python = explicit_python
            .filter(|p| !p.as_os_str().is_empty())
            .map(PathBuf::from)
            .or_else(|| discover_python_exe(base_dir, runtime_dir));

        Self::discover_in(DiscoveryRoots {
            base_dir: base_dir.to_path_buf(),
            runtime_dir: runtime_dir.to_path_buf(),
            hf_hub_dirs,
            python_exe: resolved_python,
        })
    }

    /// Runs deterministic model and runtime discovery against explicit roots
    /// (useful for unit tests with temporary directory fixtures).
    pub fn discover_in(roots: DiscoveryRoots) -> Self {
        let runtime_models_dir = roots.runtime_dir.join("models");
        let gguf_models = discover_gguf_models(&runtime_models_dir, &roots.hf_hub_dirs);
        let preferred_gguf_path = gguf_models.first().map(|g| g.path.clone());

        let ct2_whisper_models = discover_known_ct2_models(&runtime_models_dir, &roots.hf_hub_dirs);

        let python_exe = roots
            .python_exe
            .clone()
            .or_else(|| discover_python_exe(&roots.base_dir, &roots.runtime_dir));

        let silero_vad_path = discover_silero_vad(
            &roots.runtime_dir,
            &runtime_models_dir,
            python_exe.as_deref(),
        );

        let llama_cuda_exe = find_llama_server(&roots.runtime_dir.join("llama_cuda"));
        let llama_cpu_exe = find_llama_server(&roots.runtime_dir.join("llama_cpu"));
        let cuda_dir = roots.runtime_dir.join("cuda");
        let cuda_dll_dir = if cuda_dir.is_dir() {
            Some(cuda_dir)
        } else {
            None
        };

        let ffmpeg_exe = discover_tool_exe(&roots.runtime_dir, "ffmpeg");
        let ffprobe_exe = discover_tool_exe(&roots.runtime_dir, "ffprobe");

        Self {
            hf_hub_dirs: roots.hf_hub_dirs,
            runtime_models_dir,
            gguf_models,
            preferred_gguf_path,
            ct2_whisper_models,
            silero_vad_path,
            llama_cuda_exe,
            llama_cpu_exe,
            cuda_dll_dir,
            python_exe,
            ffmpeg_exe,
            ffprobe_exe,
        }
    }

    /// Resolves a HuggingFace model ID (e.g. `kotoba-tech/kotoba-whisper-v2.0-faster`)
    /// or local directory path to an existing local CTranslate2 snapshot directory.
    pub fn resolve_ct2_model_path(&self, model_id_or_path: &str) -> Option<PathBuf> {
        let trimmed = model_id_or_path.trim();
        if trimmed.is_empty() {
            return None;
        }

        let direct = Path::new(trimmed);
        if direct.is_dir() && direct.join("model.bin").is_file() {
            return Some(direct.to_path_buf());
        }

        if let Some(found) = self
            .ct2_whisper_models
            .iter()
            .find(|m| m.model_id.eq_ignore_ascii_case(trimmed))
        {
            return Some(found.snapshot_path.clone());
        }

        resolve_ct2_in_roots(trimmed, &self.runtime_models_dir, &self.hf_hub_dirs)
    }

    /// Checks whether `runtime/cuda` contains key CUDA runtime DLLs (`cublas64_12.dll` or `cudart64_12.dll`).
    pub fn has_cuda_runtime_dlls(&self) -> bool {
        let Some(dir) = &self.cuda_dll_dir else {
            return false;
        };
        dir.join("cublas64_12.dll").is_file() || dir.join("cudart64_12.dll").is_file()
    }
}

/// Resolves the HuggingFace Hub cache directory from `HF_HUB_CACHE`, `HF_HOME`, or
/// `%USERPROFILE%\.cache\huggingface\hub` (`$HOME/.cache/huggingface/hub` on Unix).
pub fn resolve_hf_hub_cache_dir() -> Option<PathBuf> {
    resolve_hf_hub_cache_dir_with(|key| std::env::var(key).ok())
}

pub fn resolve_hf_hub_cache_dir_with<F>(get_env: F) -> Option<PathBuf>
where
    F: Fn(&str) -> Option<String>,
{
    if let Some(val) = get_env("HF_HUB_CACHE") {
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed));
        }
    }

    if let Some(val) = get_env("HF_HOME") {
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed).join("hub"));
        }
    }

    for home_key in ["USERPROFILE", "HOME"] {
        if let Some(val) = get_env(home_key) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return Some(
                    PathBuf::from(trimmed)
                        .join(".cache")
                        .join("huggingface")
                        .join("hub"),
                );
            }
        }
    }

    None
}

/// Converts a HuggingFace repo ID (`org/repo`) to cache directory name (`models--org--repo`).
pub fn hf_repo_dir_name(model_id: &str) -> String {
    format!("models--{}", model_id.trim().replace('/', "--"))
}

fn discover_gguf_models(runtime_models_dir: &Path, hf_hub_dirs: &[PathBuf]) -> Vec<DiscoveredGguf> {
    let mut found = Vec::new();
    let mut seen_paths = BTreeSet::new();

    if runtime_models_dir.is_dir() {
        let mut files = Vec::new();
        collect_gguf_files_recursive(runtime_models_dir, 4, &mut files);
        for path in files {
            if seen_paths.insert(path.clone()) {
                found.push(make_discovered_gguf(path, "runtime_models"));
            }
        }
    }

    for hub_dir in hf_hub_dirs {
        if !hub_dir.is_dir() {
            continue;
        }
        let Ok(entries) = std::fs::read_dir(hub_dir) else {
            continue;
        };
        let mut repo_dirs: Vec<PathBuf> = entries
            .filter_map(|e| e.ok().map(|entry| entry.path()))
            .filter(|p| {
                p.is_dir()
                    && p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|name| name.starts_with("models--"))
            })
            .collect();
        repo_dirs.sort();

        for repo_dir in repo_dirs {
            if let Some(active_snap) = resolve_hf_snapshot(&repo_dir, false) {
                let mut files = Vec::new();
                collect_gguf_files_recursive(&active_snap, 3, &mut files);
                for path in files {
                    if seen_paths.insert(path.clone()) {
                        found.push(make_discovered_gguf(path, "hf_cache"));
                    }
                }
            }

            let snapshots_dir = repo_dir.join("snapshots");
            if snapshots_dir.is_dir() {
                if let Ok(snaps) = std::fs::read_dir(&snapshots_dir) {
                    let mut snap_paths: Vec<PathBuf> = snaps
                        .filter_map(|e| e.ok().map(|entry| entry.path()))
                        .filter(|p| p.is_dir())
                        .collect();
                    snap_paths.sort();
                    for snap in snap_paths {
                        let mut files = Vec::new();
                        collect_gguf_files_recursive(&snap, 3, &mut files);
                        for path in files {
                            if seen_paths.insert(path.clone()) {
                                found.push(make_discovered_gguf(path, "hf_cache"));
                            }
                        }
                    }
                }
            }
        }
    }

    found.sort_by_key(gguf_sort_key);
    found
}

fn collect_gguf_files_recursive(dir: &Path, max_depth: usize, out: &mut Vec<PathBuf>) {
    if max_depth == 0 || !dir.is_dir() {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|x| x.path())).collect();
    paths.sort();

    for path in paths {
        if path.is_dir() {
            collect_gguf_files_recursive(&path, max_depth - 1, out);
        } else if is_valid_gguf_file(&path) {
            out.push(path);
        }
    }
}

fn is_valid_gguf_file(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    let is_gguf = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"));
    if !is_gguf {
        return false;
    }
    std::fs::metadata(path).is_ok_and(|meta| meta.len() > 0)
}

fn make_discovered_gguf(path: PathBuf, source: &str) -> DiscoveredGguf {
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default()
        .to_string();
    let lower_full = path.to_string_lossy().to_ascii_lowercase();
    let is_abliterated_or_uncensored =
        lower_full.contains("abliterated") || lower_full.contains("uncensored");

    DiscoveredGguf {
        path,
        file_name,
        is_abliterated_or_uncensored,
        source: source.to_string(),
    }
}

fn gguf_sort_key(item: &DiscoveredGguf) -> (u8, u8, String) {
    let lower_name = item.file_name.to_ascii_lowercase();
    let model_rank = if item.is_abliterated_or_uncensored {
        0
    } else if lower_name == "qwen3-4b-instruct-2507-q4_k_m.gguf" {
        1
    } else if lower_name == "qwen3-8b-iq4_xs.gguf" {
        2
    } else {
        3
    };
    let source_rank = if item.source == "runtime_models" {
        0
    } else {
        1
    };
    (
        model_rank,
        source_rank,
        item.path.to_string_lossy().to_ascii_lowercase(),
    )
}

fn discover_known_ct2_models(
    runtime_models_dir: &Path,
    hf_hub_dirs: &[PathBuf],
) -> Vec<DiscoveredCt2Model> {
    let mut results = Vec::new();
    for model_id in KNOWN_CT2_WHISPER_MODELS {
        if let Some(snapshot_path) = resolve_ct2_in_roots(model_id, runtime_models_dir, hf_hub_dirs)
        {
            results.push(DiscoveredCt2Model {
                model_id: (*model_id).to_string(),
                repo_dir_name: hf_repo_dir_name(model_id),
                snapshot_path,
            });
        }
    }
    results
}

fn resolve_ct2_in_roots(
    model_id: &str,
    runtime_models_dir: &Path,
    hf_hub_dirs: &[PathBuf],
) -> Option<PathBuf> {
    let repo_dir_name = hf_repo_dir_name(model_id);
    let short_name = model_id.rsplit('/').next().unwrap_or(model_id);

    for candidate in [
        runtime_models_dir.join(short_name),
        runtime_models_dir.join(model_id.replace('/', "--")),
        runtime_models_dir.join(&repo_dir_name),
    ] {
        if candidate.is_dir() && candidate.join("model.bin").is_file() {
            return Some(candidate);
        }
    }

    for hub_dir in hf_hub_dirs {
        let repo_dir = hub_dir.join(&repo_dir_name);
        if repo_dir.is_dir() {
            if let Some(snap) = resolve_hf_snapshot(&repo_dir, true) {
                return Some(snap);
            }
        }
    }

    None
}

/// Resolves the active snapshot directory for a HuggingFace cache repo directory
/// (`models--<org>--<repo>`), checking `refs/main` first and falling back to
/// sorted `snapshots/*` entries.
pub fn resolve_hf_snapshot(repo_dir: &Path, require_model_bin: bool) -> Option<PathBuf> {
    let snapshots_dir = repo_dir.join("snapshots");
    if !snapshots_dir.is_dir() {
        return None;
    }

    let is_valid_snap = |snap: &Path| -> bool {
        if !snap.is_dir() {
            return false;
        }
        if require_model_bin {
            snap.join("model.bin").is_file()
        } else {
            std::fs::read_dir(snap)
                .ok()
                .is_some_and(|mut it| it.next().is_some())
        }
    };

    let refs_main = repo_dir.join("refs").join("main");
    if let Ok(rev) = std::fs::read_to_string(&refs_main) {
        let rev_trimmed = rev.trim();
        if !rev_trimmed.is_empty() {
            let preferred = snapshots_dir.join(rev_trimmed);
            if is_valid_snap(&preferred) {
                return Some(preferred);
            }
        }
    }

    let Ok(entries) = std::fs::read_dir(&snapshots_dir) else {
        return None;
    };
    let mut snap_paths: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|entry| entry.path()))
        .filter(|p| p.is_dir())
        .collect();
    snap_paths.sort();

    snap_paths.into_iter().find(|p| is_valid_snap(p))
}

fn discover_silero_vad(
    runtime_dir: &Path,
    runtime_models_dir: &Path,
    python_exe: Option<&Path>,
) -> Option<PathBuf> {
    let candidates = [
        runtime_models_dir.join("silero_vad_v6.onnx"),
        runtime_dir.join("silero_vad_v6.onnx"),
    ];
    for candidate in candidates {
        if candidate.is_file() {
            return Some(candidate);
        }
    }

    if let Some(py) = python_exe {
        if let Some(found) = find_silero_from_python_exe(py) {
            return Some(found);
        }
    }

    // Fallback scan of standard Python locations on Windows if python_exe wasn't an absolute path
    if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
        let programs_py = PathBuf::from(local_app_data)
            .join("Programs")
            .join("Python");
        if programs_py.is_dir() {
            if let Ok(entries) = std::fs::read_dir(&programs_py) {
                let mut py_dirs: Vec<PathBuf> = entries
                    .filter_map(|e| e.ok().map(|entry| entry.path()))
                    .filter(|p| p.is_dir())
                    .collect();
                py_dirs.sort();
                for dir in py_dirs {
                    let cand = dir
                        .join("Lib")
                        .join("site-packages")
                        .join("faster_whisper")
                        .join("assets")
                        .join("silero_vad_v6.onnx");
                    if cand.is_file() {
                        return Some(cand);
                    }
                }
            }
        }
    }

    None
}

fn find_silero_from_python_exe(python_exe: &Path) -> Option<PathBuf> {
    let resolved = if python_exe.is_absolute() && python_exe.is_file() {
        python_exe.to_path_buf()
    } else {
        search_path_for_exe(python_exe.to_str().unwrap_or("python"), true)?
    };

    let py_dir = resolved.parent()?;
    let win_direct = py_dir
        .join("Lib")
        .join("site-packages")
        .join("faster_whisper")
        .join("assets")
        .join("silero_vad_v6.onnx");
    if win_direct.is_file() {
        return Some(win_direct);
    }

    if let Some(venv_root) = py_dir.parent() {
        let win_venv = venv_root
            .join("Lib")
            .join("site-packages")
            .join("faster_whisper")
            .join("assets")
            .join("silero_vad_v6.onnx");
        if win_venv.is_file() {
            return Some(win_venv);
        }

        let unix_lib = venv_root.join("lib");
        if unix_lib.is_dir() {
            if let Ok(entries) = std::fs::read_dir(&unix_lib) {
                let mut dirs: Vec<PathBuf> = entries
                    .filter_map(|e| e.ok().map(|entry| entry.path()))
                    .filter(|p| p.is_dir())
                    .collect();
                dirs.sort();
                for d in dirs {
                    let cand = d
                        .join("site-packages")
                        .join("faster_whisper")
                        .join("assets")
                        .join("silero_vad_v6.onnx");
                    if cand.is_file() {
                        return Some(cand);
                    }
                }
            }
        }
    }

    None
}

fn find_llama_server(dir: &Path) -> Option<PathBuf> {
    if !dir.is_dir() {
        return None;
    }
    for name in ["llama-server.exe", "llama-server"] {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

/// Discovers a Python executable from `.venv`, `runtime/python`, or `PATH`.
pub fn discover_python_exe(base_dir: &Path, runtime_dir: &Path) -> Option<PathBuf> {
    let local_candidates = [
        base_dir.join(".venv").join("Scripts").join("python.exe"),
        base_dir.join(".venv").join("bin").join("python"),
        base_dir.join("venv").join("Scripts").join("python.exe"),
        base_dir.join("venv").join("bin").join("python"),
        runtime_dir.join("python").join("python.exe"),
        runtime_dir.join("python").join("bin").join("python"),
    ];
    for cand in local_candidates {
        if cand.is_file() {
            return Some(cand);
        }
    }

    for name in ["python.exe", "python3.exe", "python", "python3"] {
        if let Some(found) = search_path_for_exe(name, true) {
            return Some(found);
        }
    }

    None
}

/// Discovers `ffmpeg` / `ffprobe` from `runtime/<tool>/` or `PATH`.
pub fn discover_tool_exe(runtime_dir: &Path, tool_name: &str) -> Option<PathBuf> {
    let exe_name = if cfg!(windows) {
        format!("{tool_name}.exe")
    } else {
        tool_name.to_string()
    };

    let local_candidates = [
        runtime_dir.join("ffmpeg").join(&exe_name),
        runtime_dir.join("ffmpeg").join("bin").join(&exe_name),
        runtime_dir.join(tool_name).join(&exe_name),
    ];
    for cand in local_candidates {
        if cand.is_file() {
            return Some(cand);
        }
    }

    search_path_for_exe(&exe_name, false).or_else(|| search_path_for_exe(tool_name, false))
}

fn search_path_for_exe(exe_name: &str, skip_windows_apps_alias: bool) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    let mut fallback_alias = None;

    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(exe_name);
        if candidate.is_file() {
            if skip_windows_apps_alias
                && candidate
                    .to_string_lossy()
                    .to_ascii_lowercase()
                    .contains(r"\microsoft\windowsapps\")
            {
                if fallback_alias.is_none() {
                    fallback_alias = Some(candidate);
                }
                continue;
            }
            return Some(candidate);
        }
    }

    fallback_alias
}
