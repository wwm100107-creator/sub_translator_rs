use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use futures::StreamExt;
use reqwest::multipart;
use reqwest::StatusCode;
use serde_json::{json, Value};
use sub_asr::{AsrEngine, MockAsrAdapter};
use sub_audio::VadDetector;
use sub_cache::SubtitleCache;
use sub_config::AppConfig;
use sub_device::{
    CudaRuntimeProbe, DeviceManager, DeviceProbeBackend, GpuInfo, HardwareProbeReport,
};
use sub_scheduler::AudioWindowExtractor;
use sub_server::{
    build_app_state_with_extractor, build_router, warmup_with_nonfatal_warnings, AppState,
};
use sub_translate::{MockTranslator, Translator};
use sub_types::{
    ApiErrorEnvelope, DevicePreference, MediaInfo, SchedulerEvent, SubError, SyncResponse,
    TimeRangeMs, TranslationTier,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

static ADV_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempTestDir {
    path: PathBuf,
}

impl TempTestDir {
    fn new(prefix: &str) -> Self {
        let seq = ADV_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "sub_server_adv_{prefix}_{}_{}",
            std::process::id(),
            seq
        ));
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempTestDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

struct MockProbeBackend {
    report: HardwareProbeReport,
}

impl DeviceProbeBackend for MockProbeBackend {
    fn probe(&self, _runtime_dir: &Path) -> HardwareProbeReport {
        self.report.clone()
    }
}

struct DeterministicVad;

#[async_trait]
impl VadDetector for DeterministicVad {
    async fn detect_speech(&self, pcm_16k: &[f32]) -> Result<Vec<TimeRangeMs>, SubError> {
        let dur_ms = ((pcm_16k.len() as u64) * 1000) / 16_000;
        if dur_ms < 400 {
            return Ok(Vec::new());
        }
        let end_ms = dur_ms.min(2_500);
        if end_ms <= 200 {
            return Ok(Vec::new());
        }
        Ok(vec![TimeRangeMs::new(200, end_ms)])
    }

    fn name(&self) -> &'static str {
        "deterministic_adv_vad"
    }
}

struct SyntheticPcmExtractor;

#[async_trait]
impl AudioWindowExtractor for SyntheticPcmExtractor {
    async fn extract_pcm_16k(
        &self,
        _media: &MediaInfo,
        start_ms: u64,
        end_ms: u64,
    ) -> Result<Vec<f32>, SubError> {
        if end_ms <= start_ms {
            return Ok(Vec::new());
        }
        let dur_ms = (end_ms - start_ms).min(40_000);
        let samples = ((dur_ms * 16_000) / 1000) as usize;
        // Generate 440 Hz speech-band sine wave so 85 Hz HPF preserves vocal energy
        let pcm: Vec<f32> = (0..samples)
            .map(|i| {
                let t = (i as f32) / 16_000.0;
                (2.0 * std::f32::consts::PI * 440.0 * t).sin() * 0.25
            })
            .collect();
        Ok(pcm)
    }
}

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn mock_cuda_report(runtime_dir: &Path) -> HardwareProbeReport {
    HardwareProbeReport {
        gpu: Some(GpuInfo {
            name: "NVIDIA RTX 2000 Ada Generation Laptop GPU".to_string(),
            vram_mb: Some(8188),
            driver_version: Some("621.47".to_string()),
        }),
        nvidia_smi_detail: None,
        nvcuda_loadable: true,
        nvcuda_detail: None,
        cuda_runtime: CudaRuntimeProbe {
            cuda_dll_dir: Some(runtime_dir.join("cuda")),
            cublas_loadable: true,
            cudart_loadable: true,
            detail: None,
        },
        llama_cuda_exe: Some(runtime_dir.join("llama_cuda").join("llama-server.exe")),
        llama_cpu_exe: Some(runtime_dir.join("llama_cpu").join("llama-server.exe")),
    }
}

fn make_minimal_wav_bytes(duration_ms: u32, marker: u8) -> Vec<u8> {
    let sample_rate: u32 = 16_000;
    let num_samples = (sample_rate * duration_ms) / 1000;
    let data_bytes = num_samples * 2;
    let riff_size = 36 + data_bytes;

    let mut wav = Vec::with_capacity((44 + data_bytes) as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&riff_size.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes()); // PCM
    wav.extend_from_slice(&1u16.to_le_bytes()); // audio format = 1
    wav.extend_from_slice(&1u16.to_le_bytes()); // channels = 1
    wav.extend_from_slice(&sample_rate.to_le_bytes());
    wav.extend_from_slice(&(sample_rate * 2).to_le_bytes()); // byte rate
    wav.extend_from_slice(&2u16.to_le_bytes()); // block align
    wav.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    for i in 0..num_samples {
        let sample: i16 = if (i % 100) < 50 {
            1000 + marker as i16
        } else {
            -1000 - marker as i16
        };
        wav.extend_from_slice(&sample.to_le_bytes());
    }
    wav
}

async fn spawn_adv_server(temp_dir: &Path) -> (String, AppState, tokio::task::JoinHandle<()>) {
    let ws_root = workspace_root();
    let config = Arc::new(AppConfig {
        device: DevicePreference::Auto,
        data_dir: temp_dir.join("data"),
        cache_db_path: temp_dir.join("data").join("cache.sqlite"),
        uploads_dir: temp_dir.join("data").join("uploads"),
        tmp_dir: temp_dir.join("data").join("tmp"),
        runtime_dir: temp_dir.join("runtime"),
        web_ui_dir: ws_root.join("web_ui"),
        ..AppConfig::default()
    });
    config.ensure_directories().expect("ensure dirs");

    let dm = DeviceManager::with_backend(
        &config,
        Arc::new(MockProbeBackend {
            report: mock_cuda_report(&config.runtime_dir),
        }),
    );
    let cache = Arc::new(SubtitleCache::from_config(&config).expect("open sqlite cache"));
    let vad: Arc<dyn VadDetector> = Arc::new(DeterministicVad);
    let asr: Arc<dyn AsrEngine> = Arc::new(MockAsrAdapter::new("mock-kotoba", "ja"));
    let translator: Arc<dyn Translator> = Arc::new(MockTranslator::new(
        TranslationTier::TraditionalMt,
        "mock-google-gtx",
    ));
    let extractor: Arc<dyn AudioWindowExtractor> = Arc::new(SyntheticPcmExtractor);

    let state = build_app_state_with_extractor(
        Arc::clone(&config),
        dm,
        cache,
        vad,
        asr,
        translator,
        extractor,
    );
    warmup_with_nonfatal_warnings(&state).await;

    let router = build_router(state.clone());
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ephemeral port");
    let addr = listener.local_addr().expect("local addr");
    let base_url = format!("http://127.0.0.1:{}", addr.port());

    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });

    (base_url, state, handle)
}

async fn ws_connect(addr: &str, path_and_query: &str) -> TcpStream {
    let mut stream = TcpStream::connect(addr).await.expect("connect WS TCP");
    let req = format!(
        "GET {path_and_query} HTTP/1.1\r\n\
         Host: {addr}\r\n\
         Upgrade: websocket\r\n\
         Connection: Upgrade\r\n\
         Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\
         Sec-WebSocket-Version: 13\r\n\r\n"
    );
    stream
        .write_all(req.as_bytes())
        .await
        .expect("send WS upgrade");

    let mut buf = Vec::new();
    let mut tmp = [0u8; 1024];
    loop {
        let n = stream.read(&mut tmp).await.expect("read WS upgrade resp");
        assert!(n > 0, "EOF during WS upgrade");
        buf.extend_from_slice(&tmp[..n]);
        if buf.windows(4).any(|w| w == b"\r\n\r\n") {
            break;
        }
    }
    let header_str = String::from_utf8_lossy(&buf);
    assert!(
        header_str.starts_with("HTTP/1.1 101"),
        "expected 101 Switching Protocols, got:\n{header_str}"
    );
    stream
}

async fn ws_send_text(stream: &mut TcpStream, text: &str) {
    let payload = text.as_bytes();
    let mask = [0x12u8, 0x34, 0x56, 0x78];
    let mut frame = Vec::with_capacity(14 + payload.len());
    frame.push(0x81);
    if payload.len() <= 125 {
        frame.push(0x80 | (payload.len() as u8));
    } else if payload.len() <= 65535 {
        frame.push(0x80 | 126);
        frame.extend_from_slice(&(payload.len() as u16).to_be_bytes());
    } else {
        frame.push(0x80 | 127);
        frame.extend_from_slice(&(payload.len() as u64).to_be_bytes());
    }
    frame.extend_from_slice(&mask);
    for (i, &b) in payload.iter().enumerate() {
        frame.push(b ^ mask[i % 4]);
    }
    stream.write_all(&frame).await.expect("write WS frame");
}

async fn ws_read_text_frame(stream: &mut TcpStream) -> String {
    loop {
        let mut head = [0u8; 2];
        stream.read_exact(&mut head).await.expect("read WS header");
        let opcode = head[0] & 0x0f;
        let masked = (head[1] & 0x80) != 0;
        let mut len = (head[1] & 0x7f) as usize;
        if len == 126 {
            let mut ext = [0u8; 2];
            stream.read_exact(&mut ext).await.expect("read WS len16");
            len = u16::from_be_bytes(ext) as usize;
        } else if len == 127 {
            let mut ext = [0u8; 8];
            stream.read_exact(&mut ext).await.expect("read WS len64");
            len = u64::from_be_bytes(ext) as usize;
        }
        let mut mask_key = [0u8; 4];
        if masked {
            stream
                .read_exact(&mut mask_key)
                .await
                .expect("read WS mask");
        }
        let mut payload = vec![0u8; len];
        if len > 0 {
            stream
                .read_exact(&mut payload)
                .await
                .expect("read WS payload");
        }
        if masked {
            for (i, b) in payload.iter_mut().enumerate() {
                *b ^= mask_key[i % 4];
            }
        }
        if opcode == 0x8 {
            panic!("unexpected WS close frame");
        }
        if opcode == 0x9 || opcode == 0xA {
            continue;
        }
        if opcode == 0x1 {
            return String::from_utf8(payload).expect("UTF-8 WS frame");
        }
    }
}

#[tokio::test]
async fn adversarial_upload_range_and_unknown_routes() {
    let temp = TempTestDir::new("upload_range");
    let (base_url, state, handle) = spawn_adv_server(temp.path()).await;
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("client");

    // 1. Multipart upload WITHOUT 'file' field -> 400 MISSING_FILE_FIELD ApiErrorEnvelope
    let no_file_form = multipart::Form::new().text("title", "only_title_no_file");
    let no_file_resp = client
        .post(format!("{base_url}/api/v1/media/upload"))
        .multipart(no_file_form)
        .send()
        .await
        .expect("POST upload without file field");
    assert_eq!(no_file_resp.status(), StatusCode::BAD_REQUEST);
    let no_file_env: ApiErrorEnvelope = no_file_resp.json().await.expect("parse ApiErrorEnvelope");
    assert_eq!(no_file_env.error.code, "MISSING_FILE_FIELD");

    // Multipart upload with wrong field name ('video' instead of 'file') -> 400 MISSING_FILE_FIELD
    let wrong_field_form = multipart::Form::new().part(
        "video",
        multipart::Part::bytes(vec![1u8, 2, 3, 4]).file_name("clip.mp4"),
    );
    let wrong_field_resp = client
        .post(format!("{base_url}/api/v1/media/upload"))
        .multipart(wrong_field_form)
        .send()
        .await
        .expect("POST upload with wrong field name");
    assert_eq!(wrong_field_resp.status(), StatusCode::BAD_REQUEST);
    let wrong_field_env: ApiErrorEnvelope = wrong_field_resp
        .json()
        .await
        .expect("parse wrong field ApiErrorEnvelope");
    assert_eq!(wrong_field_env.error.code, "MISSING_FILE_FIELD");

    // Non-multipart upload -> 400 INVALID_MULTIPART
    let non_mp = client
        .post(format!("{base_url}/api/v1/media/upload"))
        .json(&json!({ "file": "not-multipart" }))
        .send()
        .await
        .expect("POST non-multipart");
    assert_eq!(non_mp.status(), StatusCode::BAD_REQUEST);
    let non_mp_env: ApiErrorEnvelope = non_mp.json().await.expect("parse INVALID_MULTIPART");
    assert_eq!(non_mp_env.error.code, "INVALID_MULTIPART");

    // 2. Empty 0-byte upload -> 400 EMPTY_UPLOAD_FILE + temp .part cleaned up
    let empty_form = multipart::Form::new().part(
        "file",
        multipart::Part::bytes(Vec::<u8>::new()).file_name("zero.mp4"),
    );
    let empty_resp = client
        .post(format!("{base_url}/api/v1/media/upload"))
        .multipart(empty_form)
        .send()
        .await
        .expect("POST 0-byte upload");
    assert_eq!(empty_resp.status(), StatusCode::BAD_REQUEST);
    let empty_env: ApiErrorEnvelope = empty_resp.json().await.expect("parse EMPTY_UPLOAD_FILE");
    assert_eq!(empty_env.error.code, "EMPTY_UPLOAD_FILE");
    let lingering_parts: Vec<_> = std::fs::read_dir(&state.config.tmp_dir)
        .expect("read tmp_dir")
        .filter_map(Result::ok)
        .collect();
    assert!(
        lingering_parts.is_empty(),
        "empty upload should clean up temp .part files, found: {lingering_parts:?}"
    );

    // 3. Nonexistent media stream -> 404 MEDIA_NOT_FOUND
    let missing_stream = client
        .get(format!("{base_url}/api/v1/media/nonexistent/stream"))
        .send()
        .await
        .expect("GET nonexistent stream");
    assert_eq!(missing_stream.status(), StatusCode::NOT_FOUND);
    let missing_env: ApiErrorEnvelope = missing_stream.json().await.expect("parse 404 envelope");
    assert_eq!(missing_env.error.code, "MEDIA_NOT_FOUND");

    // 4. Invalid Range cases on a real uploaded file -> 416 RANGE_NOT_SATISFIABLE
    let wav_bytes = make_minimal_wav_bytes(1500, 1);
    let upload_form = multipart::Form::new().part(
        "file",
        multipart::Part::bytes(wav_bytes.clone())
            .file_name("probe.wav")
            .mime_str("audio/wav")
            .unwrap(),
    );
    let media: MediaInfo = client
        .post(format!("{base_url}/api/v1/media/upload"))
        .multipart(upload_form)
        .send()
        .await
        .expect("upload wav")
        .json()
        .await
        .expect("parse MediaInfo");
    let stream_url = format!("{base_url}{}", media.stream_url);

    for bad_range in ["bytes=9999999-", "bytes=500-100", "bytes=abc-def"] {
        let resp = client
            .get(&stream_url)
            .header("Range", bad_range)
            .send()
            .await
            .expect("GET invalid range");
        assert_eq!(
            resp.status(),
            StatusCode::RANGE_NOT_SATISFIABLE,
            "expected 416 for Range '{bad_range}'"
        );
        assert_eq!(
            resp.headers()
                .get("content-range")
                .and_then(|v| v.to_str().ok()),
            Some(format!("bytes */{}", wav_bytes.len()).as_str())
        );
        let env: ApiErrorEnvelope = resp.json().await.expect("parse 416 envelope");
        assert_eq!(env.error.code, "RANGE_NOT_SATISFIABLE");
    }

    // Clamped open-upper range bytes=100-9999999 -> 206 Partial Content up to len-1
    let clamped_resp = client
        .get(&stream_url)
        .header("Range", "bytes=100-9999999")
        .send()
        .await
        .expect("GET clamped range");
    assert_eq!(clamped_resp.status(), StatusCode::PARTIAL_CONTENT);
    let clamped_bytes = clamped_resp.bytes().await.expect("read clamped range");
    assert_eq!(clamped_bytes.as_ref(), &wav_bytes[100..]);

    // 5. Unknown API routes -> 404 API_ENDPOINT_NOT_FOUND across GET/POST/PUT/DELETE/PATCH
    for req in [
        client.get(format!("{base_url}/api/v1/unknown")),
        client.post(format!("{base_url}/api/v1/unknown")),
        client.put(format!("{base_url}/api/v1/unknown")),
        client.delete(format!("{base_url}/api/v1/unknown")),
        client.patch(format!("{base_url}/api/v1/unknown")),
    ] {
        let resp = req.send().await.expect("unknown API route");
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
        let env: ApiErrorEnvelope = resp.json().await.expect("parse API 404 envelope");
        assert_eq!(env.error.code, "API_ENDPOINT_NOT_FOUND");
    }

    // 6. CORS boundary: allowed vs disallowed origin
    let allowed = client
        .get(format!("{base_url}/api/v1/tiers"))
        .header("Origin", "http://localhost:5173")
        .send()
        .await
        .expect("CORS allowed");
    assert_eq!(
        allowed
            .headers()
            .get("access-control-allow-origin")
            .and_then(|v| v.to_str().ok()),
        Some("http://localhost:5173")
    );

    let disallowed = client
        .get(format!("{base_url}/api/v1/tiers"))
        .header("Origin", "https://evil.example.com")
        .send()
        .await
        .expect("CORS disallowed");
    assert!(
        disallowed
            .headers()
            .get("access-control-allow-origin")
            .is_none(),
        "unexpected CORS allow-origin for disallowed origin"
    );

    state.scheduler.shutdown().await;
    handle.abort();
}

#[tokio::test]
async fn adversarial_sse_and_ws_media_id_isolation_and_malformed_json() {
    let temp = TempTestDir::new("sse_ws_isolation");
    let (base_url, state, handle) = spawn_adv_server(temp.path()).await;
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("client");

    // Upload two distinct media items A and B
    let upload_a_form = multipart::Form::new().part(
        "file",
        multipart::Part::bytes(make_minimal_wav_bytes(2000, 10)).file_name("media_a.wav"),
    );
    let media_a: MediaInfo = client
        .post(format!("{base_url}/api/v1/media/upload"))
        .multipart(upload_a_form)
        .send()
        .await
        .expect("upload A")
        .json()
        .await
        .expect("parse A");

    let upload_b_form = multipart::Form::new().part(
        "file",
        multipart::Part::bytes(make_minimal_wav_bytes(2000, 20)).file_name("media_b.wav"),
    );
    let media_b: MediaInfo = client
        .post(format!("{base_url}/api/v1/media/upload"))
        .multipart(upload_b_form)
        .send()
        .await
        .expect("upload B")
        .json()
        .await
        .expect("parse B");
    assert_ne!(media_a.media_id, media_b.media_id);

    // Connect SSE filtered to media_id=A
    let sse_resp = client
        .get(format!(
            "{base_url}/api/v1/subtitles/events?media_id={}",
            media_a.media_id
        ))
        .send()
        .await
        .expect("connect SSE A");
    assert_eq!(sse_resp.status(), StatusCode::OK);
    let mut sse_stream = sse_resp.bytes_stream();

    // Connect WS filtered to media_id=A
    let host_port = base_url.strip_prefix("http://").unwrap();
    let mut ws = ws_connect(
        host_port,
        &format!("/api/v1/subtitles/ws?media_id={}", media_a.media_id),
    )
    .await;

    // Emit synthetic event for media_id=B AND run full sync for media_id=B
    let _ = state
        .scheduler
        .event_sender()
        .send(SchedulerEvent::JobError {
            media_id: media_b.media_id.clone(),
            code: "B_ONLY_ERROR".to_string(),
            message: "must not leak to A".to_string(),
            retryable: false,
        });

    let sync_b_resp = client
        .post(format!("{base_url}/api/v1/subtitles/sync"))
        .json(&json!({
            "media_id": media_b.media_id,
            "position_ms": 0,
            "language": "ja",
            "tier": "traditional_mt"
        }))
        .send()
        .await
        .expect("sync B");
    assert_eq!(sync_b_resp.status(), StatusCode::OK);

    // Send multiple invalid/malformed JSON frames over WS -> must emit JobError(INVALID_WS_MESSAGE)
    // and keep WS task alive!
    for bad_frame in [
        "{not valid json",
        r#"{"type":"unknown_command"}"#,
        r#"{"type":"sync","media_id":"missing_rest"}"#,
    ] {
        ws_send_text(&mut ws, bad_frame).await;
        let err_raw = tokio::time::timeout(Duration::from_secs(3), ws_read_text_frame(&mut ws))
            .await
            .expect("WS invalid JSON response timeout");
        let evt: SchedulerEvent = serde_json::from_str(&err_raw).expect("parse WS JobError");
        match evt {
            SchedulerEvent::JobError {
                media_id,
                code,
                retryable,
                ..
            } => {
                assert_eq!(media_id, media_a.media_id);
                assert_eq!(code, "INVALID_WS_MESSAGE");
                assert!(!retryable);
            }
            other => panic!(
                "expected JobError(INVALID_WS_MESSAGE) without leaking media_id=B, got {other:?}"
            ),
        }
    }

    // Ping after malformed JSON proves WS task survived cleanly without crashing or leaking B
    ws_send_text(&mut ws, r#"{"type":"ping"}"#).await;
    let pong_raw = tokio::time::timeout(Duration::from_secs(3), ws_read_text_frame(&mut ws))
        .await
        .expect("WS pong after malformed JSON");
    let pong_json: Value = serde_json::from_str(&pong_raw).expect("parse pong");
    assert_eq!(pong_json["event"], "pong");

    // Now sync media_id=A via HTTP; both SSE(?media_id=A) and WS(?media_id=A) must receive A's events
    // and ZERO events for media_id=B!
    let sync_a_resp = client
        .post(format!("{base_url}/api/v1/subtitles/sync"))
        .json(&json!({
            "media_id": media_a.media_id,
            "position_ms": 0,
            "language": "ja",
            "tier": "traditional_mt"
        }))
        .send()
        .await
        .expect("sync A");
    assert_eq!(sync_a_resp.status(), StatusCode::OK);

    let mut sse_saw_a_cue = false;
    let mut sse_saw_a_cov = false;
    let mut sse_buf = String::new();
    let sse_wait = tokio::time::timeout(Duration::from_secs(5), async {
        while !(sse_saw_a_cue && sse_saw_a_cov) {
            let chunk = sse_stream
                .next()
                .await
                .expect("SSE open")
                .expect("SSE bytes");
            sse_buf.push_str(&String::from_utf8_lossy(&chunk));
            while let Some(pos) = sse_buf.find("\n\n") {
                let frame = sse_buf[..pos].to_string();
                sse_buf = sse_buf[pos + 2..].to_string();
                for line in frame.lines() {
                    if let Some(data) = line.strip_prefix("data:") {
                        let trimmed = data.trim();
                        if trimmed.is_empty() {
                            continue;
                        }
                        if let Ok(evt) = serde_json::from_str::<SchedulerEvent>(trimmed) {
                            let evt_media = match &evt {
                                SchedulerEvent::CueReady { media_id, .. } => {
                                    sse_saw_a_cue |= media_id == &media_a.media_id;
                                    media_id.as_str()
                                }
                                SchedulerEvent::CoverageUpdated { media_id, .. } => {
                                    sse_saw_a_cov |= media_id == &media_a.media_id;
                                    media_id.as_str()
                                }
                                SchedulerEvent::WindowProgress { media_id, .. }
                                | SchedulerEvent::TierWarningEmitted { media_id, .. }
                                | SchedulerEvent::FullMovieProgress { media_id, .. }
                                | SchedulerEvent::JobError { media_id, .. } => media_id.as_str(),
                            };
                            assert_ne!(
                                evt_media, media_b.media_id,
                                "SSE ?media_id=A leaked event from media_id=B: {evt:?}"
                            );
                        }
                    }
                }
            }
        }
    })
    .await;
    assert!(sse_wait.is_ok(), "timed out waiting for SSE events on A");

    let mut ws_saw_a_cue = false;
    let mut ws_saw_a_cov = false;
    let ws_wait = tokio::time::timeout(Duration::from_secs(5), async {
        while !(ws_saw_a_cue && ws_saw_a_cov) {
            let raw = ws_read_text_frame(&mut ws).await;
            let evt: SchedulerEvent = serde_json::from_str(&raw).expect("parse WS event");
            let evt_media = match &evt {
                SchedulerEvent::CueReady { media_id, .. } => {
                    ws_saw_a_cue |= media_id == &media_a.media_id;
                    media_id.as_str()
                }
                SchedulerEvent::CoverageUpdated { media_id, .. } => {
                    ws_saw_a_cov |= media_id == &media_a.media_id;
                    media_id.as_str()
                }
                SchedulerEvent::WindowProgress { media_id, .. }
                | SchedulerEvent::TierWarningEmitted { media_id, .. }
                | SchedulerEvent::FullMovieProgress { media_id, .. }
                | SchedulerEvent::JobError { media_id, .. } => media_id.as_str(),
            };
            assert_ne!(
                evt_media, media_b.media_id,
                "WS ?media_id=A leaked event from media_id=B: {evt:?}"
            );
        }
    })
    .await;
    assert!(ws_wait.is_ok(), "timed out waiting for WS events on A");

    drop(ws);
    state.scheduler.shutdown().await;
    handle.abort();
}

#[tokio::test]
async fn adversarial_sync_tier_config_and_traditional_mt_never_blocked() {
    let temp = TempTestDir::new("sync_tiers");
    let (base_url, state, handle) = spawn_adv_server(temp.path()).await;
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("client");

    let upload_form = multipart::Form::new().part(
        "file",
        multipart::Part::bytes(make_minimal_wav_bytes(2000, 33)).file_name("tier_test.wav"),
    );
    let media: MediaInfo = client
        .post(format!("{base_url}/api/v1/media/upload"))
        .multipart(upload_form)
        .send()
        .await
        .expect("upload media")
        .json()
        .await
        .expect("parse MediaInfo");

    // 1. UserLlmApi missing tier_config -> 400 MISSING_USER_LLM_CONFIG ApiErrorEnvelope
    let missing_llm_cfg = client
        .post(format!("{base_url}/api/v1/subtitles/sync"))
        .json(&json!({
            "media_id": media.media_id,
            "position_ms": 0,
            "language": "ja",
            "tier": "user_llm_api",
            "glossary_id": null,
            "tier_config": null
        }))
        .send()
        .await
        .expect("POST sync UserLlmApi missing tier_config");
    assert_eq!(missing_llm_cfg.status(), StatusCode::BAD_REQUEST);
    let missing_env: ApiErrorEnvelope = missing_llm_cfg
        .json()
        .await
        .expect("parse MISSING_USER_LLM_CONFIG");
    assert_eq!(missing_env.error.code, "MISSING_USER_LLM_CONFIG");

    // 2. UserLlmApi with empty api_key/model -> 400 INVALID_USER_LLM_CONFIG ApiErrorEnvelope
    let empty_llm_cfg = client
        .post(format!("{base_url}/api/v1/subtitles/sync"))
        .json(&json!({
            "media_id": media.media_id,
            "position_ms": 0,
            "language": "ja",
            "tier": "user_llm_api",
            "tier_config": {
                "tier": "user_llm_api",
                "provider": "open_ai",
                "model": "gpt-4o-mini",
                "api_key": "   ",
                "base_url": null
            }
        }))
        .send()
        .await
        .expect("POST sync UserLlmApi blank api_key");
    assert_eq!(empty_llm_cfg.status(), StatusCode::BAD_REQUEST);
    let empty_llm_env: ApiErrorEnvelope = empty_llm_cfg
        .json()
        .await
        .expect("parse INVALID_USER_LLM_CONFIG");
    assert_eq!(empty_llm_env.error.code, "INVALID_USER_LLM_CONFIG");

    // 3. Mismatched tier vs tier_config -> 400 TIER_CONFIG_MISMATCH ApiErrorEnvelope
    let mismatch_cfg = client
        .post(format!("{base_url}/api/v1/subtitles/sync"))
        .json(&json!({
            "media_id": media.media_id,
            "position_ms": 0,
            "language": "ja",
            "tier": "user_llm_api",
            "tier_config": {
                "tier": "local_gguf",
                "model_id": null,
                "model_path": null,
                "context_size": 4096,
                "system_prompt_override": null
            }
        }))
        .send()
        .await
        .expect("POST sync mismatched tier_config");
    assert_eq!(mismatch_cfg.status(), StatusCode::BAD_REQUEST);
    let mismatch_env: ApiErrorEnvelope = mismatch_cfg
        .json()
        .await
        .expect("parse TIER_CONFIG_MISMATCH");
    assert_eq!(mismatch_env.error.code, "TIER_CONFIG_MISMATCH");

    // 4. TraditionalMt without api_key (Google keyless, tier_config=null) -> 200 OK, NEVER blocked!
    let trad_null_resp = client
        .post(format!("{base_url}/api/v1/subtitles/sync"))
        .json(&json!({
            "media_id": media.media_id,
            "position_ms": 0,
            "language": "ja",
            "tier": "traditional_mt",
            "glossary_id": null,
            "tier_config": null
        }))
        .send()
        .await
        .expect("POST sync TraditionalMt tier_config=null");
    assert_eq!(trad_null_resp.status(), StatusCode::OK);
    let trad_null: SyncResponse = trad_null_resp
        .json()
        .await
        .expect("parse TraditionalMt SyncResponse");
    assert_eq!(
        trad_null.tier_warning.code,
        "TRADITIONAL_MT_LITERAL_SOULLESS"
    );
    assert!(!trad_null.tier_warning.blocks_selection);
    assert!(!trad_null.cues.is_empty());

    // 5. TraditionalMt with explicit Google keyless tier_config (api_key: null) -> 200 OK, NEVER blocked!
    let trad_explicit_resp = client
        .post(format!("{base_url}/api/v1/subtitles/sync"))
        .json(&json!({
            "media_id": media.media_id,
            "position_ms": 0,
            "language": "ja",
            "tier": "traditional_mt",
            "tier_config": {
                "tier": "traditional_mt",
                "provider": "google",
                "api_key": null,
                "base_url": null
            }
        }))
        .send()
        .await
        .expect("POST sync TraditionalMt explicit keyless");
    assert_eq!(trad_explicit_resp.status(), StatusCode::OK);
    let trad_explicit: SyncResponse = trad_explicit_resp
        .json()
        .await
        .expect("parse TraditionalMt explicit SyncResponse");
    assert_eq!(
        trad_explicit.tier_warning.code,
        "TRADITIONAL_MT_LITERAL_SOULLESS"
    );
    assert!(!trad_explicit.tier_warning.blocks_selection);

    // 6. Query / Glossary / Sync missing-resource error envelopes
    let sync_missing_media = client
        .post(format!("{base_url}/api/v1/subtitles/sync"))
        .json(&json!({
            "media_id": "missing_media_xyz",
            "position_ms": 0,
            "language": "ja",
            "tier": "traditional_mt"
        }))
        .send()
        .await
        .expect("sync missing media");
    assert_eq!(sync_missing_media.status(), StatusCode::NOT_FOUND);
    let sync_missing_env: ApiErrorEnvelope = sync_missing_media
        .json()
        .await
        .expect("parse MEDIA_NOT_FOUND");
    assert_eq!(sync_missing_env.error.code, "MEDIA_NOT_FOUND");

    let query_empty_id = client
        .get(format!("{base_url}/api/v1/subtitles/query?media_id=%20%20"))
        .send()
        .await
        .expect("query empty media_id");
    assert_eq!(query_empty_id.status(), StatusCode::BAD_REQUEST);
    let q_empty_env: ApiErrorEnvelope =
        query_empty_id.json().await.expect("parse INVALID_MEDIA_ID");
    assert_eq!(q_empty_env.error.code, "INVALID_MEDIA_ID");

    let query_missing_id = client
        .get(format!(
            "{base_url}/api/v1/subtitles/query?media_id=no_such"
        ))
        .send()
        .await
        .expect("query missing media_id");
    assert_eq!(query_missing_id.status(), StatusCode::NOT_FOUND);
    let q_missing_env: ApiErrorEnvelope = query_missing_id
        .json()
        .await
        .expect("parse MEDIA_NOT_FOUND");
    assert_eq!(q_missing_env.error.code, "MEDIA_NOT_FOUND");

    let glossary_mismatch = client
        .put(format!("{base_url}/api/v1/glossary/id_one"))
        .json(&json!({
            "id": "id_two",
            "entries": []
        }))
        .send()
        .await
        .expect("PUT glossary mismatch");
    assert_eq!(glossary_mismatch.status(), StatusCode::BAD_REQUEST);
    let gm_env: ApiErrorEnvelope = glossary_mismatch
        .json()
        .await
        .expect("parse GLOSSARY_ID_MISMATCH");
    assert_eq!(gm_env.error.code, "GLOSSARY_ID_MISMATCH");

    state.scheduler.shutdown().await;
    handle.abort();
}
