use std::path::{Path, PathBuf};
use std::process::Stdio;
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
use sub_media::compute_bytes_media_id;
use sub_server::{
    build_app_state_with_engines, build_router, warmup_with_nonfatal_warnings, AppState,
};
use sub_translate::{MockTranslator, Translator};
use sub_types::{
    ApiErrorEnvelope, DevicePreference, GlossaryEntry, MediaInfo, SchedulerEvent, SubError,
    SyncResponse, TimeRangeMs, TranslationTier,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempTestDir {
    path: PathBuf,
}

impl TempTestDir {
    fn new(prefix: &str) -> Self {
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "sub_server_{prefix}_{}_{}",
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
        if dur_ms < 500 {
            return Ok(Vec::new());
        }
        let end_ms = dur_ms.min(3_500);
        if end_ms <= 200 {
            return Ok(Vec::new());
        }
        Ok(vec![TimeRangeMs::new(200, end_ms)])
    }

    fn name(&self) -> &'static str {
        "deterministic_test_vad"
    }
}

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn full_mock_cuda_report(runtime_dir: &Path) -> HardwareProbeReport {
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

async fn spawn_test_server(
    temp_dir: &Path,
    initial_pref: DevicePreference,
) -> (
    String,
    AppState,
    tokio::task::JoinHandle<()>,
    Arc<MockAsrAdapter>,
    Arc<MockTranslator>,
) {
    let ws_root = workspace_root();
    let config = Arc::new(AppConfig {
        device: initial_pref,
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
            report: full_mock_cuda_report(&config.runtime_dir),
        }),
    );
    let cache = Arc::new(SubtitleCache::from_config(&config).expect("open sqlite cache"));
    let vad: Arc<dyn VadDetector> = Arc::new(DeterministicVad);
    let asr = Arc::new(MockAsrAdapter::new("mock-kotoba", "ja"));
    let translator = Arc::new(MockTranslator::new(
        TranslationTier::LocalGguf,
        "mock-qwen3-4b",
    ));

    let state = build_app_state_with_engines(
        Arc::clone(&config),
        dm,
        cache,
        vad,
        Arc::clone(&asr) as Arc<dyn AsrEngine>,
        Arc::clone(&translator) as Arc<dyn Translator>,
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

    (base_url, state, handle, asr, translator)
}

async fn generate_large_mp4(config: &AppConfig, out_path: &Path) {
    // Generate a 4-second 640x360 video with 5 Mbps video bitrate -> > 2.2 MiB MP4
    let mut cmd = tokio::process::Command::new(&config.ffmpeg_exe);
    cmd.args([
        "-y",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=640x360:rate=30:duration=4",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=44100:duration=4",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-b:v",
        "5500k",
        "-minrate",
        "5500k",
        "-maxrate",
        "5500k",
        "-bufsize",
        "5500k",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        out_path.to_str().unwrap(),
    ])
    .stdin(Stdio::null())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .kill_on_drop(true);

    #[cfg(windows)]
    cmd.creation_flags(0x0800_0000);

    let out = tokio::time::timeout(Duration::from_secs(30), cmd.output())
        .await
        .expect("ffmpeg timeout")
        .expect("run ffmpeg");
    assert!(
        out.status.success(),
        "ffmpeg failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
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
    frame.push(0x81); // FIN + Text opcode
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
            // Ping/Pong control frame -> skip and continue reading
            continue;
        }
        if opcode == 0x1 {
            return String::from_utf8(payload).expect("UTF-8 WS frame");
        }
    }
}

#[tokio::test]
async fn server_rest_upload_range_sse_ws_glossary_cors_and_error_envelope() {
    let temp = TempTestDir::new("e2e");
    let (base_url, state, server_handle, asr, _translator) =
        spawn_test_server(temp.path(), DevicePreference::Auto).await;

    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("reqwest client");

    // -------------------------------------------------------------------------
    // 1. Static web_ui/ serving + CORS headers
    // -------------------------------------------------------------------------
    let index_resp = client
        .get(format!("{base_url}/"))
        .header("Origin", "chrome-extension://testextensionid12345")
        .send()
        .await
        .expect("GET /");
    assert_eq!(index_resp.status(), StatusCode::OK);
    assert_eq!(
        index_resp
            .headers()
            .get("access-control-allow-origin")
            .and_then(|v| v.to_str().ok()),
        Some("chrome-extension://testextensionid12345")
    );
    let index_html = index_resp.text().await.expect("read index.html");
    assert!(index_html.contains("SubTranslator Studio"));

    let api_js_resp = client
        .get(format!("{base_url}/api.js"))
        .send()
        .await
        .expect("GET /api.js");
    assert_eq!(api_js_resp.status(), StatusCode::OK);
    let api_js = api_js_resp.text().await.expect("read api.js");
    assert!(api_js.contains("CANONICAL_TIERS"));

    // -------------------------------------------------------------------------
    // 2. GET /api/v1/health & POST /api/v1/device (cpu <-> auto)
    // -------------------------------------------------------------------------
    let health: Value = client
        .get(format!("{base_url}/api/v1/health"))
        .send()
        .await
        .expect("GET /health")
        .json()
        .await
        .expect("parse health json");
    assert_eq!(health["status"], "ok");
    assert_eq!(health["warmed_up"], true);
    assert_eq!(health["active_device"], "cuda");
    assert_eq!(health["device_preference"], "auto");
    assert_eq!(health["engines"]["vad"]["ready"], true);
    assert_eq!(asr.warmup_count(), 1);

    let switched_cpu: Value = client
        .post(format!("{base_url}/api/v1/device"))
        .json(&json!({ "preference": "cpu" }))
        .send()
        .await
        .expect("POST /device cpu")
        .json()
        .await
        .expect("parse cpu device status");
    assert_eq!(switched_cpu["preference"], "cpu");
    assert_eq!(switched_cpu["active_device"], "cpu");

    let switched_auto: Value = client
        .post(format!("{base_url}/api/v1/device"))
        .json(&json!({ "preference": "auto" }))
        .send()
        .await
        .expect("POST /device auto")
        .json()
        .await
        .expect("parse auto device status");
    assert_eq!(switched_auto["preference"], "auto");
    assert_eq!(switched_auto["active_device"], "cuda");

    // -------------------------------------------------------------------------
    // 3. GET /api/v1/tiers (all 3 canonical warnings, blocks_selection == false)
    // -------------------------------------------------------------------------
    let tiers_resp: Value = client
        .get(format!("{base_url}/api/v1/tiers"))
        .send()
        .await
        .expect("GET /tiers")
        .json()
        .await
        .expect("parse tiers json");
    let tiers = tiers_resp["tiers"].as_array().expect("tiers array");
    assert_eq!(tiers.len(), 3);
    let codes: Vec<&str> = tiers
        .iter()
        .map(|t| {
            assert_eq!(t["warning"]["blocks_selection"], false);
            t["warning"]["code"].as_str().unwrap()
        })
        .collect();
    assert_eq!(
        codes,
        vec![
            "LOCAL_GGUF_PRIVATE_UNCENSORED",
            "USER_LLM_API_CENSORSHIP_RATE_PRIVACY",
            "TRADITIONAL_MT_LITERAL_SOULLESS",
        ]
    );

    // -------------------------------------------------------------------------
    // 4. POST /api/v1/media/upload (> 2 MiB real MP4) + deterministic dedup + 200/206/416 Range
    // -------------------------------------------------------------------------
    let mp4_path = temp.path().join("sample_large.mp4");
    generate_large_mp4(&state.config, &mp4_path).await;
    let mp4_bytes = std::fs::read(&mp4_path).expect("read generated MP4");
    assert!(
        mp4_bytes.len() > 2 * 1024 * 1024,
        "expected > 2 MiB MP4 to exercise DefaultBodyLimit override, got {} bytes",
        mp4_bytes.len()
    );
    let expected_media_id = compute_bytes_media_id(&mp4_bytes);

    let form1 = multipart::Form::new().part(
        "file",
        multipart::Part::bytes(mp4_bytes.clone())
            .file_name("sample_large.mp4")
            .mime_str("video/mp4")
            .unwrap(),
    );
    let upload1_resp = client
        .post(format!("{base_url}/api/v1/media/upload"))
        .multipart(form1)
        .send()
        .await
        .expect("POST /media/upload #1");
    assert_eq!(upload1_resp.status(), StatusCode::OK);
    let media1: MediaInfo = upload1_resp.json().await.expect("parse upload1 MediaInfo");
    assert_eq!(media1.media_id, expected_media_id);
    assert_eq!(
        media1.stream_url,
        format!("/api/v1/media/{expected_media_id}/stream")
    );
    assert!(!media1.is_hls);
    assert!(media1
        .duration_ms
        .is_some_and(|d| (3500..=4500).contains(&d)));

    // Duplicate upload produces identical deterministic media_id
    let form2 = multipart::Form::new().part(
        "file",
        multipart::Part::bytes(mp4_bytes.clone())
            .file_name("duplicate_name.mp4")
            .mime_str("video/mp4")
            .unwrap(),
    );
    let media2: MediaInfo = client
        .post(format!("{base_url}/api/v1/media/upload"))
        .multipart(form2)
        .send()
        .await
        .expect("POST /media/upload #2")
        .json()
        .await
        .expect("parse upload2 MediaInfo");
    assert_eq!(media2.media_id, media1.media_id);

    // Stream 200 OK full bytes
    let stream_url = format!("{base_url}{}", media1.stream_url);
    let full_resp = client
        .get(&stream_url)
        .send()
        .await
        .expect("GET stream 200");
    assert_eq!(full_resp.status(), StatusCode::OK);
    assert_eq!(
        full_resp
            .headers()
            .get("accept-ranges")
            .and_then(|v| v.to_str().ok()),
        Some("bytes")
    );
    assert_eq!(
        full_resp
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok()),
        Some("video/mp4")
    );
    let full_body = full_resp.bytes().await.expect("read full stream");
    assert_eq!(full_body.as_ref(), mp4_bytes.as_slice());

    // Stream 206 Partial Content (bytes=1024-4095)
    let part_resp = client
        .get(&stream_url)
        .header("Range", "bytes=1024-4095")
        .send()
        .await
        .expect("GET stream 206");
    assert_eq!(part_resp.status(), StatusCode::PARTIAL_CONTENT);
    assert_eq!(
        part_resp
            .headers()
            .get("content-range")
            .and_then(|v| v.to_str().ok()),
        Some(format!("bytes 1024-4095/{}", mp4_bytes.len()).as_str())
    );
    assert_eq!(
        part_resp
            .headers()
            .get("content-length")
            .and_then(|v| v.to_str().ok()),
        Some("3072")
    );
    let part_body = part_resp.bytes().await.expect("read partial stream");
    assert_eq!(part_body.as_ref(), &mp4_bytes[1024..=4095]);

    // Stream 206 suffix range (bytes=-512)
    let suffix_resp = client
        .get(&stream_url)
        .header("Range", "bytes=-512")
        .send()
        .await
        .expect("GET stream suffix 206");
    assert_eq!(suffix_resp.status(), StatusCode::PARTIAL_CONTENT);
    let suffix_body = suffix_resp.bytes().await.expect("read suffix stream");
    assert_eq!(suffix_body.as_ref(), &mp4_bytes[mp4_bytes.len() - 512..]);

    // HEAD /api/v1/media/{id}/stream
    let head_resp = client.head(&stream_url).send().await.expect("HEAD stream");
    assert_eq!(head_resp.status(), StatusCode::OK);
    assert_eq!(
        head_resp
            .headers()
            .get("content-length")
            .and_then(|v| v.to_str().ok()),
        Some(mp4_bytes.len().to_string().as_str())
    );

    // Stream 416 Range Not Satisfiable
    let bad_range_resp = client
        .get(&stream_url)
        .header("Range", "bytes=999999999-")
        .send()
        .await
        .expect("GET stream 416");
    assert_eq!(bad_range_resp.status(), StatusCode::RANGE_NOT_SATISFIABLE);
    let range_err: ApiErrorEnvelope = bad_range_resp.json().await.expect("parse 416 envelope");
    assert_eq!(range_err.error.code, "RANGE_NOT_SATISFIABLE");

    // -------------------------------------------------------------------------
    // 5. POST /api/v1/media/register (local_path + hls_url + invalid inputs)
    // -------------------------------------------------------------------------
    let reg_local: MediaInfo = client
        .post(format!("{base_url}/api/v1/media/register"))
        .json(&json!({
            "source_type": "local_path",
            "path_or_url": mp4_path.to_string_lossy(),
            "title": "Local MP4"
        }))
        .send()
        .await
        .expect("register local_path")
        .json()
        .await
        .expect("parse reg_local");
    assert_eq!(reg_local.media_id, expected_media_id);

    let reg_hls: MediaInfo = client
        .post(format!("{base_url}/api/v1/media/register"))
        .json(&json!({
            "source_type": "hls_url",
            "path_or_url": "https://example.com/live/master.m3u8",
            "title": "HLS Test"
        }))
        .send()
        .await
        .expect("register hls_url")
        .json()
        .await
        .expect("parse reg_hls");
    assert!(reg_hls.is_hls);
    assert_eq!(reg_hls.stream_url, "https://example.com/live/master.m3u8");

    let stream_hls_err = client
        .get(format!(
            "{base_url}/api/v1/media/{}/stream",
            reg_hls.media_id
        ))
        .send()
        .await
        .expect("stream remote hls should fail");
    assert_eq!(stream_hls_err.status(), StatusCode::BAD_REQUEST);
    let hls_err_env: ApiErrorEnvelope = stream_hls_err.json().await.expect("parse MEDIA_NOT_LOCAL");
    assert_eq!(hls_err_env.error.code, "MEDIA_NOT_LOCAL");

    let bad_url_reg = client
        .post(format!("{base_url}/api/v1/media/register"))
        .json(&json!({
            "source_type": "hls_url",
            "path_or_url": "javascript:alert(1)"
        }))
        .send()
        .await
        .expect("register invalid url");
    assert_eq!(bad_url_reg.status(), StatusCode::BAD_REQUEST);
    let bad_url_env: ApiErrorEnvelope = bad_url_reg.json().await.expect("parse INVALID_URL_SCHEME");
    assert_eq!(bad_url_env.error.code, "INVALID_URL_SCHEME");

    // -------------------------------------------------------------------------
    // 6. Glossary CRUD (default auto-empty 200; custom GET 404 -> PUT -> GET -> DELETE -> GET 404)
    // -------------------------------------------------------------------------
    let default_glossary = client
        .get(format!("{base_url}/api/v1/glossary/default"))
        .send()
        .await
        .expect("GET implicit default glossary");
    assert_eq!(default_glossary.status(), StatusCode::OK);
    let default_body: Value = default_glossary
        .json()
        .await
        .expect("parse default glossary");
    assert_eq!(default_body["id"], "default");
    assert!(default_body["entries"].as_array().unwrap().is_empty());

    let missing_glossary = client
        .get(format!("{base_url}/api/v1/glossary/anime_ep1"))
        .send()
        .await
        .expect("GET missing glossary");
    assert_eq!(missing_glossary.status(), StatusCode::NOT_FOUND);
    let gloss_404: ApiErrorEnvelope = missing_glossary.json().await.expect("404 envelope");
    assert_eq!(gloss_404.error.code, "GLOSSARY_NOT_FOUND");

    let put_resp: Value = client
        .put(format!("{base_url}/api/v1/glossary/anime_ep1"))
        .json(&json!({
            "id": "anime_ep1",
            "entries": [
                GlossaryEntry {
                    speaker: Some("Haru".to_string()),
                    source_term: "先輩".to_string(),
                    target_pronoun_or_term: "tiền bối / anh".to_string(),
                    relationship_note: Some("warm polite".to_string()),
                }
            ]
        }))
        .send()
        .await
        .expect("PUT glossary")
        .json()
        .await
        .expect("parse put glossary");
    assert_eq!(put_resp["id"], "anime_ep1");
    assert_eq!(put_resp["entries"].as_array().unwrap().len(), 1);
    let g_hash = put_resp["glossary_hash"].as_str().unwrap().to_string();
    assert!(!g_hash.is_empty());

    let get_resp: Value = client
        .get(format!("{base_url}/api/v1/glossary/anime_ep1"))
        .send()
        .await
        .expect("GET glossary")
        .json()
        .await
        .expect("parse get glossary");
    assert_eq!(get_resp["glossary_hash"], g_hash);

    // -------------------------------------------------------------------------
    // 7. SSE (/api/v1/subtitles/events?media_id=...) + sync + query
    // -------------------------------------------------------------------------
    let sse_resp = client
        .get(format!(
            "{base_url}/api/v1/subtitles/events?media_id={}",
            media1.media_id
        ))
        .send()
        .await
        .expect("connect SSE");
    assert_eq!(sse_resp.status(), StatusCode::OK);
    let mut sse_stream = sse_resp.bytes_stream();

    // Emit an unrelated event for another media_id -> SSE filter MUST drop it!
    let _ = state
        .scheduler
        .event_sender()
        .send(SchedulerEvent::JobError {
            media_id: "unrelated_media_id".to_string(),
            code: "NOISE".to_string(),
            message: "should be filtered out".to_string(),
            retryable: false,
        });

    // Trigger POST /api/v1/subtitles/sync on uploaded MP4
    let sync_resp: SyncResponse = client
        .post(format!("{base_url}/api/v1/subtitles/sync"))
        .json(&json!({
            "media_id": media1.media_id,
            "position_ms": 0,
            "language": "ja",
            "tier": "local_gguf",
            "glossary_id": "anime_ep1"
        }))
        .send()
        .await
        .expect("POST /subtitles/sync")
        .json()
        .await
        .expect("parse SyncResponse");
    assert_eq!(sync_resp.media_id, media1.media_id);
    assert!(!sync_resp.cues.is_empty());
    assert!(!sync_resp.coverage.is_empty());
    assert_eq!(sync_resp.tier_warning.code, "LOCAL_GGUF_PRIVATE_UNCENSORED");
    assert!(!sync_resp.tier_warning.blocks_selection);

    // Collect SSE events until we observe cue_ready + coverage_updated for media1
    let mut seen_cue_ready = false;
    let mut seen_coverage = false;
    let mut sse_buf = String::new();
    let sse_collect = tokio::time::timeout(Duration::from_secs(5), async {
        while !(seen_cue_ready && seen_coverage) {
            let chunk = sse_stream
                .next()
                .await
                .expect("SSE stream open")
                .expect("SSE chunk");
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
                            match evt {
                                SchedulerEvent::CueReady { media_id, .. } => {
                                    assert_eq!(media_id, media1.media_id);
                                    seen_cue_ready = true;
                                }
                                SchedulerEvent::CoverageUpdated { media_id, .. } => {
                                    assert_eq!(media_id, media1.media_id);
                                    seen_coverage = true;
                                }
                                SchedulerEvent::JobError { media_id, .. } => {
                                    assert_ne!(
                                        media_id, "unrelated_media_id",
                                        "SSE media_id filter leaked unrelated event"
                                    );
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
        }
    })
    .await;
    assert!(sse_collect.is_ok(), "timed out waiting for SSE events");

    // GET /api/v1/subtitles/query returns persisted cues & coverage
    let query_resp: Value = client
        .get(format!(
            "{base_url}/api/v1/subtitles/query?media_id={}&language=ja&tier=local_gguf",
            media1.media_id
        ))
        .send()
        .await
        .expect("GET /subtitles/query")
        .json()
        .await
        .expect("parse query response");
    assert!(!query_resp["cues"].as_array().unwrap().is_empty());
    assert!(!query_resp["coverage"].as_array().unwrap().is_empty());

    // -------------------------------------------------------------------------
    // 8. WebSocket (/api/v1/subtitles/ws?media_id=...) ping->pong + sync->events
    // -------------------------------------------------------------------------
    let host_port = base_url.strip_prefix("http://").unwrap();
    let mut ws = ws_connect(
        host_port,
        &format!("/api/v1/subtitles/ws?media_id={}", media1.media_id),
    )
    .await;

    ws_send_text(&mut ws, r#"{"type":"ping"}"#).await;
    let pong_raw = tokio::time::timeout(Duration::from_secs(3), ws_read_text_frame(&mut ws))
        .await
        .expect("WS pong timeout");
    let pong_json: Value = serde_json::from_str(&pong_raw).expect("parse pong");
    assert_eq!(pong_json["event"], "pong");

    let ws_sync_msg = json!({
        "type": "sync",
        "media_id": media1.media_id,
        "position_ms": 0,
        "language": "ja",
        "tier": "traditional_mt",
        "glossary_id": null,
        "tier_config": null
    })
    .to_string();
    ws_send_text(&mut ws, &ws_sync_msg).await;

    let mut ws_saw_warning = false;
    let mut ws_saw_cue = false;
    let ws_wait = tokio::time::timeout(Duration::from_secs(5), async {
        while !(ws_saw_warning && ws_saw_cue) {
            let frame_raw = ws_read_text_frame(&mut ws).await;
            let evt: SchedulerEvent = serde_json::from_str(&frame_raw).expect("parse WS event");
            match evt {
                SchedulerEvent::TierWarningEmitted { media_id, warning } => {
                    assert_eq!(media_id, media1.media_id);
                    if warning.code == "TRADITIONAL_MT_LITERAL_SOULLESS" {
                        assert!(!warning.blocks_selection);
                        ws_saw_warning = true;
                    }
                }
                SchedulerEvent::CueReady { media_id, cue } => {
                    assert_eq!(media_id, media1.media_id);
                    if cue.tier == TranslationTier::TraditionalMt {
                        ws_saw_cue = true;
                    }
                }
                _ => {}
            }
        }
    })
    .await;
    assert!(ws_wait.is_ok(), "timed out waiting for WS sync events");
    drop(ws);

    // -------------------------------------------------------------------------
    // 9. DELETE glossary + POST /api/v1/cache/clear + Error Envelopes
    // -------------------------------------------------------------------------
    let del_resp: Value = client
        .delete(format!("{base_url}/api/v1/glossary/anime_ep1"))
        .send()
        .await
        .expect("DELETE glossary")
        .json()
        .await
        .expect("parse delete glossary");
    assert_eq!(del_resp["deleted"], true);

    let after_del = client
        .get(format!("{base_url}/api/v1/glossary/anime_ep1"))
        .send()
        .await
        .expect("GET deleted glossary");
    assert_eq!(after_del.status(), StatusCode::NOT_FOUND);

    let clear_resp: Value = client
        .post(format!("{base_url}/api/v1/cache/clear"))
        .json(&json!({ "media_id": media1.media_id }))
        .send()
        .await
        .expect("POST /cache/clear")
        .json()
        .await
        .expect("parse cache clear");
    assert_eq!(clear_resp["cleared"], true);

    let after_clear: Value = client
        .get(format!(
            "{base_url}/api/v1/subtitles/query?media_id={}&language=ja&tier=local_gguf",
            media1.media_id
        ))
        .send()
        .await
        .expect("query after clear")
        .json()
        .await
        .expect("parse query after clear");
    assert!(after_clear["cues"].as_array().unwrap().is_empty());
    assert!(after_clear["coverage"].as_array().unwrap().is_empty());

    // Error envelope assertions: 404 unknown API endpoint, 404 unknown media, 400 bad JSON, 400 empty upload
    let api_404 = client
        .get(format!("{base_url}/api/v1/nonexistent_endpoint"))
        .send()
        .await
        .expect("404 API route");
    assert_eq!(api_404.status(), StatusCode::NOT_FOUND);
    let api_404_env: ApiErrorEnvelope = api_404.json().await.expect("parse 404 envelope");
    assert_eq!(api_404_env.error.code, "API_ENDPOINT_NOT_FOUND");

    let api_patch_404 = client
        .patch(format!("{base_url}/api/v1/nonexistent_endpoint"))
        .send()
        .await
        .expect("404 PATCH API route");
    assert_eq!(api_patch_404.status(), StatusCode::NOT_FOUND);
    let api_patch_env: ApiErrorEnvelope = api_patch_404.json().await.expect("parse PATCH 404");
    assert_eq!(api_patch_env.error.code, "API_ENDPOINT_NOT_FOUND");

    let media_404 = client
        .get(format!("{base_url}/api/v1/media/does_not_exist/stream"))
        .send()
        .await
        .expect("404 stream");
    assert_eq!(media_404.status(), StatusCode::NOT_FOUND);
    let media_404_env: ApiErrorEnvelope = media_404.json().await.expect("parse media 404");
    assert_eq!(media_404_env.error.code, "MEDIA_NOT_FOUND");

    let bad_json = client
        .post(format!("{base_url}/api/v1/device"))
        .header("Content-Type", "application/json")
        .body("{not-json")
        .send()
        .await
        .expect("400 bad json");
    assert_eq!(bad_json.status(), StatusCode::BAD_REQUEST);
    let bad_json_env: ApiErrorEnvelope = bad_json.json().await.expect("parse 400 json envelope");
    assert!(!bad_json_env.error.code.is_empty());

    let empty_upload_form = multipart::Form::new().part(
        "file",
        multipart::Part::bytes(Vec::<u8>::new()).file_name("empty.mp4"),
    );
    let empty_upload = client
        .post(format!("{base_url}/api/v1/media/upload"))
        .multipart(empty_upload_form)
        .send()
        .await
        .expect("400 empty upload");
    assert_eq!(empty_upload.status(), StatusCode::BAD_REQUEST);
    let empty_env: ApiErrorEnvelope = empty_upload.json().await.expect("parse empty upload err");
    assert_eq!(empty_env.error.code, "EMPTY_UPLOAD_FILE");

    state.scheduler.shutdown().await;
    server_handle.abort();
}
