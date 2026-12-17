use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use sub_config::AppConfig;
use sub_media::{
    build_windowed_playlist_slice, compute_bytes_media_id, compute_file_media_id,
    compute_file_media_id_async, decode_f32le_pcm, extract_pcm_window,
    extract_pcm_window_with_timeout, fetch_and_resolve_hls, parse_http_range,
    parse_master_playlist, parse_media_playlist, HlsByteRange, MediaExtractionSource,
    StreamingMediaHasher,
};
use sub_types::SubError;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempTestDir {
    path: PathBuf,
}

impl TempTestDir {
    fn new(prefix: &str) -> Self {
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "sub_media_empirical_{prefix}_{}_{}",
            std::process::id(),
            seq
        ));
        std::fs::create_dir_all(&path).expect("create temp test dir");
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

fn make_test_config(root: &Path) -> AppConfig {
    AppConfig {
        data_dir: root.join("data"),
        cache_db_path: root.join("data").join("cache.sqlite"),
        uploads_dir: root.join("data").join("uploads"),
        tmp_dir: root.join("tmp"),
        ..AppConfig::default()
    }
}

async fn run_ffmpeg(config: &AppConfig, args: &[&str]) {
    run_ffmpeg_in_dir(config, None, args).await;
}

async fn run_ffmpeg_in_dir(config: &AppConfig, cwd: Option<&Path>, args: &[&str]) {
    let mut cmd = tokio::process::Command::new(&config.ffmpeg_exe);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }
    #[cfg(windows)]
    {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let out = cmd.output().await.expect("spawn ffmpeg");
    assert!(
        out.status.success(),
        "ffmpeg failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[derive(Default)]
struct ServerStats {
    requested_paths: Vec<String>,
    bytes_served: u64,
    range_206_count: usize,
    max_single_response_bytes: u64,
}

async fn spawn_range_tracking_http_server(
    root_dir: PathBuf,
) -> (String, Arc<Mutex<ServerStats>>, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind local http listener");
    let addr = listener.local_addr().expect("local addr");
    let base_url = format!("http://{addr}");
    let stats = Arc::new(Mutex::new(ServerStats::default()));
    let stats_clone = Arc::clone(&stats);

    let handle = tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                break;
            };
            let root = root_dir.clone();
            let stats_req = Arc::clone(&stats_clone);
            tokio::spawn(async move {
                let mut req_buf = [0u8; 8192];
                let Ok(n) = socket.read(&mut req_buf).await else {
                    return;
                };
                if n == 0 {
                    return;
                }
                let req_text = String::from_utf8_lossy(&req_buf[..n]);
                let mut lines = req_text.lines();
                let path = lines
                    .next()
                    .and_then(|line| line.split_whitespace().nth(1))
                    .unwrap_or("/");
                let range_header = lines.find_map(|line| {
                    let (k, v) = line.split_once(':')?;
                    if k.trim().eq_ignore_ascii_case("range") {
                        Some(v.trim().to_string())
                    } else {
                        None
                    }
                });

                let clean_rel = path
                    .split('?')
                    .next()
                    .unwrap_or("/")
                    .trim_start_matches('/');
                if clean_rel.contains("..") {
                    let _ = socket
                        .write_all(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n")
                        .await;
                    return;
                }
                {
                    let mut guard = stats_req.lock().unwrap();
                    guard.requested_paths.push(clean_rel.to_string());
                }
                let file_path = root.join(clean_rel);
                match tokio::fs::read(&file_path).await {
                    Ok(body) => {
                        let content_type = if clean_rel.ends_with(".m3u8") {
                            "application/vnd.apple.mpegurl"
                        } else if clean_rel.ends_with(".ts") {
                            "video/mp2t"
                        } else if clean_rel.ends_with(".m4s") || clean_rel.ends_with(".mp4") {
                            "video/iso.segment"
                        } else {
                            "application/octet-stream"
                        };
                        let total_len = body.len() as u64;
                        match parse_http_range(range_header.as_deref(), total_len) {
                            Ok(None) => {
                                {
                                    let mut guard = stats_req.lock().unwrap();
                                    guard.bytes_served += total_len;
                                    guard.max_single_response_bytes =
                                        guard.max_single_response_bytes.max(total_len);
                                }
                                let header = format!(
                                    "HTTP/1.1 200 OK\r\nAccept-Ranges: bytes\r\nContent-Type: {content_type}\r\nContent-Length: {total_len}\r\nConnection: close\r\n\r\n"
                                );
                                let _ = socket.write_all(header.as_bytes()).await;
                                let _ = socket.write_all(&body).await;
                            }
                            Ok(Some((start, end))) => {
                                let slice = &body[start as usize..=end as usize];
                                {
                                    let mut guard = stats_req.lock().unwrap();
                                    guard.bytes_served += slice.len() as u64;
                                    guard.range_206_count += 1;
                                    guard.max_single_response_bytes =
                                        guard.max_single_response_bytes.max(slice.len() as u64);
                                }
                                let header = format!(
                                    "HTTP/1.1 206 Partial Content\r\nAccept-Ranges: bytes\r\nContent-Type: {content_type}\r\nContent-Range: bytes {start}-{end}/{total_len}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                    slice.len()
                                );
                                let _ = socket.write_all(header.as_bytes()).await;
                                let _ = socket.write_all(slice).await;
                            }
                            Err(_) => {
                                let header = format!(
                                    "HTTP/1.1 416 Range Not Satisfiable\r\nContent-Range: bytes */{total_len}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                                );
                                let _ = socket.write_all(header.as_bytes()).await;
                            }
                        }
                    }
                    Err(_) => {
                        let _ = socket
                            .write_all(
                                b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                            )
                            .await;
                    }
                }
            });
        }
    });

    (base_url, stats, handle)
}

fn rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    (samples.iter().map(|s| s * s).sum::<f32>() / (samples.len() as f32)).sqrt()
}

#[tokio::test]
async fn empirical_hls_30s_windowed_tone_at_18_to_22s_and_bandwidth_savings() {
    let temp = TempTestDir::new("hls_30s_tone");
    let config = make_test_config(temp.path());
    config.ensure_directories().expect("ensure dirs");

    let hls_dir = temp.path().join("hls");
    let variant_dir = hls_dir.join("stream");
    std::fs::create_dir_all(&variant_dir).expect("create hls dir");

    // 30s MP4: silence everywhere EXCEPT a strong 880 Hz tone at t=18..22s.
    let src_mp4 = temp.path().join("tone_30s.mp4");
    run_ffmpeg(
        &config,
        &[
            "-y",
            "-nostdin",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=160x120:r=15:d=30",
            "-f",
            "lavfi",
            "-i",
            "aevalsrc=if(between(t\\,18\\,22)\\,0.6*sin(2*PI*880*t)\\,0):s=44100:d=30",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-g",
            "30",
            "-keyint_min",
            "30",
            "-sc_threshold",
            "0",
            "-c:a",
            "aac",
            "-b:a",
            "96k",
            src_mp4.to_str().unwrap(),
        ],
    )
    .await;

    // Segment into 4s HLS .ts chunks (t=18..22s straddles seg_004 [16..20s] and seg_005 [20..24s]!)
    run_ffmpeg(
        &config,
        &[
            "-y",
            "-nostdin",
            "-i",
            src_mp4.to_str().unwrap(),
            "-c",
            "copy",
            "-hls_time",
            "4",
            "-hls_list_size",
            "0",
            "-hls_segment_filename",
            variant_dir.join("seg_%03d.ts").to_str().unwrap(),
            variant_dir.join("index.m3u8").to_str().unwrap(),
        ],
    )
    .await;

    let master_m3u8 =
        "#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=800000,CODECS=\"avc1.4d401e,mp4a.40.2\"\nstream/index.m3u8\n";
    std::fs::write(hls_dir.join("master.m3u8"), master_m3u8).expect("write master.m3u8");

    let mut total_ts_count = 0usize;
    let mut total_ts_bytes = 0u64;
    for entry in std::fs::read_dir(&variant_dir).expect("read variant dir") {
        let entry = entry.unwrap();
        if entry.path().extension().and_then(|x| x.to_str()) == Some("ts") {
            total_ts_count += 1;
            total_ts_bytes += entry.metadata().unwrap().len();
        }
    }
    assert!(
        total_ts_count >= 7,
        "expected >= 7 HLS segments for 30s stream, got {total_ts_count}"
    );

    let (base_url, stats, server_handle) = spawn_range_tracking_http_server(hls_dir).await;
    let master_url = format!("{base_url}/master.m3u8");

    // Extract [18_000, 22_000] -> non-zero relative_offset_ms (~2000ms) inside seg_004!
    let t0 = Instant::now();
    let tone_pcm = extract_pcm_window(
        &config,
        &MediaExtractionSource::HlsUrl(master_url.clone()),
        18_000,
        22_000,
    )
    .await
    .expect("extract [18_000, 22_000] from 30s HLS");
    let elapsed_tone = t0.elapsed();

    let (unique_ts_fetched, bytes_served_for_tone) = {
        let mut guard = stats.lock().unwrap();
        let unique: BTreeSet<String> = guard
            .requested_paths
            .iter()
            .filter(|p| p.ends_with(".ts"))
            .cloned()
            .collect();
        let bytes = guard.bytes_served;
        guard.requested_paths.clear();
        guard.bytes_served = 0;
        (unique, bytes)
    };

    assert!(
        (56_000..=68_000).contains(&tone_pcm.len()),
        "expected ~64000 PCM samples for 4s window @ 16kHz, got {}",
        tone_pcm.len()
    );
    let tone_rms = rms(&tone_pcm);
    let mid = tone_pcm.len() / 2;
    let first_half_rms = rms(&tone_pcm[..mid]);
    let second_half_rms = rms(&tone_pcm[mid..]);

    assert!(
        tone_rms > 0.15,
        "expected high RMS (>0.15) at t=18..22s, got {tone_rms} (first_half={first_half_rms}, second_half={second_half_rms})"
    );
    assert!(
        first_half_rms > 0.10 && second_half_rms > 0.10,
        "expected tone across BOTH halves of [18..22s], got first={first_half_rms}, second={second_half_rms}"
    );

    // Must only fetch the overlapping segments (seg_004, seg_005), NOT all segments!
    assert!(
        unique_ts_fetched.len() <= 2 && unique_ts_fetched.len() < total_ts_count,
        "expected <= 2 unique segments fetched out of {total_ts_count}, got {unique_ts_fetched:?}"
    );
    assert!(
        bytes_served_for_tone < total_ts_bytes,
        "expected windowed HLS fetch ({bytes_served_for_tone} B) < full stream ({total_ts_bytes} B)"
    );
    assert!(
        elapsed_tone.as_secs_f32() < 5.0,
        "expected fast windowed extraction (<5s), took {:?}",
        elapsed_tone
    );

    // Adjacent silent regions right before [16_000, 17_700] and right after [22_300, 24_000]
    let pre_silent_pcm = extract_pcm_window(
        &config,
        &MediaExtractionSource::HlsUrl(master_url.clone()),
        16_000,
        17_700,
    )
    .await
    .expect("extract pre-tone silence [16_000, 17_700]");
    assert!(
        rms(&pre_silent_pcm) < 0.01,
        "expected silence RMS (<0.01) before t=18s, got {}",
        rms(&pre_silent_pcm)
    );

    let post_silent_pcm = extract_pcm_window(
        &config,
        &MediaExtractionSource::HlsUrl(master_url.clone()),
        22_300,
        24_000,
    )
    .await
    .expect("extract post-tone silence [22_300, 24_000]");
    assert!(
        rms(&post_silent_pcm) < 0.01,
        "expected silence RMS (<0.01) after t=22s, got {}",
        rms(&post_silent_pcm)
    );

    // Early silent window [4_000, 8_000]
    let early_silent_pcm = extract_pcm_window(
        &config,
        &MediaExtractionSource::HlsUrl(master_url),
        4_000,
        8_000,
    )
    .await
    .expect("extract [4_000, 8_000] from 30s HLS");
    assert!(
        rms(&early_silent_pcm) < 0.005,
        "expected silence RMS (<0.005) at t=4..8s, got {}",
        rms(&early_silent_pcm)
    );

    server_handle.abort();
}

#[tokio::test]
async fn empirical_hls_fmp4_ext_x_map_and_byterange_single_file_extraction() {
    let temp = TempTestDir::new("hls_fmp4_byterange");
    let config = make_test_config(temp.path());
    config.ensure_directories().expect("ensure dirs");

    let src_mp4 = temp.path().join("tone_12s.mp4");
    run_ffmpeg(
        &config,
        &[
            "-y",
            "-nostdin",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=160x120:r=15:d=12",
            "-f",
            "lavfi",
            "-i",
            "aevalsrc=if(between(t\\,6\\,9)\\,0.6*sin(2*PI*660*t)\\,0):s=44100:d=12",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-g",
            "30",
            "-keyint_min",
            "30",
            "-sc_threshold",
            "0",
            "-c:a",
            "aac",
            "-b:a",
            "96k",
            src_mp4.to_str().unwrap(),
        ],
    )
    .await;

    // 1. Real fMP4 HLS (#EXT-X-MAP + .m4s segments)
    let fmp4_dir = temp.path().join("fmp4_hls");
    std::fs::create_dir_all(&fmp4_dir).expect("create fmp4_hls dir");
    run_ffmpeg_in_dir(
        &config,
        Some(&fmp4_dir),
        &[
            "-y",
            "-nostdin",
            "-i",
            src_mp4.to_str().unwrap(),
            "-c",
            "copy",
            "-hls_time",
            "3",
            "-hls_list_size",
            "0",
            "-hls_segment_type",
            "fmp4",
            "-hls_fmp4_init_filename",
            "init.mp4",
            "-hls_segment_filename",
            "chunk_%03d.m4s",
            "index.m3u8",
        ],
    )
    .await;

    let (fmp4_url, fmp4_stats, fmp4_server) = spawn_range_tracking_http_server(fmp4_dir).await;
    let fmp4_tone = extract_pcm_window(
        &config,
        &MediaExtractionSource::HlsUrl(format!("{fmp4_url}/index.m3u8")),
        6_000,
        9_000,
    )
    .await
    .expect("extract [6_000, 9_000] from fMP4 HLS");
    assert!(
        (40_000..=52_000).contains(&fmp4_tone.len()),
        "expected ~48000 samples for 3s fMP4 HLS window, got {}",
        fmp4_tone.len()
    );
    assert!(
        rms(&fmp4_tone) > 0.15,
        "expected high RMS from fMP4 HLS tone window, got {}",
        rms(&fmp4_tone)
    );
    {
        let guard = fmp4_stats.lock().unwrap();
        assert!(
            guard.requested_paths.iter().any(|p| p == "init.mp4"),
            "expected init.mp4 to be fetched for #EXT-X-MAP, got {:?}",
            guard.requested_paths
        );
    }
    let fmp4_silent = extract_pcm_window(
        &config,
        &MediaExtractionSource::HlsUrl(format!("{fmp4_url}/index.m3u8")),
        1_000,
        4_000,
    )
    .await
    .expect("extract silent window from fMP4 HLS");
    assert!(
        rms(&fmp4_silent) < 0.01,
        "expected silence RMS (<0.01) at t=1..4s in fMP4 HLS, got {}",
        rms(&fmp4_silent)
    );
    fmp4_server.abort();

    // 2. Real single-file byte-range HLS (-hls_flags single_file -> #EXT-X-BYTERANGE)
    let br_dir = temp.path().join("byterange_hls");
    std::fs::create_dir_all(&br_dir).expect("create byterange_hls dir");
    run_ffmpeg(
        &config,
        &[
            "-y",
            "-nostdin",
            "-i",
            src_mp4.to_str().unwrap(),
            "-c",
            "copy",
            "-hls_time",
            "3",
            "-hls_list_size",
            "0",
            "-hls_flags",
            "single_file",
            "-hls_segment_filename",
            br_dir.join("all.ts").to_str().unwrap(),
            br_dir.join("index.m3u8").to_str().unwrap(),
        ],
    )
    .await;
    let total_all_ts_bytes = std::fs::metadata(br_dir.join("all.ts")).unwrap().len();

    let (br_url, br_stats, br_server) = spawn_range_tracking_http_server(br_dir).await;
    let br_tone = extract_pcm_window(
        &config,
        &MediaExtractionSource::HlsUrl(format!("{br_url}/index.m3u8")),
        6_000,
        9_000,
    )
    .await
    .expect("extract [6_000, 9_000] from byte-range HLS");
    assert!(
        rms(&br_tone) > 0.15,
        "expected high RMS from byte-range HLS tone window, got {}",
        rms(&br_tone)
    );
    {
        let guard = br_stats.lock().unwrap();
        assert!(
            guard.range_206_count > 0,
            "expected HTTP 206 Range requests for #EXT-X-BYTERANGE playlist"
        );
        assert!(
            guard.max_single_response_bytes < total_all_ts_bytes,
            "expected each Range slice ({}) < total single-file size ({})",
            guard.max_single_response_bytes,
            total_all_ts_bytes
        );
    }
    br_server.abort();
}

#[tokio::test]
async fn empirical_no_audio_stream_with_an_flag_local_and_hls() {
    let temp = TempTestDir::new("no_audio_an");
    let config = make_test_config(temp.path());
    config.ensure_directories().expect("ensure dirs");

    let av_mp4 = temp.path().join("with_audio.mp4");
    run_ffmpeg(
        &config,
        &[
            "-y",
            "-nostdin",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:s=160x120:d=3",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=44100:duration=3",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            av_mp4.to_str().unwrap(),
        ],
    )
    .await;

    // Strip audio explicitly using -an
    let stripped_mp4 = temp.path().join("stripped_an.mp4");
    run_ffmpeg(
        &config,
        &[
            "-y",
            "-nostdin",
            "-i",
            av_mp4.to_str().unwrap(),
            "-c:v",
            "copy",
            "-an",
            stripped_mp4.to_str().unwrap(),
        ],
    )
    .await;

    let err_local = extract_pcm_window(
        &config,
        &MediaExtractionSource::LocalFile(stripped_mp4.clone()),
        0,
        2000,
    )
    .await;
    assert!(
        matches!(
            err_local,
            Err(SubError::UnprocessableEntity { ref code, .. }) if code == "NO_AUDIO_STREAM"
        ),
        "expected NO_AUDIO_STREAM for -an MP4, got {err_local:?}"
    );

    // Also test HLS stream generated from video-only -an MP4
    let hls_dir = temp.path().join("hls_no_audio");
    std::fs::create_dir_all(&hls_dir).expect("create hls dir");
    run_ffmpeg(
        &config,
        &[
            "-y",
            "-nostdin",
            "-i",
            stripped_mp4.to_str().unwrap(),
            "-c:v",
            "copy",
            "-hls_time",
            "1",
            "-hls_list_size",
            "0",
            "-hls_segment_filename",
            hls_dir.join("seg_%03d.ts").to_str().unwrap(),
            hls_dir.join("index.m3u8").to_str().unwrap(),
        ],
    )
    .await;

    let (base_url, _stats, server_handle) = spawn_range_tracking_http_server(hls_dir).await;
    let err_hls = extract_pcm_window(
        &config,
        &MediaExtractionSource::HlsUrl(format!("{base_url}/index.m3u8")),
        0,
        2000,
    )
    .await;
    assert!(
        matches!(
            err_hls,
            Err(SubError::UnprocessableEntity { ref code, .. }) if code == "NO_AUDIO_STREAM"
        ),
        "expected NO_AUDIO_STREAM for -an HLS stream, got {err_hls:?}"
    );

    server_handle.abort();
}

#[tokio::test]
async fn empirical_live_hls_extraction_past_eof_and_timeout_safety() {
    let temp = TempTestDir::new("live_and_timeout");
    let config = make_test_config(temp.path());
    config.ensure_directories().expect("ensure dirs");

    let av_mp4 = temp.path().join("tone_6s.mp4");
    run_ffmpeg(
        &config,
        &[
            "-y",
            "-nostdin",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=160x120:r=15:d=6",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=500:sample_rate=44100:duration=6",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-g",
            "30",
            "-c:a",
            "aac",
            av_mp4.to_str().unwrap(),
        ],
    )
    .await;

    // 1. Seeking past EOF on local file with audio returns empty Vec (not NO_AUDIO_STREAM)
    let past_eof = extract_pcm_window(
        &config,
        &MediaExtractionSource::LocalFile(av_mp4.clone()),
        30_000,
        32_000,
    )
    .await
    .expect("past-EOF window should succeed cleanly");
    assert!(
        past_eof.is_empty(),
        "expected empty PCM past EOF, got {} samples",
        past_eof.len()
    );

    // 2. Live HLS playlist (no #EXT-X-ENDLIST) -> extract_pcm_window succeeds on available window
    let live_dir = temp.path().join("live_hls");
    std::fs::create_dir_all(&live_dir).expect("create live_hls");
    run_ffmpeg(
        &config,
        &[
            "-y",
            "-nostdin",
            "-i",
            av_mp4.to_str().unwrap(),
            "-c",
            "copy",
            "-hls_time",
            "2",
            "-hls_list_size",
            "0",
            "-hls_segment_filename",
            live_dir.join("seg_%03d.ts").to_str().unwrap(),
            live_dir.join("vod.m3u8").to_str().unwrap(),
        ],
    )
    .await;
    let vod_m3u8 = std::fs::read_to_string(live_dir.join("vod.m3u8")).unwrap();
    let live_m3u8: String = vod_m3u8
        .lines()
        .filter(|l| !l.trim().starts_with("#EXT-X-ENDLIST"))
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    std::fs::write(live_dir.join("live.m3u8"), live_m3u8).unwrap();

    let (live_url, _stats, live_server) = spawn_range_tracking_http_server(live_dir).await;
    let live_pcm = extract_pcm_window(
        &config,
        &MediaExtractionSource::HlsUrl(format!("{live_url}/live.m3u8")),
        2_000,
        4_500,
    )
    .await
    .expect("extract from live HLS playlist without ENDLIST");
    assert!(
        rms(&live_pcm) > 0.05,
        "expected audible PCM from live HLS window, got {}",
        rms(&live_pcm)
    );
    live_server.abort();

    // 3. Timeout against stalled HTTP server returns Timeout error cleanly (no hang)
    let stalled_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let stalled_addr = stalled_listener.local_addr().unwrap();
    let stalled_task = tokio::spawn(async move {
        if let Ok((mut sock, _)) = stalled_listener.accept().await {
            let mut buf = [0u8; 1024];
            let _ = sock.read(&mut buf).await;
            tokio::time::sleep(Duration::from_secs(5)).await;
        }
    });
    let timeout_res = extract_pcm_window_with_timeout(
        &config,
        &MediaExtractionSource::HttpUrl(format!("http://{stalled_addr}/slow.mp4")),
        0,
        1000,
        Duration::from_millis(150),
    )
    .await;
    assert!(
        matches!(timeout_res, Err(SubError::Timeout { .. })),
        "expected Timeout error on stalled HTTP server, got {timeout_res:?}"
    );
    stalled_task.abort();
}

#[test]
fn empirical_parse_http_range_boundaries() {
    // 1-byte file
    assert_eq!(
        parse_http_range(Some("bytes=0-0"), 1).unwrap(),
        Some((0, 0))
    );
    assert_eq!(parse_http_range(Some("bytes=0-"), 1).unwrap(), Some((0, 0)));
    assert_eq!(parse_http_range(Some("bytes=-1"), 1).unwrap(), Some((0, 0)));
    assert_eq!(
        parse_http_range(Some("bytes=0-999999"), 1).unwrap(),
        Some((0, 0))
    );
    assert!(matches!(
        parse_http_range(Some("bytes=1-1"), 1),
        Err(SubError::RangeNotSatisfiable { .. })
    ));

    // Clamping to total_len - 1
    assert_eq!(
        parse_http_range(Some("bytes=0-999999"), 4096).unwrap(),
        Some((0, 4095))
    );
    assert_eq!(
        parse_http_range(Some("bytes=0-18446744073709551615"), 4096).unwrap(),
        Some((0, 4095))
    );

    // 416 cases requested + overflow bounds
    for case in [
        "bytes=-0",
        "bytes=10-5",
        "bytes=0-1, 2-3",
        "bytes=18446744073709551616-",
        "bytes=-18446744073709551616",
    ] {
        assert!(
            matches!(
                parse_http_range(Some(case), 1000),
                Err(SubError::RangeNotSatisfiable { .. })
            ),
            "expected 416 for '{case}'"
        );
    }

    // 0-byte file -> 416 for any Range
    assert!(matches!(
        parse_http_range(Some("bytes=0-0"), 0),
        Err(SubError::RangeNotSatisfiable { .. })
    ));
    assert!(matches!(
        parse_http_range(Some("bytes=-1"), 0),
        Err(SubError::RangeNotSatisfiable { .. })
    ));
    assert_eq!(parse_http_range(None, 0).unwrap(), None);
}

#[tokio::test]
async fn empirical_hls_master_audio_rendition_byterange_map_and_live() {
    // 1. Master playlist with #EXT-X-MEDIA:TYPE=AUDIO, relative URLs, and variant ordering
    let master_m3u8 = "\u{feff}#EXTM3U
#EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID=\"audio-hi\",NAME=\"English\",LANGUAGE=\"en\",DEFAULT=NO,AUTOSELECT=NO,URI=\"../audio/en/index.m3u8?q=1\"
#EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID=\"audio-hi\",NAME=\"Japanese\",LANGUAGE=\"ja\",DEFAULT=YES,AUTOSELECT=YES,URI=\"audio/ja/index.m3u8\"
#EXT-X-STREAM-INF:BANDWIDTH=3000000,CODECS=\"avc1.640028,mp4a.40.2\",AUDIO=\"audio-hi\"
video/1080p.m3u8
#EXT-X-STREAM-INF:BANDWIDTH=9000000,CODECS=\"avc1.640032\"
video/4k_no_audio.m3u8
";
    let master = parse_master_playlist(master_m3u8, "https://cdn.example.com/root/v1/master.m3u8")
        .expect("parse master with BOM and alternate relative audio");
    assert_eq!(
        master.select_audio_playlist_url().as_deref(),
        Some("https://cdn.example.com/root/v1/audio/ja/index.m3u8")
    );
    assert_eq!(
        master.audio_renditions[0].uri.as_deref(),
        Some("https://cdn.example.com/root/audio/en/index.m3u8?q=1")
    );

    // 2. #EXT-X-BYTERANGE implicit offset chaining across interleaved URIs + #EXT-X-MAP relative init resolution
    let media_m3u8 = "#EXTM3U
#EXT-X-VERSION:7
#EXT-X-TARGETDURATION:5
#EXT-X-MAP:URI=\"/init/base.mp4?tok=9\",BYTERANGE=\"512@0\"
#EXTINF:4.0,
#EXT-X-BYTERANGE:100@512
a.m4s
#EXTINF:4.0,
#EXT-X-BYTERANGE:200
a.m4s
#EXTINF:4.0,
#EXT-X-BYTERANGE:300@0
b.m4s
#EXTINF:4.0,
#EXT-X-BYTERANGE:150
a.m4s
#EXTINF:4.0,
#EXT-X-BYTERANGE:250
b.m4s
#EXT-X-ENDLIST
";
    let media = parse_media_playlist(media_m3u8, "https://cdn.example.com/sub/dir/prog.m3u8")
        .expect("parse interleaved byterange + map");
    assert_eq!(
        media.segments[0].map.as_ref().unwrap().uri,
        "https://cdn.example.com/init/base.mp4?tok=9"
    );
    assert_eq!(
        media.segments[0].byte_range,
        Some(HlsByteRange {
            length: 100,
            offset: 512
        })
    );
    assert_eq!(
        media.segments[1].byte_range,
        Some(HlsByteRange {
            length: 200,
            offset: 612
        })
    );
    assert_eq!(
        media.segments[2].byte_range,
        Some(HlsByteRange {
            length: 300,
            offset: 0
        })
    );
    assert_eq!(
        media.segments[3].byte_range,
        Some(HlsByteRange {
            length: 150,
            offset: 812
        })
    );
    assert_eq!(
        media.segments[4].byte_range,
        Some(HlsByteRange {
            length: 250,
            offset: 300
        })
    );

    // Windowed slice preserves #EXT-X-MAP + #EXT-X-BYTERANGE
    let slice = build_windowed_playlist_slice(&media, 9_000, 15_000).expect("slice");
    assert_eq!(slice.segment_count, 2);
    assert_eq!(slice.window_origin_ms, 8_000);
    assert_eq!(slice.relative_offset_ms, 1_000);
    assert!(slice.playlist_m3u8.contains(
        "#EXT-X-MAP:URI=\"https://cdn.example.com/init/base.mp4?tok=9\",BYTERANGE=\"512@0\""
    ));
    assert!(slice
        .playlist_m3u8
        .contains("https://cdn.example.com/sub/dir/b.m4s"));
    assert!(slice
        .playlist_m3u8
        .contains("https://cdn.example.com/sub/dir/a.m4s"));

    // 3. Live playlist -> duration_ms == None, and real HTTP fetch_and_resolve_hls with demuxed audio
    let temp = TempTestDir::new("hls_live_audio_http");
    std::fs::create_dir_all(temp.path().join("audio/ja")).expect("create audio/ja");
    std::fs::create_dir_all(temp.path().join("video")).expect("create video");

    std::fs::write(
        temp.path().join("master.m3u8"),
        "#EXTM3U\n#EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID=\"g1\",NAME=\"JA\",DEFAULT=YES,URI=\"audio/ja/live.m3u8\"\n#EXT-X-STREAM-INF:BANDWIDTH=1000000,AUDIO=\"g1\"\nvideo/v.m3u8\n",
    )
    .unwrap();
    std::fs::write(
        temp.path().join("audio/ja/live.m3u8"),
        "#EXTM3U\n#EXT-X-TARGETDURATION:6\n#EXT-X-MEDIA-SEQUENCE:50\n#EXTINF:5.5,\nseg50.ts\n#EXTINF:5.5,\nseg51.ts\n",
    )
    .unwrap();

    let (base_url, _stats, server_handle) =
        spawn_range_tracking_http_server(temp.path().to_path_buf()).await;
    let resolved =
        fetch_and_resolve_hls(&format!("{base_url}/master.m3u8"), Duration::from_secs(5))
            .await
            .expect("fetch_and_resolve_hls");
    assert_eq!(resolved.media_url, format!("{base_url}/audio/ja/live.m3u8"));
    assert!(!resolved.media.has_endlist);
    assert_eq!(resolved.media.total_duration_ms, None);
    assert_eq!(resolved.media.segments.len(), 2);
    assert_eq!(
        resolved.media.segments[0].uri,
        format!("{base_url}/audio/ja/seg50.ts")
    );

    server_handle.abort();
}

#[tokio::test]
async fn empirical_streaming_file_vs_bytes_media_id_determinism() {
    let temp = TempTestDir::new("hash_det");

    // Empty file
    let empty_path = temp.path().join("empty.bin");
    std::fs::write(&empty_path, b"").unwrap();
    assert_eq!(
        compute_file_media_id(&empty_path).unwrap(),
        compute_bytes_media_id(b"")
    );

    // Test sizes straddling 64 KiB buffer boundary: 65535, 65536, 65537, 250000
    for len in [65_535usize, 65_536, 65_537, 250_000] {
        let data: Vec<u8> = (0..len).map(|i| ((i * 31 + 17) & 0xFF) as u8).collect();
        let file_path = temp.path().join(format!("blob_{len}.bin"));
        std::fs::write(&file_path, &data).unwrap();

        let expected = compute_bytes_media_id(&data);
        let sync_hash = compute_file_media_id(&file_path).unwrap();
        let async_hash = compute_file_media_id_async(&file_path).await.unwrap();

        let mut streamer = StreamingMediaHasher::new();
        let mut offset = 0usize;
        for step in [1usize, 7, 1023, 65_536, 4096] {
            if offset >= data.len() {
                break;
            }
            let end = (offset + step).min(data.len());
            streamer.update(&data[offset..end]);
            offset = end;
        }
        if offset < data.len() {
            streamer.update(&data[offset..]);
        }
        let stream_hash = streamer.finalize();

        assert_eq!(sync_hash, expected, "sync mismatch at len={len}");
        assert_eq!(async_hash, expected, "async mismatch at len={len}");
        assert_eq!(stream_hash, expected, "streaming mismatch at len={len}");
    }
}

#[test]
fn empirical_decode_f32le_pcm_sanitization_and_trailing_bytes() {
    let mut raw = Vec::new();
    raw.extend_from_slice(&0.5f32.to_le_bytes());
    raw.extend_from_slice(&2.5f32.to_le_bytes());
    raw.extend_from_slice(&(-3.0f32).to_le_bytes());
    raw.extend_from_slice(&f32::NAN.to_le_bytes());
    raw.extend_from_slice(&f32::INFINITY.to_le_bytes());
    raw.extend_from_slice(&f32::NEG_INFINITY.to_le_bytes());
    raw.extend_from_slice(&[0xAA, 0xBB, 0xCC]); // 3 trailing bytes

    let decoded = decode_f32le_pcm(&raw);
    assert_eq!(decoded, vec![0.5, 1.0, -1.0, 0.0, 0.0, 0.0]);
}
