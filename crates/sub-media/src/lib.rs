pub mod ffmpeg;
pub mod hash;
pub mod hls;
pub mod probe;
pub mod range;

pub use ffmpeg::{
    decode_f32le_pcm, extract_pcm_window, extract_pcm_window_with_headers,
    extract_pcm_window_with_headers_and_timeout, extract_pcm_window_with_timeout,
    MediaExtractionSource, DEFAULT_FFMPEG_TIMEOUT, TARGET_SAMPLE_RATE_HZ,
};
pub use hash::{
    canonicalize_url, compute_bytes_media_id, compute_file_media_id, compute_file_media_id_async,
    compute_url_media_id, StreamingMediaHasher,
};
pub use hls::{
    build_windowed_playlist, build_windowed_playlist_slice, fetch_and_resolve_hls,
    fetch_and_resolve_hls_with_headers, format_ffmpeg_headers, parse_master_playlist,
    parse_media_playlist, parse_playlist_kind, sanitize_http_headers, HlsAudioRendition,
    HlsByteRange, HlsMapSegment, HlsSegment, HlsVariant, MasterPlaylist, MediaPlaylist,
    PlaylistKind, ResolvedHlsMedia, WindowedPlaylist, DEFAULT_HLS_FETCH_TIMEOUT,
};
pub use probe::{
    parse_ffprobe_json, probe_media, probe_media_with_headers, probe_media_with_timeout,
    MediaProbeResult, DEFAULT_FFPROBE_TIMEOUT,
};
pub use range::parse_http_range;

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};
    use std::process::Stdio;
    use std::sync::atomic::{AtomicU64, Ordering};
    use sub_config::AppConfig;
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
                "sub_media_{prefix}_{}_{}",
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

    #[test]
    fn deterministic_url_and_file_media_id_hashing() {
        let id1 = compute_url_media_id("https://EXAMPLE.COM:443/live/stream.m3u8?token=abc#frag1");
        let id2 = compute_url_media_id("  https://example.com/live/stream.m3u8?token=abc#frag2  ");
        assert_eq!(id1, id2);
        assert_eq!(id1.len(), 64);

        let id_diff_query = compute_url_media_id("https://example.com/live/stream.m3u8?token=xyz");
        assert_ne!(id1, id_diff_query);

        let temp = TempTestDir::new("hash");
        let file_a = temp.path().join("video_a.bin");
        let file_b = temp.path().join("video_b.bin");
        let payload = vec![0x42u8; 200_000];
        std::fs::write(&file_a, &payload).expect("write file_a");
        std::fs::write(&file_b, &payload).expect("write file_b");

        let hash_a = compute_file_media_id(&file_a).expect("hash a");
        let hash_b = compute_file_media_id(&file_b).expect("hash b");
        assert_eq!(hash_a, hash_b);
        assert_eq!(hash_a, compute_bytes_media_id(&payload));

        let mut streamer = StreamingMediaHasher::new();
        streamer.update(&payload[..12345]);
        streamer.update(&payload[12345..]);
        assert_eq!(streamer.finalize(), hash_a);

        // Missing file -> NotFound; directory -> InvalidInput
        let missing = temp.path().join("missing.mp4");
        assert!(matches!(
            compute_file_media_id(&missing),
            Err(SubError::NotFound { .. })
        ));
        assert!(matches!(
            compute_file_media_id(temp.path()),
            Err(SubError::InvalidInput { .. })
        ));
    }

    #[test]
    fn http_range_parsing_valid_and_416_cases() {
        assert_eq!(parse_http_range(None, 1000).expect("none"), None);
        assert_eq!(parse_http_range(None, 0).expect("none empty"), None);

        assert_eq!(
            parse_http_range(Some("bytes=0-499"), 1000).expect("first half"),
            Some((0, 499))
        );
        assert_eq!(
            parse_http_range(Some("BYTES=500-"), 1000).expect("open ended"),
            Some((500, 999))
        );
        assert_eq!(
            parse_http_range(Some("bytes=-200"), 1000).expect("suffix"),
            Some((800, 999))
        );
        assert_eq!(
            parse_http_range(Some("bytes=-5000"), 1000).expect("suffix clamp"),
            Some((0, 999))
        );
        assert_eq!(
            parse_http_range(Some("bytes=0-99999"), 1000).expect("end clamp"),
            Some((0, 999))
        );

        for invalid in [
            "",
            "   ",
            "items=0-10",
            "bytes=",
            "bytes=-",
            "bytes=-0",
            "bytes=1000-1005",
            "bytes=1000-",
            "bytes=500-100",
            "bytes=0-10, 20-30",
            "bytes=abc-def",
            "bytes=0-xyz",
        ] {
            let res = parse_http_range(Some(invalid), 1000);
            assert!(
                matches!(res, Err(SubError::RangeNotSatisfiable { .. })),
                "expected 416 for '{invalid}', got {res:?}"
            );
        }

        assert!(matches!(
            parse_http_range(Some("bytes=0-0"), 0),
            Err(SubError::RangeNotSatisfiable { .. })
        ));
    }

    #[test]
    fn master_playlist_parsing_and_variant_selection() {
        let master_m3u8 = r#"#EXTM3U
#EXT-X-VERSION:4
#EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID="aac",NAME="Japanese",LANGUAGE="ja",DEFAULT=YES,AUTOSELECT=YES,URI="audio/ja.m3u8"
#EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID="aac",NAME="Commentary",LANGUAGE="en",DEFAULT=NO,AUTOSELECT=NO,URI="audio/en.m3u8"
#EXT-X-STREAM-INF:BANDWIDTH=5000000,CODECS="avc1.640028"
video_only_1080p/prog.m3u8
#EXT-X-STREAM-INF:BANDWIDTH=800000,AVERAGE-BANDWIDTH=750000,CODECS="avc1.4d401e,mp4a.40.2",RESOLUTION=640x360,AUDIO="aac"
low/prog.m3u8
#EXT-X-STREAM-INF:BANDWIDTH=2400000,CODECS="avc1.4d401f,mp4a.40.2",RESOLUTION=1280x720,AUDIO="aac"
https://cdn.example.net/hd/prog.m3u8
"#;

        let master =
            parse_master_playlist(master_m3u8, "https://origin.example.com/v1/master.m3u8")
                .expect("parse master");
        assert_eq!(master.variants.len(), 3);
        assert_eq!(master.audio_renditions.len(), 2);

        // Should skip higher-bandwidth video-only variant and pick 2.4 Mbps audio-enabled variant
        let best = master.select_best_variant().expect("best variant");
        assert_eq!(best.bandwidth, 2_400_000);
        assert_eq!(best.uri, "https://cdn.example.net/hd/prog.m3u8");

        // Audio playlist URL resolves to default Japanese demuxed audio rendition
        assert_eq!(
            master.select_audio_playlist_url().as_deref(),
            Some("https://origin.example.com/v1/audio/ja.m3u8")
        );

        // When no demuxed audio URI is present, falls back to best variant URI
        let muxed_master = r#"#EXTM3U
#EXT-X-STREAM-INF:BANDWIDTH=500000
360p.m3u8
#EXT-X-STREAM-INF:BANDWIDTH=1500000
720p.m3u8
"#;
        let muxed =
            parse_master_playlist(muxed_master, "https://cdn.example.com/stream/master.m3u8")
                .expect("muxed master");
        assert_eq!(
            muxed.select_audio_playlist_url().as_deref(),
            Some("https://cdn.example.com/stream/720p.m3u8")
        );
        // Audio-only extraction prefers lowest-bandwidth audio-bearing variant (360p)
        assert_eq!(
            muxed.select_audio_extraction_playlist_url().as_deref(),
            Some("https://cdn.example.com/stream/360p.m3u8")
        );

        // Header sanitization drops non-allowlisted & CRLF injection headers
        let mut raw_hdrs = std::collections::BTreeMap::new();
        raw_hdrs.insert(
            "Referer".to_string(),
            "https://example.com/watch".to_string(),
        );
        raw_hdrs.insert("Origin".to_string(), "https://example.com".to_string());
        raw_hdrs.insert("X-Evil".to_string(), "1".to_string());
        raw_hdrs.insert("User-Agent".to_string(), "Bad\r\nInjected: 1".to_string());
        let formatted = format_ffmpeg_headers(&raw_hdrs).expect("formatted headers");
        assert!(formatted.contains("Referer: https://example.com/watch\r\n"));
        assert!(formatted.contains("Origin: https://example.com\r\n"));
        assert!(!formatted.contains("X-Evil"));
        assert!(!formatted.contains("Injected"));
    }

    #[test]
    fn media_playlist_fmp4_byterange_live_and_windowed_slice() {
        let vod_fmp4 = r#"#EXTM3U
#EXT-X-VERSION:7
#EXT-X-TARGETDURATION:6
#EXT-X-MEDIA-SEQUENCE:10
#EXT-X-MAP:URI="../init/header.mp4",BYTERANGE="720@0"
#EXT-X-KEY:METHOD=AES-128,URI="keys/k1.key",IV=0x1234
#EXTINF:5.000,
#EXT-X-BYTERANGE:1000@720
media.m4s
#EXTINF:5.000,
#EXT-X-BYTERANGE:1200
media.m4s
#EXTINF:5.000,
#EXT-X-BYTERANGE:1500
media.m4s
#EXTINF:5.000,
#EXT-X-BYTERANGE:1800@5000
media.m4s
#EXT-X-ENDLIST
"#;

        let playlist =
            parse_media_playlist(vod_fmp4, "https://cdn.example.com/hls/720p/index.m3u8")
                .expect("parse fmp4 vod");
        assert!(playlist.has_endlist);
        assert_eq!(playlist.media_sequence, 10);
        assert_eq!(playlist.total_duration_ms, Some(20_000));
        assert_eq!(playlist.segments.len(), 4);
        assert_eq!(
            playlist.segments[0].map.as_ref().unwrap().uri,
            "https://cdn.example.com/hls/init/header.mp4"
        );
        // Implicit byte-range offsets chained cleanly:
        assert_eq!(
            playlist.segments[0].byte_range,
            Some(HlsByteRange {
                length: 1000,
                offset: 720
            })
        );
        assert_eq!(
            playlist.segments[1].byte_range,
            Some(HlsByteRange {
                length: 1200,
                offset: 1720
            })
        );
        assert_eq!(
            playlist.segments[2].byte_range,
            Some(HlsByteRange {
                length: 1500,
                offset: 2920
            })
        );
        assert_eq!(
            playlist.segments[3].byte_range,
            Some(HlsByteRange {
                length: 1800,
                offset: 5000
            })
        );

        // Request window [6_500, 14_000): overlaps segment 1 [5_000, 10_000) and segment 2 [10_000, 15_000)
        let slice =
            build_windowed_playlist_slice(&playlist, 6_500, 14_000).expect("windowed slice");
        assert_eq!(slice.segment_count, 2);
        assert_eq!(slice.window_origin_ms, 5_000);
        assert_eq!(slice.relative_offset_ms, 1_500);
        assert!(slice.playlist_m3u8.contains(
            "#EXT-X-MAP:URI=\"https://cdn.example.com/hls/init/header.mp4\",BYTERANGE=\"720@0\""
        ));
        assert!(slice
            .playlist_m3u8
            .contains("#EXT-X-KEY:METHOD=AES-128,URI=\"https://cdn.example.com/hls/720p/keys/k1.key\",IV=0x1234"));
        assert!(slice.playlist_m3u8.contains("#EXT-X-MEDIA-SEQUENCE:11"));
        assert!(slice.playlist_m3u8.contains("#EXT-X-BYTERANGE:1200@1720"));
        assert!(slice.playlist_m3u8.contains("#EXT-X-BYTERANGE:1500@2920"));
        assert!(!slice.playlist_m3u8.contains("1000@720"));
        assert!(!slice.playlist_m3u8.contains("1800@5000"));
        assert!(slice.playlist_m3u8.contains("#EXT-X-ENDLIST"));

        assert_eq!(
            build_windowed_playlist(&playlist, 6_500, 14_000).as_deref(),
            Some(slice.playlist_m3u8.as_str())
        );
        assert!(build_windowed_playlist(&playlist, 25_000, 30_000).is_none());
        assert!(build_windowed_playlist(&playlist, 5_000, 5_000).is_none());

        // Live playlist without #EXT-X-ENDLIST -> total_duration_ms MUST be None
        let live = r#"#EXTM3U
#EXT-X-TARGETDURATION:4
#EXT-X-MEDIA-SEQUENCE:100
#EXTINF:4.0,
seg100.ts
#EXTINF:4.0,
seg101.ts
"#;
        let live_pl = parse_media_playlist(live, "https://live.example.com/channel/stream.m3u8")
            .expect("live playlist");
        assert!(!live_pl.has_endlist);
        assert_eq!(live_pl.total_duration_ms, None);
        assert_eq!(live_pl.segments[0].start_ms, 0);
        assert_eq!(live_pl.segments[1].start_ms, 4_000);
    }

    #[test]
    fn malformed_playlists_rejected_cleanly() {
        for bad in [
            "",
            "not a playlist",
            "#EXTM3U\n",
            "#EXTM3U\n#EXTINF:abc,\nseg.ts\n",
            "#EXTM3U\n#EXTINF:-2.0,\nseg.ts\n",
            "#EXTM3U\n#EXTINF:4.0,\n",
            "#EXTM3U\nseg_without_extinf.ts\n",
        ] {
            let res = parse_media_playlist(bad, "https://example.com/bad.m3u8");
            assert!(
                matches!(res, Err(SubError::UnprocessableEntity { .. })),
                "expected UnprocessableEntity for malformed media playlist:\n{bad}\ngot {res:?}"
            );
        }

        for bad_master in [
            "#EXTM3U\n#EXT-X-STREAM-INF:CODECS=\"avc1\"\n720p.m3u8\n",
            "#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=1000000\n",
        ] {
            let res = parse_master_playlist(bad_master, "https://example.com/master.m3u8");
            assert!(
                matches!(res, Err(SubError::UnprocessableEntity { .. })),
                "expected UnprocessableEntity for malformed master playlist:\n{bad_master}\ngot {res:?}"
            );
        }
    }

    #[test]
    fn ffprobe_json_parsing_handles_zero_and_unknown_durations() {
        let zero_dur = r#"{"format":{"format_name":"hls","duration":"0.000000"},"streams":[{"codec_type":"video"},{"codec_type":"audio","duration":"N/A"}]}"#;
        let r1 = parse_ffprobe_json(zero_dur).expect("parse zero dur");
        assert_eq!(r1.duration_ms, None);
        assert!(r1.has_audio);
        assert_eq!(r1.audio_streams, 1);
        assert_eq!(r1.container_format.as_deref(), Some("hls"));

        let no_audio = r#"{"format":{"format_name":"mov,mp4","duration":"12.500"},"streams":[{"codec_type":"video"}]}"#;
        let r2 = parse_ffprobe_json(no_audio).expect("parse no audio");
        assert_eq!(r2.duration_ms, Some(12_500));
        assert!(!r2.has_audio);
        assert_eq!(r2.audio_streams, 0);
    }

    async fn spawn_static_http_server(root_dir: PathBuf) -> (String, tokio::task::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind local test http listener");
        let addr = listener.local_addr().expect("local addr");
        let base_url = format!("http://{addr}");

        let handle = tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else {
                    break;
                };
                let root = root_dir.clone();
                tokio::spawn(async move {
                    let mut req_buf = [0u8; 4096];
                    let Ok(n) = socket.read(&mut req_buf).await else {
                        return;
                    };
                    if n == 0 {
                        return;
                    }
                    let req_text = String::from_utf8_lossy(&req_buf[..n]);
                    let path = req_text
                        .lines()
                        .next()
                        .and_then(|line| line.split_whitespace().nth(1))
                        .unwrap_or("/");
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
                    let file_path = root.join(clean_rel);
                    match tokio::fs::read(&file_path).await {
                        Ok(body) => {
                            let content_type = if clean_rel.ends_with(".m3u8") {
                                "application/vnd.apple.mpegurl"
                            } else if clean_rel.ends_with(".ts") {
                                "video/mp2t"
                            } else {
                                "application/octet-stream"
                            };
                            let header = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                body.len()
                            );
                            let _ = socket.write_all(header.as_bytes()).await;
                            let _ = socket.write_all(&body).await;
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

        (base_url, handle)
    }

    async fn run_test_ffmpeg(config: &AppConfig, args: &[&str]) {
        let mut cmd = tokio::process::Command::new(&config.ffmpeg_exe);
        cmd.args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        #[cfg(windows)]
        {
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        let out = cmd.output().await.expect("run ffmpeg fixture generator");
        assert!(
            out.status.success(),
            "ffmpeg fixture failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[tokio::test]
    async fn real_ffmpeg_probe_extract_no_audio_and_hls_windowed() {
        let temp = TempTestDir::new("ffmpeg_real");
        let config = make_test_config(temp.path());
        config.ensure_directories().expect("ensure dirs");

        // 1. Generate a 3-second synthetic MP4 with 440 Hz tone + color video
        let av_mp4 = temp.path().join("tone_3s.mp4");
        run_test_ffmpeg(
            &config,
            &[
                "-y",
                "-nostdin",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=160x120:d=3",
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
                "-b:a",
                "96k",
                av_mp4.to_str().unwrap(),
            ],
        )
        .await;

        // Deterministic file hashing
        let file_id_sync = compute_file_media_id(&av_mp4).expect("sync file hash");
        let file_id_async = compute_file_media_id_async(&av_mp4)
            .await
            .expect("async file hash");
        assert_eq!(file_id_sync, file_id_async);
        assert_eq!(file_id_sync.len(), 64);

        // Probe MP4
        let probe = probe_media(&config, av_mp4.to_str().unwrap())
            .await
            .expect("probe mp4");
        assert!(probe.has_audio);
        assert_eq!(probe.audio_streams, 1);
        assert!(
            probe
                .duration_ms
                .is_some_and(|d| (2700..=3300).contains(&d)),
            "expected ~3000ms duration, got {:?}",
            probe.duration_ms
        );
        assert!(probe.container_format.is_some());

        // Extract 2.0s window [500ms, 2500ms) -> ~32_000 samples at 16 kHz mono
        let pcm = extract_pcm_window(
            &config,
            &MediaExtractionSource::LocalFile(av_mp4.clone()),
            500,
            2500,
        )
        .await
        .expect("extract 2s window");
        assert!(
            (28_000..=34_000).contains(&pcm.len()),
            "expected ~32000 PCM samples for 2.0s @ 16kHz, got {}",
            pcm.len()
        );
        let rms = (pcm.iter().map(|s| s * s).sum::<f32>() / (pcm.len() as f32)).sqrt();
        assert!(
            rms > 0.01,
            "expected audible sine wave RMS > 0.01, got {rms}"
        );

        // 2. Video-only MP4 (no audio stream) -> NO_AUDIO_STREAM UnprocessableEntity
        let video_only = temp.path().join("silent_video_only.mp4");
        run_test_ffmpeg(
            &config,
            &[
                "-y",
                "-nostdin",
                "-f",
                "lavfi",
                "-i",
                "color=c=blue:s=160x120:d=2",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                video_only.to_str().unwrap(),
            ],
        )
        .await;

        let silent_probe = probe_media(&config, video_only.to_str().unwrap())
            .await
            .expect("probe video-only");
        assert!(!silent_probe.has_audio);
        assert_eq!(silent_probe.audio_streams, 0);

        let no_audio_err = extract_pcm_window(
            &config,
            &MediaExtractionSource::LocalFile(video_only),
            0,
            1500,
        )
        .await;
        assert!(
            matches!(
                no_audio_err,
                Err(SubError::UnprocessableEntity { ref code, .. }) if code == "NO_AUDIO_STREAM"
            ),
            "expected NO_AUDIO_STREAM error, got {no_audio_err:?}"
        );

        // 3. Real HLS .m3u8 + .ts segmented stream served over HTTP -> Master + Windowed Mini-Playlist extraction
        let hls_dir = temp.path().join("hls_serve");
        let hls_variant_dir = hls_dir.join("720p");
        std::fs::create_dir_all(&hls_variant_dir).expect("create hls dir");

        let src_6s = temp.path().join("tone_6s.mp4");
        run_test_ffmpeg(
            &config,
            &[
                "-y",
                "-nostdin",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=160x120:d=6",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=520:sample_rate=44100:duration=6",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-g",
                "30",
                "-c:a",
                "aac",
                "-b:a",
                "96k",
                src_6s.to_str().unwrap(),
            ],
        )
        .await;

        run_test_ffmpeg(
            &config,
            &[
                "-y",
                "-nostdin",
                "-i",
                src_6s.to_str().unwrap(),
                "-c",
                "copy",
                "-hls_time",
                "2",
                "-hls_list_size",
                "0",
                "-hls_segment_filename",
                hls_variant_dir.join("seg_%03d.ts").to_str().unwrap(),
                hls_variant_dir.join("index.m3u8").to_str().unwrap(),
            ],
        )
        .await;

        let master_content = "#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=1200000,CODECS=\"avc1.4d401e,mp4a.40.2\"\n720p/index.m3u8\n";
        std::fs::write(hls_dir.join("master.m3u8"), master_content).expect("write master.m3u8");

        let (base_url, server_handle) = spawn_static_http_server(hls_dir).await;
        let master_url = format!("{base_url}/master.m3u8");

        let hls_pcm = extract_pcm_window(
            &config,
            &MediaExtractionSource::HlsUrl(master_url),
            2000,
            4500,
        )
        .await
        .expect("extract windowed HLS PCM");
        assert!(
            (32_000..=44_000).contains(&hls_pcm.len()),
            "expected ~40000 samples for 2.5s HLS window @ 16kHz, got {}",
            hls_pcm.len()
        );
        let hls_rms = (hls_pcm.iter().map(|s| s * s).sum::<f32>() / (hls_pcm.len() as f32)).sqrt();
        assert!(
            hls_rms > 0.01,
            "expected audible HLS tone RMS > 0.01, got {hls_rms}"
        );

        // Verify RAII temp manifest cleanup left no stale .m3u8 files in tmp_dir
        let remaining_tmp: Vec<_> = std::fs::read_dir(&config.tmp_dir)
            .expect("read tmp_dir")
            .filter_map(|e| e.ok())
            .collect();
        assert!(
            remaining_tmp.is_empty(),
            "expected tmp_dir to be clean after extraction, found {remaining_tmp:?}"
        );

        server_handle.abort();
    }
}
