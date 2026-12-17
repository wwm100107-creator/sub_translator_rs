(() => {
  "use strict";

  if (window.__subTranslatorContentLoaded) {
    return;
  }
  window.__subTranslatorContentLoaded = true;

  const SYNC_THROTTLE_MS = 4000;
  const SEEK_JUMP_THRESHOLD_MS = 5000;
  const BLOB_DIAGNOSTIC =
    "blob: MSE stream without intercepted .m3u8 playlist; play or reload so hook captures manifest";

  let settings = {
    enabled: true,
    language: "ja",
    tier: "local_gguf",
    glossaryId: "default",
    showSourceLine: false,
    fontSizePx: 20
  };

  let activeVideo = null;
  let activeMediaId = null;
  let activeSourceKey = null;
  let registrationInFlight = false;
  let syncInFlight = false;
  let pendingSyncImmediate = false;
  let lastSyncAt = 0;
  let lastSyncPosMs = -1;
  let lastSubKey = "";
  let localHlsUrls = [];
  let primaryLocalHlsUrl = null;

  function isMasterPlaylistUrl(url) {
    return typeof url === "string" && /master|index|playlist/i.test(url);
  }

  function recordLocalHlsUrl(url) {
    if (typeof url !== "string" || !url) {
      return false;
    }
    if (!localHlsUrls.includes(url)) {
      localHlsUrls.push(url);
      if (localHlsUrls.length > 32) {
        localHlsUrls.shift();
      }
    }
    const prevPrimary = primaryLocalHlsUrl;
    if (!primaryLocalHlsUrl || (isMasterPlaylistUrl(url) && !isMasterPlaylistUrl(primaryLocalHlsUrl))) {
      primaryLocalHlsUrl = url;
    }
    return primaryLocalHlsUrl !== prevPrimary;
  }

  let cueMap = new Map();
  let sortedCues = [];

  let streamPort = null;
  let subscribedMediaId = null;

  let overlayHost = null;
  let overlayShadow = null;
  let overlayBox = null;
  let overlayTextVi = null;
  let overlayTextSrc = null;
  let overlayStatus = null;
  let resizeObserver = null;
  let rafId = null;
  let lastStatusText = "";
  let lastStatusIsError = false;

  function isContextValid() {
    try {
      return Boolean(typeof chrome !== "undefined" && chrome.runtime && chrome.runtime.id);
    } catch (_) {
      return false;
    }
  }

  function sendBg(payload) {
    return new Promise((resolve) => {
      if (!isContextValid()) {
        resolve({ ok: false, error: "Extension context invalidated" });
        return;
      }
      try {
        chrome.runtime.sendMessage(payload, (response) => {
          if (chrome.runtime.lastError) {
            resolve({ ok: false, error: chrome.runtime.lastError.message });
            return;
          }
          resolve(response || { ok: false, error: "Empty response" });
        });
      } catch (err) {
        resolve({ ok: false, error: (err && err.message) || "sendMessage failed" });
      }
    });
  }

  function currentSubKey() {
    return `${activeMediaId || ""}|${settings.tier || "local_gguf"}|${settings.language || "ja"}|${settings.glossaryId || "default"}`;
  }

  function clearCues() {
    cueMap.clear();
    sortedCues = [];
    renderSubtitleForCurrentTime();
  }

  function rebuildSortedCues() {
    sortedCues = Array.from(cueMap.values()).sort((a, b) => {
      if (a.start_ms !== b.start_ms) return a.start_ms - b.start_ms;
      return a.end_ms - b.end_ms;
    });
  }

  function upsertCue(cue) {
    if (!cue || typeof cue !== "object" || !cue.id) {
      return;
    }
    if (activeMediaId && cue.media_id && cue.media_id !== activeMediaId) {
      return;
    }
    if (settings.tier && cue.tier && cue.tier !== settings.tier) {
      return;
    }
    // If a finalized cue arrives, drop any superseded partial cue covering the same range
    if (cue.is_partial === false) {
      for (const [existingId, existing] of cueMap.entries()) {
        if (
          existing.is_partial &&
          existing.start_ms < cue.end_ms &&
          cue.start_ms < existing.end_ms
        ) {
          cueMap.delete(existingId);
        }
      }
    }
    cueMap.set(cue.id, cue);
    rebuildSortedCues();
  }

  function setOverlayStatus(text, isError = false) {
    lastStatusText = text || "";
    lastStatusIsError = Boolean(isError);
    if (!overlayStatus) {
      return;
    }
    if (!settings.enabled || !lastStatusText) {
      overlayStatus.classList.remove("visible", "error");
      overlayStatus.textContent = "";
      return;
    }
    overlayStatus.textContent = lastStatusText;
    overlayStatus.classList.add("visible");
    overlayStatus.classList.toggle("error", lastStatusIsError);
  }

  function getOverlayMountRoot() {
    const fs = document.fullscreenElement;
    if (fs && fs instanceof Element && fs.tagName !== "VIDEO") {
      return fs;
    }
    return document.documentElement || document.body;
  }

  function ensureOverlayAttached(video) {
    if (!video) {
      return;
    }
    const mountRoot = getOverlayMountRoot();
    if (!mountRoot) {
      return;
    }
    if (overlayHost && overlayHost.parentElement === mountRoot && overlayShadow) {
      updateOverlayBounds();
      return;
    }

    removeOverlay();

    const host = document.createElement("div");
    host.setAttribute("data-sub-translator-host", "true");
    host.style.position = "fixed";
    host.style.left = "0px";
    host.style.top = "0px";
    host.style.width = "0px";
    host.style.height = "0px";
    host.style.margin = "0";
    host.style.padding = "0";
    host.style.border = "0";
    host.style.pointerEvents = "none";
    host.style.zIndex = "2147483647";
    host.style.overflow = "visible";

    const shadow = host.attachShadow({ mode: "open" });

    const style = document.createElement("style");
    style.textContent = `
      :host {
        all: initial;
        pointer-events: none;
      }
      .sub-stage {
        position: relative;
        width: 100%;
        height: 100%;
        display: flex;
        flex-direction: column;
        justify-content: flex-end;
        align-items: center;
        padding: 0 4% 8.5% 4%;
        box-sizing: border-box;
        pointer-events: none;
        font-family: "Segoe UI", "Noto Sans", system-ui, -apple-system, sans-serif;
      }
      .sub-status {
        position: absolute;
        top: 12px;
        right: 14px;
        display: none;
        padding: 4px 10px;
        border-radius: 999px;
        background: rgba(10, 14, 23, 0.78);
        border: 1px solid rgba(56, 189, 248, 0.45);
        color: #e2e8f0;
        font-size: 12px;
        font-weight: 500;
        line-height: 1.3;
        pointer-events: none;
      }
      .sub-status.visible {
        display: inline-block;
      }
      .sub-status.error {
        border-color: rgba(248, 113, 113, 0.7);
        color: #fecaca;
      }
      .sub-pill {
        display: none;
        max-width: 90%;
        background: rgba(10, 14, 23, 0.86);
        border: 1px solid rgba(148, 163, 184, 0.32);
        border-radius: 10px;
        padding: 8px 16px;
        text-align: center;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.55);
        backdrop-filter: blur(4px);
        pointer-events: none;
      }
      .sub-pill.visible {
        display: inline-block;
      }
      .sub-src {
        display: none;
        color: #cbd5e1;
        font-size: calc(var(--sub-font-size, 20px) * 0.72);
        line-height: 1.3;
        margin-bottom: 4px;
        text-shadow: 0 1px 3px rgba(0, 0, 0, 0.9);
        word-break: break-word;
      }
      .sub-src.visible {
        display: block;
      }
      .sub-vi {
        color: #f8fafc;
        font-size: var(--sub-font-size, 20px);
        font-weight: 600;
        line-height: 1.38;
        letter-spacing: 0.01em;
        text-shadow: 0 2px 4px rgba(0, 0, 0, 0.95);
        word-break: break-word;
      }
    `;

    const stage = document.createElement("div");
    stage.className = "sub-stage";
    stage.id = "sub-translator-stage";

    const statusEl = document.createElement("div");
    statusEl.className = "sub-status";
    statusEl.id = "sub-translator-status";

    const pill = document.createElement("div");
    pill.className = "sub-pill";
    pill.id = "sub-translator-overlay";

    const srcEl = document.createElement("div");
    srcEl.className = "sub-src";
    srcEl.id = "sub-translator-source";

    const viEl = document.createElement("div");
    viEl.className = "sub-vi";
    viEl.id = "sub-translator-text";

    pill.appendChild(srcEl);
    pill.appendChild(viEl);
    stage.appendChild(statusEl);
    stage.appendChild(pill);
    shadow.appendChild(style);
    shadow.appendChild(stage);

    mountRoot.appendChild(host);

    overlayHost = host;
    overlayShadow = shadow;
    overlayBox = pill;
    overlayTextSrc = srcEl;
    overlayTextVi = viEl;
    overlayStatus = statusEl;

    applyOverlaySettings();
    setOverlayStatus(lastStatusText, lastStatusIsError);
    updateOverlayBounds();

    if (typeof ResizeObserver !== "undefined") {
      resizeObserver = new ResizeObserver(() => {
        updateOverlayBounds();
      });
      resizeObserver.observe(video);
      if (video.parentElement) {
        resizeObserver.observe(video.parentElement);
      }
    }
  }

  function removeOverlay() {
    if (resizeObserver) {
      try {
        resizeObserver.disconnect();
      } catch (_) {
        // Ignore
      }
      resizeObserver = null;
    }
    if (overlayHost && overlayHost.parentNode) {
      try {
        overlayHost.parentNode.removeChild(overlayHost);
      } catch (_) {
        // Ignore
      }
    }
    overlayHost = null;
    overlayShadow = null;
    overlayBox = null;
    overlayTextVi = null;
    overlayTextSrc = null;
    overlayStatus = null;
  }

  function applyOverlaySettings() {
    if (!overlayHost) {
      return;
    }
    const fontPx = Math.max(12, Math.min(44, Number(settings.fontSizePx) || 20));
    overlayHost.style.setProperty("--sub-font-size", `${fontPx}px`);
    renderSubtitleForCurrentTime();
  }

  function updateOverlayBounds() {
    if (!overlayHost || !activeVideo || !activeVideo.isConnected) {
      return;
    }
    try {
      const videoRect = activeVideo.getBoundingClientRect();
      const vw = window.innerWidth || document.documentElement.clientWidth || 0;
      const vh = window.innerHeight || document.documentElement.clientHeight || 0;
      if (
        videoRect.width <= 0 ||
        videoRect.height <= 0 ||
        videoRect.bottom <= 0 ||
        videoRect.top >= vh ||
        videoRect.right <= 0 ||
        videoRect.left >= vw
      ) {
        overlayHost.style.display = "none";
        return;
      }
      overlayHost.style.display = "block";
      overlayHost.style.left = `${videoRect.left}px`;
      overlayHost.style.top = `${videoRect.top}px`;
      overlayHost.style.width = `${videoRect.width}px`;
      overlayHost.style.height = `${videoRect.height}px`;
    } catch (_) {
      // Ignore layout measurement errors
    }
  }

  function renderSubtitleForCurrentTime() {
    if (!overlayBox || !overlayTextVi || !overlayTextSrc) {
      return;
    }
    if (!settings.enabled || !activeVideo) {
      overlayBox.classList.remove("visible");
      overlayTextVi.textContent = "";
      overlayTextSrc.textContent = "";
      return;
    }
    const posMs = Math.max(0, Math.round((activeVideo.currentTime || 0) * 1000));
    const matching = [];
    for (let i = 0; i < sortedCues.length; i++) {
      const cue = sortedCues[i];
      if (cue.start_ms <= posMs && posMs <= cue.end_ms) {
        matching.push(cue);
      } else if (cue.start_ms > posMs) {
        break;
      }
    }

    if (matching.length === 0) {
      overlayBox.classList.remove("visible");
      overlayTextVi.textContent = "";
      overlayTextSrc.textContent = "";
      return;
    }

    const viLines = matching.map((c) => c.translated_text).filter(Boolean);
    const srcLines = matching.map((c) => c.source_text).filter(Boolean);

    if (viLines.length === 0) {
      overlayBox.classList.remove("visible");
      return;
    }

    overlayTextVi.textContent = viLines.join("\n");
    if (settings.showSourceLine && srcLines.length > 0) {
      overlayTextSrc.textContent = srcLines.join(" ");
      overlayTextSrc.classList.add("visible");
    } else {
      overlayTextSrc.textContent = "";
      overlayTextSrc.classList.remove("visible");
    }
    overlayBox.classList.add("visible");
    setOverlayStatus("");
  }

  function connectStreamForMedia(mediaId) {
    if (!mediaId || !isContextValid()) {
      return;
    }
    if (streamPort && subscribedMediaId === mediaId) {
      return;
    }
    disconnectStream();
    try {
      const port = chrome.runtime.connect({ name: "sub-stream" });
      streamPort = port;
      subscribedMediaId = mediaId;

      port.onMessage.addListener((msg) => {
        if (!msg || typeof msg !== "object") {
          return;
        }
        if (msg.type === "SCHEDULER_EVENT" && msg.event) {
          const ev = msg.event;
          if (ev.event === "cue_ready" && ev.cue) {
            upsertCue(ev.cue);
            renderSubtitleForCurrentTime();
          }
        }
      });

      port.onDisconnect.addListener(() => {
        if (streamPort === port) {
          streamPort = null;
          subscribedMediaId = null;
        }
      });

      port.postMessage({ action: "subscribe", mediaId });
    } catch (_) {
      streamPort = null;
      subscribedMediaId = null;
    }
  }

  function disconnectStream() {
    if (streamPort) {
      try {
        streamPort.postMessage({ action: "unsubscribe" });
      } catch (_) {
        // Ignore
      }
      try {
        streamPort.disconnect();
      } catch (_) {
        // Ignore
      }
      streamPort = null;
      subscribedMediaId = null;
    }
  }

  function getVideoViewportArea(video) {
    const rect = video.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) {
      return 0;
    }
    const style = window.getComputedStyle(video);
    if (style.display === "none" || style.visibility === "hidden" || style.opacity === "0") {
      return 0;
    }
    const vw = window.innerWidth || document.documentElement.clientWidth || 0;
    const vh = window.innerHeight || document.documentElement.clientHeight || 0;
    const ix = Math.max(0, Math.min(rect.right, vw) - Math.max(rect.left, 0));
    const iy = Math.max(0, Math.min(rect.bottom, vh) - Math.max(rect.top, 0));
    const visibleArea = ix * iy;
    return visibleArea > 0 ? visibleArea : rect.width * rect.height * 0.01;
  }

  function selectActiveVideo() {
    const videos = Array.from(document.querySelectorAll("video"));
    if (videos.length === 0) {
      return null;
    }

    let bestPlaying = null;
    let bestPlayingArea = -1;
    let bestStarting = null;
    let bestStartingArea = -1;
    let bestVisible = null;
    let bestVisibleArea = -1;

    for (const v of videos) {
      const area = getVideoViewportArea(v);
      if (area <= 0) {
        continue;
      }
      const notPaused = !v.paused && !v.ended;
      if (notPaused && v.readyState >= 2 && area > bestPlayingArea) {
        bestPlaying = v;
        bestPlayingArea = area;
      }
      if (notPaused && area > bestStartingArea) {
        bestStarting = v;
        bestStartingArea = area;
      }
      if (area > bestVisibleArea) {
        bestVisible = v;
        bestVisibleArea = area;
      }
    }

    return bestPlaying || bestStarting || bestVisible || videos[0];
  }

  function isHttpUrl(url) {
    return typeof url === "string" && (url.startsWith("http://") || url.startsWith("https://"));
  }

  function isBlobUrl(url) {
    return typeof url === "string" && url.startsWith("blob:");
  }

  async function resolveMediaSource(video) {
    const tabRes = await sendBg({ type: "GET_TAB_STATE" });
    const tabHls =
      tabRes && tabRes.ok && tabRes.data && tabRes.data.primaryHlsUrl
        ? tabRes.data.primaryHlsUrl
        : null;
    const hlsUrl = tabHls || primaryLocalHlsUrl;

    if (hlsUrl) {
      return { kind: "register", source_type: "hls_url", path_or_url: hlsUrl };
    }

    const videoSrc = (video && (video.currentSrc || video.src)) || "";
    if (isHttpUrl(videoSrc)) {
      return { kind: "register", source_type: "http_url", path_or_url: videoSrc };
    }

    if (isBlobUrl(videoSrc)) {
      return { kind: "blob_missing_hls", diagnostic: BLOB_DIAGNOSTIC, src: videoSrc };
    }

    return { kind: "none" };
  }

  async function registerActiveVideo(force = false) {
    if (!activeVideo || registrationInFlight) {
      return Boolean(activeMediaId);
    }
    registrationInFlight = true;
    try {
      const resolved = await resolveMediaSource(activeVideo);
      if (resolved.kind === "none") {
        await sendBg({
          type: "UPDATE_TAB_STATE",
          patch: { videoDetected: true, diagnostic: null }
        });
        return false;
      }

      if (resolved.kind === "blob_missing_hls") {
        await sendBg({
          type: "UPDATE_TAB_STATE",
          patch: {
            videoDetected: true,
            sourceType: "blob",
            sourceUrl: resolved.src,
            diagnostic: resolved.diagnostic
          }
        });
        return false;
      }

      const sourceKey = `${resolved.source_type}|${resolved.path_or_url}`;
      if (!force && activeMediaId && activeSourceKey === sourceKey) {
        return true;
      }

      const httpHeaders = {};
      try {
        if (window.location && /^https?:/i.test(window.location.href || "")) {
          httpHeaders.Referer = window.location.href;
          if (window.location.origin && window.location.origin !== "null") {
            httpHeaders.Origin = window.location.origin;
          }
        }
        if (navigator && navigator.userAgent) {
          httpHeaders["User-Agent"] = navigator.userAgent;
        }
      } catch (_) {
        // Ignore restricted frame access
      }

      const regRes = await sendBg({
        type: "REGISTER_MEDIA",
        source_type: resolved.source_type,
        path_or_url: resolved.path_or_url,
        title: document.title || null,
        http_headers: httpHeaders
      });

      if (regRes && regRes.ok && regRes.data && regRes.data.media_id) {
        const prevMediaId = activeMediaId;
        activeMediaId = regRes.data.media_id;
        activeSourceKey = sourceKey;
        if (prevMediaId !== activeMediaId) {
          clearCues();
        }
        await sendBg({
          type: "UPDATE_TAB_STATE",
          patch: { videoDetected: true, diagnostic: null }
        });
        connectStreamForMedia(activeMediaId);
        return true;
      }

      return false;
    } finally {
      registrationInFlight = false;
    }
  }

  async function syncPlayback(immediate = false) {
    if (!activeVideo || !settings.enabled) {
      return;
    }

    const now = Date.now();
    const posMs = Math.max(0, Math.round((activeVideo.currentTime || 0) * 1000));

    if (!immediate) {
      const jumped =
        lastSyncPosMs >= 0 && Math.abs(posMs - lastSyncPosMs) > SEEK_JUMP_THRESHOLD_MS;
      if (!jumped && now - lastSyncAt < SYNC_THROTTLE_MS) {
        return;
      }
    }

    if (syncInFlight) {
      if (immediate) {
        pendingSyncImmediate = true;
      }
      return;
    }

    syncInFlight = true;
    try {
      const ready = await registerActiveVideo(false);
      if (!ready || !activeMediaId) {
        return;
      }

      const subKey = currentSubKey();
      if (subKey !== lastSubKey) {
        lastSubKey = subKey;
        clearCues();
      }

      lastSyncAt = Date.now();
      lastSyncPosMs = posMs;

      if (sortedCues.length === 0) {
        setOverlayStatus("SubTranslator: đang dịch đoạn này...");
      }

      const syncRes = await sendBg({
        type: "SYNC_SUBTITLES",
        media_id: activeMediaId,
        position_ms: posMs,
        language: settings.language,
        tier: settings.tier,
        glossary_id: settings.glossaryId
      });

      if (syncRes && syncRes.ok && syncRes.data && Array.isArray(syncRes.data.cues)) {
        for (const cue of syncRes.data.cues) {
          upsertCue(cue);
        }
        setOverlayStatus("");
        renderSubtitleForCurrentTime();
      } else if (syncRes && !syncRes.ok && syncRes.error && !String(syncRes.error).includes("superseded")) {
        setOverlayStatus(`SubTranslator: ${String(syncRes.error).slice(0, 64)}`, true);
      }
    } finally {
      syncInFlight = false;
      if (pendingSyncImmediate) {
        pendingSyncImmediate = false;
        syncPlayback(true);
      }
    }
  }

  function startRafLoop() {
    if (rafId !== null) {
      return;
    }
    const tick = () => {
      rafId = null;
      if (!activeVideo || activeVideo.paused || activeVideo.ended) {
        return;
      }
      updateOverlayBounds();
      renderSubtitleForCurrentTime();
      rafId = window.requestAnimationFrame(tick);
    };
    rafId = window.requestAnimationFrame(tick);
  }

  function stopRafLoop() {
    if (rafId !== null) {
      window.cancelAnimationFrame(rafId);
      rafId = null;
    }
  }

  const videoHandlers = {
    play: () => {
      ensureOverlayAttached(activeVideo);
      startRafLoop();
      syncPlayback(true);
    },
    playing: () => {
      ensureOverlayAttached(activeVideo);
      startRafLoop();
      syncPlayback(false);
    },
    pause: () => {
      stopRafLoop();
      renderSubtitleForCurrentTime();
    },
    ended: () => {
      stopRafLoop();
      renderSubtitleForCurrentTime();
    },
    seeked: () => {
      renderSubtitleForCurrentTime();
      syncPlayback(true);
    },
    loadedmetadata: () => {
      ensureOverlayAttached(activeVideo);
      syncPlayback(true);
    },
    emptied: () => {
      activeMediaId = null;
      activeSourceKey = null;
      clearCues();
    },
    timeupdate: () => {
      renderSubtitleForCurrentTime();
      if (activeVideo && !activeVideo.paused) {
        syncPlayback(false);
      }
    }
  };

  function bindVideo(video) {
    if (activeVideo === video) {
      return;
    }
    unbindVideo();
    activeVideo = video;
    if (!video) {
      removeOverlay();
      return;
    }

    for (const [ev, fn] of Object.entries(videoHandlers)) {
      video.addEventListener(ev, fn);
    }

    ensureOverlayAttached(video);
    if (!video.paused && !video.ended) {
      startRafLoop();
    }
    syncPlayback(true);
  }

  function unbindVideo() {
    stopRafLoop();
    if (activeVideo) {
      for (const [ev, fn] of Object.entries(videoHandlers)) {
        activeVideo.removeEventListener(ev, fn);
      }
      activeVideo = null;
    }
  }

  function refreshVideoSelection() {
    const candidate = selectActiveVideo();
    if (candidate !== activeVideo) {
      bindVideo(candidate);
    } else if (activeVideo) {
      ensureOverlayAttached(activeVideo);
      if (!activeMediaId) {
        registerActiveVideo(false).then((ok) => {
          if (ok) syncPlayback(true);
        });
      }
    }
  }

  // Listen to MAIN-world hls_hook.js postMessage
  window.addEventListener("message", (event) => {
    try {
      if (event.source !== window || !event.data || event.data.source !== "sub-translator-hls") {
        return;
      }
      const url = event.data.url;
      if (typeof url !== "string" || !url) {
        return;
      }
      const promoted = recordLocalHlsUrl(url);
      sendBg({ type: "HLS_DETECTED", url }).then(() => {
        if (
          activeVideo &&
          (!activeMediaId || promoted || (activeSourceKey && !activeSourceKey.startsWith("hls_url|")))
        ) {
          registerActiveVideo(true).then((ok) => {
            if (ok) syncPlayback(true);
          });
        }
      });
    } catch (_) {
      // Never leak unhandled exceptions
    }
  });

  // Listen to background messages (settings updates, webRequest HLS backup, force resync)
  if (isContextValid()) {
    chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
      if (!msg || typeof msg !== "object") {
        return false;
      }
      if (msg.type === "SETTINGS_UPDATED" && msg.settings) {
        const prevKey = currentSubKey();
        settings = { ...settings, ...msg.settings };
        applyOverlaySettings();
        if (currentSubKey() !== prevKey) {
          clearCues();
          lastSyncPosMs = -1;
          syncPlayback(true);
        }
        sendResponse({ ok: true });
        return false;
      }
      if (msg.type === "BACKGROUND_HLS_DETECTED" && msg.url) {
        const promoted = recordLocalHlsUrl(msg.url);
        if (
          activeVideo &&
          (!activeMediaId || promoted || (activeSourceKey && !activeSourceKey.startsWith("hls_url|")))
        ) {
          registerActiveVideo(true).then((ok) => {
            if (ok) syncPlayback(true);
          });
        }
        sendResponse({ ok: true });
        return false;
      }
      if (msg.type === "FORCE_RESYNC") {
        registerActiveVideo(true).then(() => syncPlayback(true));
        sendResponse({ ok: true });
        return false;
      }
      return false;
    });
  }

  document.addEventListener("fullscreenchange", () => {
    window.setTimeout(() => {
      if (activeVideo) {
        ensureOverlayAttached(activeVideo);
        updateOverlayBounds();
      }
    }, 60);
  });

  window.addEventListener("scroll", () => updateOverlayBounds(), { passive: true });
  window.addEventListener("resize", () => updateOverlayBounds(), { passive: true });

  let mutationTimer = null;
  const observer = new MutationObserver(() => {
    if (mutationTimer !== null) {
      return;
    }
    mutationTimer = window.setTimeout(() => {
      mutationTimer = null;
      refreshVideoSelection();
    }, 250);
  });

  function onDocumentVideoActivity(ev) {
    try {
      const target = ev && ev.target;
      if (!(target instanceof HTMLVideoElement)) {
        return;
      }
      if (ev.type === "play" || ev.type === "playing") {
        if (target !== activeVideo) {
          refreshVideoSelection();
        }
      } else if (ev.type === "pause" || ev.type === "ended") {
        if (target === activeVideo) {
          refreshVideoSelection();
        }
      }
    } catch (_) {
      // Ignore unexpected event target errors
    }
  }

  document.addEventListener("play", onDocumentVideoActivity, true);
  document.addEventListener("playing", onDocumentVideoActivity, true);
  document.addEventListener("pause", onDocumentVideoActivity, true);
  document.addEventListener("ended", onDocumentVideoActivity, true);

  async function init() {
    const res = await sendBg({ type: "GET_SETTINGS" });
    if (res && res.ok && res.data) {
      settings = { ...settings, ...res.data };
    }
    const target = document.documentElement || document.body;
    if (target) {
      observer.observe(target, {
        childList: true,
        subtree: true,
        attributes: true,
        attributeFilter: ["src"]
      });
    }
    refreshVideoSelection();
    window.setInterval(() => {
      if (!activeVideo || !activeVideo.isConnected) {
        refreshVideoSelection();
      } else {
        const candidate = selectActiveVideo();
        if (candidate && candidate !== activeVideo) {
          bindVideo(candidate);
        } else if (!activeMediaId) {
          registerActiveVideo(false).then((ok) => {
            if (ok) syncPlayback(true);
          });
        }
      }
    }, 2000);
  }

  init().catch(() => {
    // Keep content script completely silent on unexpected init failure
  });
})();
