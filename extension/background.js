(() => {
  "use strict";

  const DEFAULT_SETTINGS = {
    settingsVersion: 2,
    serverUrl: "http://127.0.0.1:8765",
    enabled: true,
    language: "ja",
    tier: "local_gguf",
    glossaryId: "default",
    showSourceLine: false,
    fontSizePx: 20,
    localGguf: {
      model_id: "",
      model_path: "",
      context_size: 4096,
      system_prompt_override: ""
    },
    userLlmApi: {
      provider: "open_ai",
      model: "gpt-4o-mini",
      api_key: "",
      base_url: ""
    },
    traditionalMt: {
      provider: "google",
      api_key: "",
      base_url: ""
    }
  };

  const CANONICAL_WARNINGS = {
    local_gguf: {
      tier: "local_gguf",
      code: "LOCAL_GGUF_PRIVATE_UNCENSORED",
      severity: "info",
      title_vi: "AI GGUF cục bộ không kiểm duyệt (Riêng tư & Giàu ngữ cảnh)",
      message_vi:
        "Chạy hoàn toàn cục bộ bằng mô hình GGUF không kiểm duyệt (uncensored/abliterated), kết hợp bảng thuật ngữ nhân vật/đại từ xưng hô và cửa sổ ngữ cảnh trượt để dịch câu tiếng Việt trọn vẹn, giàu cảm xúc. Dữ liệu không rời khỏi máy của bạn.",
      title_en: "Local Uncensored GGUF AI (Private & Contextual)",
      message_en:
        "Runs privately on your local machine using an uncensored/abliterated GGUF model with your character/pronoun glossary and sliding-window context to produce polished, emotionally faithful Vietnamese subtitles. No dialogue leaves your machine.",
      blocks_selection: false
    },
    user_llm_api: {
      tier: "user_llm_api",
      code: "USER_LLM_API_CENSORSHIP_RATE_PRIVACY",
      severity: "warning",
      title_vi: "API LLM bên thứ ba: Cảnh báo kiểm duyệt, giới hạn tốc độ & quyền riêng tư",
      message_vi:
        "Cảnh báo khi dùng API LLM bên ngoài: (1) Bộ lọc an toàn / kiểm duyệt của nhà cung cấp có thể từ chối hoặc làm nhạt lời thoại nhạy cảm/kịch tính; (2) Giới hạn tốc độ API (rate limit) hoặc tăng độ trễ có thể làm chậm tiến trình đệm trước; (3) Quyền riêng tư dữ liệu bên ngoài — lời thoại và ngữ cảnh sẽ rời khỏi máy cục bộ để gửi tới máy chủ bên thứ ba.",
      title_en: "User LLM API: Safety Filters, Rate Limits & Data Privacy Warning",
      message_en:
        "Warning for external LLM APIs: (1) Provider safety filters and censorship may refuse or sanitize mature or dramatic dialogue; (2) API rate limits and latency spikes can stall lookahead buffering; (3) External data privacy risk — dialogue and context leave your local machine to the third-party provider.",
      blocks_selection: false
    },
    traditional_mt: {
      tier: "traditional_mt",
      code: "TRADITIONAL_MT_LITERAL_SOULLESS",
      severity: "warning",
      title_vi: "Dịch máy truyền thống (Không bị chặn — Dịch sát nghĩa, thiếu cảm xúc)",
      message_vi:
        "Lưu ý: Google Translate / DeepL KHÔNG bị chặn và vẫn luôn có thể chọn dùng, nhưng dịch word-by-word hoặc từng câu rời rạc không có ngữ cảnh nhân vật/mối quan hệ. Phụ đề tiếng Việt có thể dịch sát nghĩa, vô hồn, cứng nhắc, sai đại từ xưng hô hoặc tối nghĩa.",
      title_en: "Traditional MT Fallback (Not Blocked — Literal & Non-Contextual)",
      message_en:
        "Notice: Traditional MT (Google Translate / DeepL) is NOT blocked and remains selectable, but it translates word-by-word or in isolated sentences without character/relationship context. Vietnamese subtitles may be literal, soulless, stiff, use wrong pronouns, or become nonsensical.",
      blocks_selection: false
    }
  };

  const FALLBACK_TIERS_RESPONSE = {
    tiers: [
      {
        id: "local_gguf",
        label: "Tier 1 — Local Uncensored GGUF",
        configured: true,
        warning: CANONICAL_WARNINGS.local_gguf
      },
      {
        id: "user_llm_api",
        label: "Tier 2 — User LLM API (OpenAI / Anthropic / Gemini)",
        configured: false,
        warning: CANONICAL_WARNINGS.user_llm_api
      },
      {
        id: "traditional_mt",
        label: "Tier 3 — Traditional MT (Google / DeepL)",
        configured: true,
        warning: CANONICAL_WARNINGS.traditional_mt
      }
    ]
  };

  // Per-tab runtime state (backed by chrome.storage.session when available)
  const tabStates = new Map();

  function emptyTabState() {
    return {
      hlsUrls: [],
      primaryHlsUrl: null,
      mediaId: null,
      sourceType: null,
      sourceUrl: null,
      durationMs: null,
      isHls: false,
      positionMs: 0,
      coverage: [],
      diagnostic: null,
      lastError: null,
      videoDetected: false,
      updatedAt: Date.now()
    };
  }

  function getTabState(tabId) {
    if (typeof tabId !== "number" || tabId < 0) {
      return emptyTabState();
    }
    if (!tabStates.has(tabId)) {
      tabStates.set(tabId, emptyTabState());
    }
    return tabStates.get(tabId);
  }

  function persistTabState(tabId) {
    if (typeof tabId !== "number" || tabId < 0) {
      return;
    }
    try {
      if (chrome.storage && chrome.storage.session) {
        const key = `tab_${tabId}`;
        chrome.storage.session.set({ [key]: getTabState(tabId) }).catch(() => {});
      }
    } catch (_) {
      // Ignore if session storage is unavailable
    }
  }

  async function loadTabState(tabId) {
    if (typeof tabId !== "number" || tabId < 0) {
      return emptyTabState();
    }
    if (tabStates.has(tabId)) {
      return tabStates.get(tabId);
    }
    try {
      if (chrome.storage && chrome.storage.session) {
        const key = `tab_${tabId}`;
        const stored = await chrome.storage.session.get(key);
        if (stored && stored[key]) {
          tabStates.set(tabId, stored[key]);
          return stored[key];
        }
      }
    } catch (_) {
      // Ignore storage error
    }
    return getTabState(tabId);
  }

  function normalizeServerUrl(url) {
    const raw = typeof url === "string" && url.trim() ? url.trim() : DEFAULT_SETTINGS.serverUrl;
    try {
      const parsed = new URL(raw);
      if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
        return DEFAULT_SETTINGS.serverUrl;
      }
      return parsed.origin;
    } catch (_) {
      return DEFAULT_SETTINGS.serverUrl;
    }
  }

  async function getSettings() {
    try {
      const stored = await chrome.storage.local.get("subTranslatorSettings");
      const saved = stored && stored.subTranslatorSettings ? stored.subTranslatorSettings : {};
      const migratedShowSource =
        Number(saved.settingsVersion || 1) < 2 ? false : Boolean(saved.showSourceLine);
      return {
        ...DEFAULT_SETTINGS,
        ...saved,
        settingsVersion: 2,
        showSourceLine: migratedShowSource,
        serverUrl: normalizeServerUrl(saved.serverUrl || DEFAULT_SETTINGS.serverUrl),
        localGguf: { ...DEFAULT_SETTINGS.localGguf, ...(saved.localGguf || {}) },
        userLlmApi: { ...DEFAULT_SETTINGS.userLlmApi, ...(saved.userLlmApi || {}) },
        traditionalMt: { ...DEFAULT_SETTINGS.traditionalMt, ...(saved.traditionalMt || {}) }
      };
    } catch (_) {
      return { ...DEFAULT_SETTINGS };
    }
  }

  async function saveSettings(patch) {
    const current = await getSettings();
    const merged = {
      ...current,
      ...patch,
      settingsVersion: 2,
      serverUrl: normalizeServerUrl((patch && patch.serverUrl) || current.serverUrl),
      localGguf: { ...current.localGguf, ...((patch && patch.localGguf) || {}) },
      userLlmApi: { ...current.userLlmApi, ...((patch && patch.userLlmApi) || {}) },
      traditionalMt: { ...current.traditionalMt, ...((patch && patch.traditionalMt) || {}) }
    };
    await chrome.storage.local.set({ subTranslatorSettings: merged });
    broadcastSettingsToTabs(merged);
    return merged;
  }

  function broadcastSettingsToTabs(settings) {
    try {
      chrome.tabs.query({}, (tabs) => {
        if (chrome.runtime.lastError || !Array.isArray(tabs)) {
          return;
        }
        for (const tab of tabs) {
          if (tab && typeof tab.id === "number" && tab.id >= 0) {
            chrome.tabs.sendMessage(tab.id, { type: "SETTINGS_UPDATED", settings }).catch(() => {});
          }
        }
      });
    } catch (_) {
      // Ignore broadcast errors
    }
  }

  function optStr(val) {
    if (typeof val !== "string") {
      return null;
    }
    const t = val.trim();
    return t.length > 0 ? t : null;
  }

  function buildTierConfig(settings) {
    const tier = settings.tier || "local_gguf";
    if (tier === "local_gguf") {
      const cfg = settings.localGguf || {};
      const ctx = Number(cfg.context_size);
      return {
        tier: "local_gguf",
        model_id: optStr(cfg.model_id),
        model_path: optStr(cfg.model_path),
        context_size: Number.isFinite(ctx) && ctx >= 512 ? Math.floor(ctx) : 4096,
        system_prompt_override: optStr(cfg.system_prompt_override)
      };
    }
    if (tier === "user_llm_api") {
      const cfg = settings.userLlmApi || {};
      return {
        tier: "user_llm_api",
        provider: cfg.provider || "open_ai",
        model: (cfg.model && cfg.model.trim()) || "gpt-4o-mini",
        api_key: (cfg.api_key && cfg.api_key.trim()) || "",
        base_url: optStr(cfg.base_url)
      };
    }
    if (tier === "traditional_mt") {
      const cfg = settings.traditionalMt || {};
      return {
        tier: "traditional_mt",
        provider: cfg.provider || "google",
        api_key: optStr(cfg.api_key),
        base_url: optStr(cfg.base_url)
      };
    }
    return null;
  }

  function isM3u8Url(rawUrl) {
    if (!rawUrl || typeof rawUrl !== "string") {
      return false;
    }
    try {
      const parsed = new URL(rawUrl);
      if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
        return false;
      }
      const p = parsed.pathname.toLowerCase();
      return p.endsWith(".m3u8") || p.includes(".m3u8/") || /\.m3u8(\?|#|$)/i.test(parsed.href);
    } catch (_) {
      return false;
    }
  }

  function recordHlsUrl(tabId, url) {
    if (typeof tabId !== "number" || tabId < 0 || !isM3u8Url(url)) {
      return false;
    }
    const state = getTabState(tabId);
    let added = false;
    if (!state.hlsUrls.includes(url)) {
      state.hlsUrls.push(url);
      if (state.hlsUrls.length > 32) {
        state.hlsUrls.shift();
      }
      added = true;
    }
    // Prefer master/index/playlist URL if current primary is absent or non-master
    const isMasterLike = /master|index|playlist/i.test(url);
    const currentIsMasterLike = state.primaryHlsUrl
      ? /master|index|playlist/i.test(state.primaryHlsUrl)
      : false;
    if (!state.primaryHlsUrl || (isMasterLike && !currentIsMasterLike)) {
      state.primaryHlsUrl = url;
    }
    state.updatedAt = Date.now();
    persistTabState(tabId);
    return added;
  }

  async function apiFetch(path, options = {}, timeoutMs = 15000) {
    const settings = await getSettings();
    const base = normalizeServerUrl(settings.serverUrl);
    const url = `${base}${path}`;

    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);

    try {
      const resp = await fetch(url, {
        ...options,
        headers: {
          "Content-Type": "application/json",
          ...(options.headers || {})
        },
        signal: controller.signal
      });
      const text = await resp.text();
      let json = null;
      if (text) {
        try {
          json = JSON.parse(text);
        } catch (_) {
          json = null;
        }
      }
      if (!resp.ok) {
        const msg =
          (json && json.error && json.error.message) ||
          (json && json.message) ||
          text ||
          `HTTP ${resp.status}`;
        return {
          ok: false,
          status: resp.status,
          error: msg,
          errorBody: json
        };
      }
      return { ok: true, status: resp.status, data: json };
    } catch (err) {
      const msg =
        err && err.name === "AbortError"
          ? "Request to local SubTranslator server timed out"
          : (err && err.message) || "Unable to connect to local SubTranslator server";
      return { ok: false, status: 0, error: msg };
    } finally {
      clearTimeout(timer);
    }
  }

  // Backup HLS detector via webRequest + reset on main_frame navigation
  try {
    chrome.webRequest.onBeforeRequest.addListener(
      (details) => {
        if (details.tabId >= 0 && details.type === "main_frame") {
          const fresh = emptyTabState();
          tabStates.set(details.tabId, fresh);
          persistTabState(details.tabId);
        }
      },
      { urls: ["<all_urls>"], types: ["main_frame"] }
    );

    chrome.webRequest.onCompleted.addListener(
      (details) => {
        if (details.tabId >= 0 && isM3u8Url(details.url)) {
          const isNew = recordHlsUrl(details.tabId, details.url);
          if (isNew) {
            chrome.tabs
              .sendMessage(details.tabId, {
                type: "BACKGROUND_HLS_DETECTED",
                url: details.url
              })
              .catch(() => {});
          }
        }
      },
      { urls: ["<all_urls>"] }
    );
  } catch (_) {
    // Ignore if webRequest listener cannot be attached
  }

  chrome.tabs.onRemoved.addListener((tabId) => {
    tabStates.delete(tabId);
    try {
      if (chrome.storage && chrome.storage.session) {
        chrome.storage.session.remove(`tab_${tabId}`).catch(() => {});
      }
    } catch (_) {
      // Ignore
    }
  });

  // SSE / WS stream proxy over chrome.runtime.connect("sub-stream")
  chrome.runtime.onConnect.addListener((port) => {
    if (port.name !== "sub-stream") {
      return;
    }

    let disconnected = false;
    let activeAbort = null;
    let reconnectTimer = null;
    let activeMediaId = null;

    function safePost(msg) {
      if (disconnected) {
        return;
      }
      try {
        port.postMessage(msg);
      } catch (_) {
        disconnected = true;
        cleanup();
      }
    }

    function cleanup() {
      if (reconnectTimer) {
        clearTimeout(reconnectTimer);
        reconnectTimer = null;
      }
      if (activeAbort) {
        try {
          activeAbort.abort();
        } catch (_) {
          // Ignore
        }
        activeAbort = null;
      }
    }

    async function startSseStream(mediaId) {
      cleanup();
      if (disconnected || !mediaId) {
        return;
      }
      activeMediaId = mediaId;
      const settings = await getSettings();
      const base = normalizeServerUrl(settings.serverUrl);
      const url = `${base}/api/v1/subtitles/events?media_id=${encodeURIComponent(mediaId)}`;

      activeAbort = new AbortController();
      try {
        const resp = await fetch(url, {
          method: "GET",
          headers: { Accept: "text/event-stream" },
          signal: activeAbort.signal
        });
        if (!resp.ok || !resp.body) {
          throw new Error(`SSE stream HTTP ${resp.status}`);
        }
        safePost({ type: "STREAM_CONNECTED", mediaId });

        const reader = resp.body.getReader();
        const decoder = new TextDecoder("utf-8");
        let buffer = "";

        while (!disconnected) {
          const { value, done } = await reader.read();
          if (done) {
            break;
          }
          buffer += decoder.decode(value, { stream: true });
          const frames = buffer.split(/\r?\n\r?\n/);
          buffer = frames.pop() || "";

          for (const frame of frames) {
            const lines = frame.split(/\r?\n/);
            const dataLines = [];
            for (const line of lines) {
              if (line.startsWith("data:")) {
                dataLines.push(line.slice(5).trimStart());
              }
            }
            if (dataLines.length === 0) {
              continue;
            }
            const payload = dataLines.join("\n").trim();
            if (!payload) {
              continue;
            }
            try {
              const eventObj = JSON.parse(payload);
              if (
                eventObj &&
                port.sender &&
                port.sender.tab &&
                typeof port.sender.tab.id === "number"
              ) {
                const ts = getTabState(port.sender.tab.id);
                if (ts.mediaId === mediaId) {
                  if (eventObj.event === "coverage_updated" && Array.isArray(eventObj.coverage)) {
                    ts.coverage = eventObj.coverage;
                    ts.lastError = null;
                    ts.updatedAt = Date.now();
                    persistTabState(port.sender.tab.id);
                  } else if (eventObj.event === "cue_ready") {
                    ts.lastError = null;
                    ts.updatedAt = Date.now();
                    persistTabState(port.sender.tab.id);
                  } else if (eventObj.event === "full_movie_progress" && eventObj.status) {
                    ts.fullMovie = eventObj.status;
                    ts.updatedAt = Date.now();
                    persistTabState(port.sender.tab.id);
                  } else if (eventObj.event === "job_error") {
                    ts.lastError = eventObj.message || eventObj.code || "Translation job error";
                    ts.updatedAt = Date.now();
                    persistTabState(port.sender.tab.id);
                  }
                }
              }
              safePost({ type: "SCHEDULER_EVENT", event: eventObj });
            } catch (_) {
              // Ignore non-JSON keepalive/comment frames
            }
          }
        }
      } catch (err) {
        if (!disconnected && (!err || err.name !== "AbortError")) {
          safePost({
            type: "STREAM_DISCONNECTED",
            mediaId,
            error: (err && err.message) || "SSE disconnected"
          });
          reconnectTimer = setTimeout(() => {
            if (!disconnected && activeMediaId === mediaId) {
              startSseStream(mediaId);
            }
          }, 2500);
        }
      }
    }

    port.onMessage.addListener((msg) => {
      if (!msg || typeof msg !== "object") {
        return;
      }
      if (msg.action === "subscribe" && msg.mediaId) {
        startSseStream(msg.mediaId);
      } else if (msg.action === "unsubscribe") {
        activeMediaId = null;
        cleanup();
      }
    });

    port.onDisconnect.addListener(() => {
      disconnected = true;
      activeMediaId = null;
      cleanup();
    });
  });

  async function handleMessage(msg, sender) {
    const tabId = sender && sender.tab && typeof sender.tab.id === "number" ? sender.tab.id : msg.tabId;

    switch (msg && msg.type) {
      case "GET_SETTINGS": {
        const settings = await getSettings();
        return { ok: true, data: settings };
      }

      case "SAVE_SETTINGS": {
        const settings = await saveSettings(msg.settings || {});
        return { ok: true, data: settings };
      }

      case "HLS_DETECTED": {
        if (typeof tabId === "number" && tabId >= 0 && msg.url) {
          recordHlsUrl(tabId, msg.url);
        }
        return { ok: true, data: await loadTabState(tabId) };
      }

      case "GET_TAB_STATE": {
        const targetTabId = typeof msg.tabId === "number" ? msg.tabId : tabId;
        const state = await loadTabState(targetTabId);
        return { ok: true, data: state };
      }

      case "UPDATE_TAB_STATE": {
        if (typeof tabId === "number" && tabId >= 0 && msg.patch && typeof msg.patch === "object") {
          const state = await loadTabState(tabId);
          Object.assign(state, msg.patch, { updatedAt: Date.now() });
          tabStates.set(tabId, state);
          persistTabState(tabId);
          return { ok: true, data: state };
        }
        return { ok: true, data: emptyTabState() };
      }

      case "GET_HEALTH": {
        return await apiFetch("/api/v1/health", { method: "GET" }, 5000);
      }

      case "SET_DEVICE": {
        return await apiFetch(
          "/api/v1/device",
          {
            method: "POST",
            body: JSON.stringify({ preference: msg.preference || "auto" })
          },
          8000
        );
      }

      case "GET_TIERS": {
        const res = await apiFetch("/api/v1/tiers", { method: "GET" }, 5000);
        if (res.ok && res.data && Array.isArray(res.data.tiers)) {
          return { ok: true, data: res.data, offlineFallback: false };
        }
        return { ok: true, data: FALLBACK_TIERS_RESPONSE, offlineFallback: true, serverError: res.error };
      }

      case "REGISTER_MEDIA": {
        const payload = {
          source_type: msg.source_type,
          path_or_url: msg.path_or_url,
          title: msg.title || null,
          http_headers: msg.http_headers && typeof msg.http_headers === "object" ? msg.http_headers : {}
        };
        const res = await apiFetch(
          "/api/v1/media/register",
          {
            method: "POST",
            body: JSON.stringify(payload)
          },
          15000
        );
        if (res.ok && res.data && typeof tabId === "number" && tabId >= 0) {
          const state = await loadTabState(tabId);
          state.mediaId = res.data.media_id;
          state.durationMs = res.data.duration_ms ?? null;
          state.isHls = Boolean(res.data.is_hls);
          state.sourceType = msg.source_type;
          state.sourceUrl = msg.path_or_url;
          state.diagnostic = null;
          state.lastError = null;
          state.updatedAt = Date.now();
          tabStates.set(tabId, state);
          persistTabState(tabId);
        } else if (!res.ok && typeof tabId === "number" && tabId >= 0) {
          const state = await loadTabState(tabId);
          state.lastError = res.error;
          persistTabState(tabId);
        }
        return res;
      }

      case "SYNC_SUBTITLES": {
        const settings = await getSettings();
        const body = {
          media_id: msg.media_id,
          position_ms: Math.max(0, Math.floor(Number(msg.position_ms) || 0)),
          language: msg.language || settings.language || "ja",
          tier: msg.tier || settings.tier || "local_gguf",
          glossary_id: msg.glossary_id !== undefined ? msg.glossary_id : settings.glossaryId || "default",
          tier_config: msg.tier_config !== undefined ? msg.tier_config : buildTierConfig(settings)
        };
        const res = await apiFetch(
          "/api/v1/subtitles/sync",
          {
            method: "POST",
            body: JSON.stringify(body)
          },
          60000
        );
        if (res.ok && res.data && typeof tabId === "number" && tabId >= 0) {
          const state = await loadTabState(tabId);
          state.mediaId = res.data.media_id;
          state.positionMs = res.data.position_ms;
          state.durationMs = res.data.duration_ms ?? state.durationMs;
          state.coverage = Array.isArray(res.data.coverage) ? res.data.coverage : state.coverage;
          state.lastError = null;
          state.updatedAt = Date.now();
          tabStates.set(tabId, state);
          persistTabState(tabId);
        } else if (!res.ok && typeof tabId === "number" && tabId >= 0) {
          const state = await loadTabState(tabId);
          state.lastError = res.error;
          persistTabState(tabId);
        }
        return res;
      }

      case "FULL_MOVIE_START": {
        const settings = await getSettings();
        const body = {
          media_id: msg.media_id,
          language: msg.language || settings.language || "ja",
          tier: msg.tier || settings.tier || "local_gguf",
          glossary_id: msg.glossary_id !== undefined ? msg.glossary_id : settings.glossaryId || "default",
          tier_config: msg.tier_config !== undefined ? msg.tier_config : buildTierConfig(settings)
        };
        const res = await apiFetch(
          "/api/v1/subtitles/full-movie/start",
          {
            method: "POST",
            body: JSON.stringify(body)
          },
          20000
        );
        if (res.ok && res.data && typeof tabId === "number" && tabId >= 0) {
          const state = await loadTabState(tabId);
          state.fullMovie = res.data;
          state.lastError = null;
          state.updatedAt = Date.now();
          tabStates.set(tabId, state);
          persistTabState(tabId);
        }
        return res;
      }

      case "FULL_MOVIE_PAUSE": {
        const res = await apiFetch(
          "/api/v1/subtitles/full-movie/pause",
          {
            method: "POST",
            body: JSON.stringify({ media_id: msg.media_id })
          },
          10000
        );
        if (res.ok && res.data && typeof tabId === "number" && tabId >= 0) {
          const state = await loadTabState(tabId);
          state.fullMovie = res.data;
          state.updatedAt = Date.now();
          tabStates.set(tabId, state);
          persistTabState(tabId);
        }
        return res;
      }

      case "FULL_MOVIE_STATUS": {
        const mediaId = msg.media_id;
        if (!mediaId) {
          return { ok: false, error: "Missing media_id" };
        }
        const res = await apiFetch(
          `/api/v1/subtitles/full-movie/status?media_id=${encodeURIComponent(mediaId)}`,
          { method: "GET" },
          8000
        );
        if (res.ok && res.data && typeof tabId === "number" && tabId >= 0) {
          const state = await loadTabState(tabId);
          state.fullMovie = res.data;
          state.updatedAt = Date.now();
          tabStates.set(tabId, state);
          persistTabState(tabId);
        }
        return res;
      }

      case "QUERY_SUBTITLES": {
        const params = new URLSearchParams();
        if (msg.media_id) params.set("media_id", msg.media_id);
        if (msg.language) params.set("language", msg.language);
        if (msg.from_ms !== undefined && msg.from_ms !== null) params.set("from_ms", String(msg.from_ms));
        if (msg.to_ms !== undefined && msg.to_ms !== null) params.set("to_ms", String(msg.to_ms));
        if (msg.tier) params.set("tier", msg.tier);
        return await apiFetch(`/api/v1/subtitles/query?${params.toString()}`, { method: "GET" }, 10000);
      }

      case "GET_GLOSSARY": {
        const id = encodeURIComponent(msg.id || "default");
        return await apiFetch(`/api/v1/glossary/${id}`, { method: "GET" }, 10000);
      }

      case "PUT_GLOSSARY": {
        const id = encodeURIComponent(msg.id || "default");
        return await apiFetch(
          `/api/v1/glossary/${id}`,
          {
            method: "PUT",
            body: JSON.stringify({
              id: msg.id || "default",
              entries: Array.isArray(msg.entries) ? msg.entries : []
            })
          },
          10000
        );
      }

      case "DELETE_GLOSSARY": {
        const id = encodeURIComponent(msg.id || "default");
        return await apiFetch(`/api/v1/glossary/${id}`, { method: "DELETE" }, 10000);
      }

      case "CLEAR_CACHE": {
        return await apiFetch(
          "/api/v1/cache/clear",
          {
            method: "POST",
            body: JSON.stringify({ media_id: msg.media_id || null })
          },
          10000
        );
      }

      case "FORCE_RESYNC_TAB": {
        if (typeof msg.tabId === "number" && msg.tabId >= 0) {
          await chrome.tabs.sendMessage(msg.tabId, { type: "FORCE_RESYNC" }).catch(() => {});
          return { ok: true };
        }
        return { ok: false, error: "Invalid tabId" };
      }

      default:
        return { ok: false, error: `Unknown message type: ${msg && msg.type}` };
    }
  }

  chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
    Promise.resolve()
      .then(() => handleMessage(msg, sender))
      .then((res) => {
        try {
          sendResponse(res);
        } catch (_) {
          // Ignore closed channel
        }
      })
      .catch((err) => {
        try {
          sendResponse({
            ok: false,
            error: (err && err.message) || "Unexpected service worker error"
          });
        } catch (_) {
          // Ignore closed channel
        }
      });
    return true;
  });
})();
