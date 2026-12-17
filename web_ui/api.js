/**
 * API client and canonical domain constants for sub-server REST + SSE/WS endpoints.
 * Designed for 100% offline execution with strict error normalization.
 */

export const CANONICAL_TIERS = [
  {
    id: "local_gguf",
    label: "Tier 1 · Local Uncensored GGUF",
    configured: true,
    warning: {
      tier: "local_gguf",
      code: "LOCAL_GGUF_PRIVATE_UNCENSORED",
      severity: "info",
      title_vi: "AI GGUF cục bộ không kiểm duyệt (Riêng tư & Giàu ngữ cảnh)",
      message_vi:
        "Chạy hoàn toàn cục bộ bằng mô hình GGUF không kiểm duyệt (uncensored/abliterated), kết hợp bảng thuật ngữ nhân vật/đại từ xưng hô và cửa sổ ngữ cảnh trượt để dịch câu tiếng Việt trọn vẹn, giàu cảm xúc. Dữ liệu không rời khỏi máy của bạn.",
      title_en: "Local Uncensored GGUF AI (Private & Contextual)",
      message_en:
        "Runs privately on your local machine using an uncensored/abliterated GGUF model with your character/pronoun glossary and sliding-window context to produce polished, emotionally faithful Vietnamese subtitles. No dialogue leaves your machine.",
      blocks_selection: false,
    },
  },
  {
    id: "user_llm_api",
    label: "Tier 2 · User LLM API",
    configured: false,
    warning: {
      tier: "user_llm_api",
      code: "USER_LLM_API_CENSORSHIP_RATE_PRIVACY",
      severity: "warning",
      title_vi: "API LLM bên thứ ba: Cảnh báo kiểm duyệt, giới hạn tốc độ & quyền riêng tư",
      message_vi:
        "Cảnh báo khi dùng API LLM bên ngoài: (1) Bộ lọc an toàn / kiểm duyệt của nhà cung cấp có thể từ chối hoặc làm nhạt lời thoại nhạy cảm/kịch tính; (2) Giới hạn tốc độ API (rate limit) hoặc tăng độ trễ có thể làm chậm tiến trình đệm trước; (3) Quyền riêng tư dữ liệu bên ngoài — lời thoại và ngữ cảnh sẽ rời khỏi máy cục bộ để gửi tới máy chủ bên thứ ba.",
      title_en: "User LLM API: Safety Filters, Rate Limits & Data Privacy Warning",
      message_en:
        "Warning for external LLM APIs: (1) Provider safety filters and censorship may refuse or sanitize mature or dramatic dialogue; (2) API rate limits and latency spikes can stall lookahead buffering; (3) External data privacy risk — dialogue and context leave your local machine to the third-party provider.",
      blocks_selection: false,
    },
  },
  {
    id: "traditional_mt",
    label: "Tier 3 · Traditional MT (Google / DeepL)",
    configured: true,
    warning: {
      tier: "traditional_mt",
      code: "TRADITIONAL_MT_LITERAL_SOULLESS",
      severity: "warning",
      title_vi: "Dịch máy truyền thống (Không bị chặn — Dịch sát nghĩa, thiếu cảm xúc)",
      message_vi:
        "Lưu ý: Google Translate / DeepL KHÔNG bị chặn và vẫn luôn có thể chọn dùng, nhưng dịch word-by-word hoặc từng câu rời rạc không có ngữ cảnh nhân vật/mối quan hệ. Phụ đề tiếng Việt có thể dịch sát nghĩa, vô hồn, cứng nhắc, sai đại từ xưng hô hoặc tối nghĩa.",
      title_en: "Traditional MT Fallback (Not Blocked — Literal & Non-Contextual)",
      message_en:
        "Notice: Traditional MT (Google Translate / DeepL) is NOT blocked and remains selectable, but it translates word-by-word or in isolated sentences without character/relationship context. Vietnamese subtitles may be literal, soulless, stiff, use wrong pronouns, or become nonsensical.",
      blocks_selection: false,
    },
  },
];

export function getCanonicalFallbackWarning(tierId) {
  const found = CANONICAL_TIERS.find((t) => t.id === tierId);
  return found ? found.warning : CANONICAL_TIERS[0].warning;
}

export class ApiClientError extends Error {
  constructor(code, message, status = 0, retryable = false) {
    super(message);
    this.name = "ApiClientError";
    this.code = code || "UNKNOWN_ERROR";
    this.status = status;
    this.retryable = Boolean(retryable);
  }
}

async function parseJsonSafe(response) {
  try {
    const text = await response.text();
    if (!text) return null;
    return JSON.parse(text);
  } catch {
    return null;
  }
}

async function requestJson(url, options = {}) {
  let response;
  try {
    response = await fetch(url, {
      ...options,
      headers: {
        ...(options.body instanceof FormData ? {} : { "Content-Type": "application/json" }),
        ...(options.headers || {}),
      },
    });
  } catch (err) {
    throw new ApiClientError(
      "NETWORK_ERROR",
      err && err.message ? err.message : "Failed to connect to local sub-server",
      0,
      true
    );
  }

  const payload = await parseJsonSafe(response);
  if (!response.ok) {
    const errBody = payload && payload.error ? payload.error : null;
    throw new ApiClientError(
      (errBody && errBody.code) || `HTTP_${response.status}`,
      (errBody && errBody.message) || response.statusText || `HTTP error ${response.status}`,
      response.status,
      errBody ? Boolean(errBody.retryable) : response.status >= 500
    );
  }

  return payload;
}

export async function getHealth() {
  return requestJson("/api/v1/health", { method: "GET" });
}

export async function setDevicePreference(preference) {
  return requestJson("/api/v1/device", {
    method: "POST",
    body: JSON.stringify({ preference }),
  });
}

export async function getTiers() {
  return requestJson("/api/v1/tiers", { method: "GET" });
}

export async function registerMedia(req) {
  return requestJson("/api/v1/media/register", {
    method: "POST",
    body: JSON.stringify(req),
  });
}

/**
 * Streams a local file upload with real progress callback via XMLHttpRequest.
 * @param {File} file
 * @param {(pct: number, loaded: number, total: number) => void} onProgress
 * @returns {Promise<object>} MediaInfo
 */
export function uploadMediaFile(file, onProgress) {
  return new Promise((resolve, reject) => {
    if (!file) {
      reject(new ApiClientError("INVALID_FILE", "No file selected", 400, false));
      return;
    }
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/v1/media/upload", true);

    if (xhr.upload && typeof onProgress === "function") {
      xhr.upload.addEventListener("progress", (evt) => {
        if (evt.lengthComputable && evt.total > 0) {
          const pct = Math.min(100, Math.round((evt.loaded / evt.total) * 100));
          onProgress(pct, evt.loaded, evt.total);
        }
      });
    }

    xhr.addEventListener("load", () => {
      let data = null;
      try {
        data = xhr.responseText ? JSON.parse(xhr.responseText) : null;
      } catch {
        data = null;
      }

      if (xhr.status >= 200 && xhr.status < 300 && data) {
        resolve(data);
        return;
      }

      const errBody = data && data.error ? data.error : null;
      reject(
        new ApiClientError(
          (errBody && errBody.code) || `HTTP_${xhr.status}`,
          (errBody && errBody.message) || xhr.statusText || "Upload failed",
          xhr.status,
          errBody ? Boolean(errBody.retryable) : xhr.status >= 500
        )
      );
    });

    xhr.addEventListener("error", () => {
      reject(new ApiClientError("NETWORK_ERROR", "Upload network error", 0, true));
    });

    xhr.addEventListener("abort", () => {
      reject(new ApiClientError("UPLOAD_ABORTED", "Upload cancelled", 0, false));
    });

    const formData = new FormData();
    formData.append("file", file, file.name);
    xhr.send(formData);
  });
}

export async function syncSubtitles(syncRequest) {
  return requestJson("/api/v1/subtitles/sync", {
    method: "POST",
    body: JSON.stringify(syncRequest),
  });
}

export async function startFullMovie(req) {
  return requestJson("/api/v1/subtitles/full-movie/start", {
    method: "POST",
    body: JSON.stringify(req),
  });
}

export async function pauseFullMovie(mediaId) {
  return requestJson("/api/v1/subtitles/full-movie/pause", {
    method: "POST",
    body: JSON.stringify({ media_id: mediaId }),
  });
}

export async function getFullMovieStatus(mediaId) {
  return requestJson(
    `/api/v1/subtitles/full-movie/status?media_id=${encodeURIComponent(mediaId)}`,
    { method: "GET" }
  );
}

export async function querySubtitles({ mediaId, language, fromMs, toMs, tier }) {
  const params = new URLSearchParams();
  if (mediaId) params.set("media_id", mediaId);
  if (language) params.set("language", language);
  if (typeof fromMs === "number") params.set("from_ms", String(Math.max(0, Math.floor(fromMs))));
  if (typeof toMs === "number") params.set("to_ms", String(Math.max(0, Math.floor(toMs))));
  if (tier) params.set("tier", tier);
  return requestJson(`/api/v1/subtitles/query?${params.toString()}`, { method: "GET" });
}

export async function getGlossary(glossaryId) {
  const safeId = encodeURIComponent(glossaryId || "default");
  return requestJson(`/api/v1/glossary/${safeId}`, { method: "GET" });
}

export async function putGlossary(glossaryId, entries) {
  const safeId = encodeURIComponent(glossaryId || "default");
  return requestJson(`/api/v1/glossary/${safeId}`, {
    method: "PUT",
    body: JSON.stringify({ id: glossaryId || "default", entries }),
  });
}

export async function deleteGlossary(glossaryId) {
  const safeId = encodeURIComponent(glossaryId || "default");
  return requestJson(`/api/v1/glossary/${safeId}`, { method: "DELETE" });
}

export async function clearCache(mediaId = null) {
  return requestJson("/api/v1/cache/clear", {
    method: "POST",
    body: JSON.stringify(mediaId ? { media_id: mediaId } : {}),
  });
}

/**
 * Opens a resilient SchedulerEvent subscription using SSE with WebSocket fallback.
 */
export function subscribeSubtitleEvents(mediaId, { onEvent, onStatus, onError }) {
  let closed = false;
  let eventSource = null;
  let ws = null;
  let reconnectTimer = null;
  let sseFailures = 0;

  const emitStatus = (state, detail = "") => {
    if (typeof onStatus === "function") onStatus(state, detail);
  };

  const handleParsed = (raw) => {
    if (!raw) return;
    try {
      const parsed = typeof raw === "string" ? JSON.parse(raw) : raw;
      if (parsed && typeof onEvent === "function") {
        onEvent(parsed);
      }
    } catch {
      // Ignore malformed heartbeat/comment frames cleanly
    }
  };

  const connectWebSocketFallback = () => {
    if (closed || typeof WebSocket === "undefined") return;
    try {
      const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
      const wsUrl = `${proto}//${window.location.host}/api/v1/subtitles/ws?media_id=${encodeURIComponent(mediaId)}`;
      ws = new WebSocket(wsUrl);
      ws.addEventListener("open", () => {
        emitStatus("ws_connected", "WebSocket fallback active");
      });
      ws.addEventListener("message", (evt) => {
        handleParsed(evt.data);
      });
      ws.addEventListener("error", () => {
        emitStatus("disconnected", "Event stream error");
      });
      ws.addEventListener("close", () => {
        if (!closed) {
          emitStatus("reconnecting", "Reconnecting event stream...");
          reconnectTimer = setTimeout(connectSse, 2500);
        }
      });
    } catch (err) {
      if (typeof onError === "function") onError(err);
    }
  };

  const connectSse = () => {
    if (closed) return;
    if (typeof EventSource === "undefined") {
      connectWebSocketFallback();
      return;
    }

    try {
      const sseUrl = `/api/v1/subtitles/events?media_id=${encodeURIComponent(mediaId)}`;
      eventSource = new EventSource(sseUrl);

      eventSource.addEventListener("open", () => {
        sseFailures = 0;
        emitStatus("sse_connected", "Live SSE stream active");
      });

      eventSource.onmessage = (evt) => {
        handleParsed(evt.data);
      };

      const namedEvents = [
        "cue_ready",
        "window_progress",
        "coverage_updated",
        "tier_warning_emitted",
        "job_error",
      ];
      for (const evtName of namedEvents) {
        eventSource.addEventListener(evtName, (evt) => {
          try {
            const data = JSON.parse(evt.data);
            if (data && !data.event) {
              data.event = evtName;
            }
            handleParsed(data);
          } catch {
            // Ignore malformed SSE payload
          }
        });
      }

      eventSource.onerror = () => {
        if (closed) return;
        sseFailures += 1;
        if (eventSource) {
          try {
            eventSource.close();
          } catch {
            // noop
          }
          eventSource = null;
        }
        if (sseFailures <= 1) {
          emitStatus("reconnecting", "SSE interrupted, reconnecting...");
          reconnectTimer = setTimeout(connectSse, 1500);
        } else {
          emitStatus("reconnecting", "SSE unavailable, switching to WebSocket...");
          connectWebSocketFallback();
        }
      };
    } catch (err) {
      if (typeof onError === "function") onError(err);
      connectWebSocketFallback();
    }
  };

  connectSse();

  return {
    sendWsSync(syncRequest) {
      if (ws && ws.readyState === WebSocket.OPEN) {
        try {
          ws.send(JSON.stringify({ type: "sync", ...syncRequest }));
          return true;
        } catch {
          return false;
        }
      }
      return false;
    },
    close() {
      closed = true;
      if (reconnectTimer) {
        clearTimeout(reconnectTimer);
        reconnectTimer = null;
      }
      if (eventSource) {
        try {
          eventSource.close();
        } catch {
          // noop
        }
        eventSource = null;
      }
      if (ws) {
        try {
          ws.close();
        } catch {
          // noop
        }
        ws = null;
      }
    },
  };
}
