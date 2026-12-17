import {
  CANONICAL_TIERS,
  clearCache,
  getCanonicalFallbackWarning,
  getFullMovieStatus,
  getHealth,
  getTiers,
  pauseFullMovie,
  querySubtitles,
  registerMedia,
  setDevicePreference,
  startFullMovie,
  subscribeSubtitleEvents,
  syncSubtitles,
  uploadMediaFile,
} from "./api.js";
import { GlossaryController } from "./glossary.js";
import { SubtitleOverlay } from "./overlay.js";

const HOT_WINDOW_MS = 20_000;
const LOOKAHEAD_TARGET_MS = 180_000;
const SYNC_INTERVAL_MS = 2_000;
const STORAGE_KEY = "sub_translator_studio_prefs_v1";

function $(id) {
  return document.getElementById(id);
}

function formatTimeMs(ms) {
  const safe = Math.max(0, Math.floor(Number(ms) || 0));
  const totalSec = Math.floor(safe / 1000);
  const hrs = Math.floor(totalSec / 3600);
  const mins = Math.floor((totalSec % 3600) / 60);
  const secs = totalSec % 60;
  const tenths = Math.floor((safe % 1000) / 100);
  const pad = (n) => String(n).padStart(2, "0");
  if (hrs > 0) {
    return `${hrs}:${pad(mins)}:${pad(secs)}.${tenths}`;
  }
  return `${pad(mins)}:${pad(secs)}.${tenths}`;
}

function formatBytes(bytes) {
  const val = Number(bytes) || 0;
  if (val < 1024) return `${val} B`;
  if (val < 1024 * 1024) return `${(val / 1024).toFixed(1)} KB`;
  if (val < 1024 * 1024 * 1024) return `${(val / (1024 * 1024)).toFixed(1)} MB`;
  return `${(val / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

function mergeRanges(ranges) {
  if (!Array.isArray(ranges) || ranges.length === 0) return [];
  const clean = ranges
    .filter((r) => r && typeof r.start_ms === "number" && typeof r.end_ms === "number" && r.end_ms > r.start_ms)
    .map((r) => ({ start_ms: Math.max(0, Math.floor(r.start_ms)), end_ms: Math.floor(r.end_ms) }))
    .sort((a, b) => a.start_ms - b.start_ms || a.end_ms - b.end_ms);
  if (clean.length === 0) return [];

  const merged = [clean[0]];
  for (let i = 1; i < clean.length; i += 1) {
    const next = clean[i];
    const last = merged[merged.length - 1];
    if (next.start_ms <= last.end_ms) {
      last.end_ms = Math.max(last.end_ms, next.end_ms);
    } else {
      merged.push(next);
    }
  }
  return merged;
}

function computeWindowCoveredMs(coverage, winStartMs, winEndMs) {
  if (winEndMs <= winStartMs || !Array.isArray(coverage) || coverage.length === 0) return 0;
  const merged = mergeRanges(coverage);
  let total = 0;
  for (const r of merged) {
    const overlapStart = Math.max(winStartMs, r.start_ms);
    const overlapEnd = Math.min(winEndMs, r.end_ms);
    if (overlapEnd > overlapStart) {
      total += overlapEnd - overlapStart;
    }
  }
  return total;
}

function readStoredPrefs() {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    return raw ? JSON.parse(raw) : {};
  } catch {
    return {};
  }
}

function writeStoredPrefs(prefs) {
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(prefs));
  } catch {
    // Ignore storage quota/private-mode errors
  }
}

class StudioApp {
  constructor() {
    this.storedPrefs = readStoredPrefs();
    this.tiers = CANONICAL_TIERS.map((t) => ({ ...t }));
    this.selectedTier = this.storedPrefs.selectedTier || "local_gguf";
    if (!["local_gguf", "user_llm_api", "traditional_mt"].includes(this.selectedTier)) {
      this.selectedTier = "local_gguf";
    }

    this.language = this.storedPrefs.language || "ja";
    this.mediaInfo = null;
    this.fullMovieStatus = null;
    this.durationMs = null;
    this.cueMap = new Map();
    this.sortedCues = [];
    this.coverage = [];
    this.activeCueId = null;

    this.lastSyncSentAt = 0;
    this.lastSyncedPosMs = -1;
    this.syncInFlight = false;
    this.pendingSyncForce = false;

    this.subscription = null;
    this.healthTimer = null;
    this.playbackTickTimer = null;
    this.lastBufferViewRange = { startMs: 0, endMs: LOOKAHEAD_TARGET_MS };

    this.overlay = new SubtitleOverlay({
      container: $("subtitleOverlay"),
      primaryEl: $("subtitlePrimary"),
      sourceEl: $("subtitleSource"),
      badgeEl: $("subtitlePartialBadge"),
    });

    this.glossary = new GlossaryController({
      glossaryIdInput: $("glossaryIdInput"),
      listEl: $("glossaryList"),
      speakerInput: $("glossarySpeakerInput"),
      sourceTermInput: $("glossarySourceInput"),
      targetTermInput: $("glossaryTargetInput"),
      noteInput: $("glossaryNoteInput"),
      addBtn: $("glossaryAddBtn"),
      loadBtn: $("glossaryLoadBtn"),
      saveBtn: $("glossarySaveBtn"),
      deleteBtn: $("glossaryDeleteBtn"),
      statusEl: $("glossaryStatus"),
      onGlossaryChanged: () => {
        if (this.mediaInfo) {
          this.cueMap.clear();
          this.sortedCues = [];
          this.coverage = [];
          this.renderCueList();
          this.renderBufferBar();
          this.triggerSync(true);
        }
      },
    });
  }

  async init() {
    this.restoreFormInputs();
    this.bindUiEvents();
    this.renderTiers();
    this.renderTierWarning(this.getTierWarning(this.selectedTier));
    this.renderTierConfigVisibility();
    this.renderBufferBar();
    this.renderCueList();

    await Promise.allSettled([
      this.refreshHealth(),
      this.refreshTiers(),
      this.glossary.load(this.storedPrefs.glossaryId || "default"),
    ]);

    this.healthTimer = window.setInterval(() => {
      this.refreshHealth();
    }, 15_000);
  }

  restoreFormInputs() {
    const langSelect = $("languageSelect");
    if (langSelect) {
      langSelect.value = this.language;
    }

    const fontSelect = $("overlayFontSelect");
    if (fontSelect) {
      const size = this.storedPrefs.fontSize || "md";
      fontSelect.value = size;
      this.overlay.setFontSize(size);
    }

    const showSourceToggle = $("overlaySourceToggle");
    if (showSourceToggle) {
      const showSrc = Boolean(this.storedPrefs.showSource);
      showSourceToggle.checked = showSrc;
      this.overlay.setShowSource(showSrc);
    }

    const overlayEnableToggle = $("overlayEnabledToggle");
    if (overlayEnableToggle) {
      const enabled = this.storedPrefs.overlayEnabled !== false;
      overlayEnableToggle.checked = enabled;
      this.overlay.setEnabled(enabled);
    }

    const cfg = this.storedPrefs.tierConfigs || {};
    if (cfg.local_gguf) {
      if ($("ggufModelIdInput")) $("ggufModelIdInput").value = cfg.local_gguf.model_id || "";
      if ($("ggufModelPathInput")) $("ggufModelPathInput").value = cfg.local_gguf.model_path || "";
      if ($("ggufContextInput") && cfg.local_gguf.context_size) {
        $("ggufContextInput").value = String(cfg.local_gguf.context_size);
      }
      if ($("ggufPromptInput")) {
        $("ggufPromptInput").value = cfg.local_gguf.system_prompt_override || "";
      }
    }
    if (cfg.user_llm_api) {
      if ($("llmProviderSelect") && cfg.user_llm_api.provider) {
        $("llmProviderSelect").value = cfg.user_llm_api.provider;
      }
      if ($("llmModelInput")) $("llmModelInput").value = cfg.user_llm_api.model || "";
      if ($("llmApiKeyInput")) $("llmApiKeyInput").value = cfg.user_llm_api.api_key || "";
      if ($("llmBaseUrlInput")) $("llmBaseUrlInput").value = cfg.user_llm_api.base_url || "";
    }
    if (cfg.traditional_mt) {
      if ($("mtProviderSelect") && cfg.traditional_mt.provider) {
        $("mtProviderSelect").value = cfg.traditional_mt.provider;
      }
      if ($("mtApiKeyInput")) $("mtApiKeyInput").value = cfg.traditional_mt.api_key || "";
      if ($("mtBaseUrlInput")) $("mtBaseUrlInput").value = cfg.traditional_mt.base_url || "";
    }
  }

  savePrefs() {
    writeStoredPrefs({
      selectedTier: this.selectedTier,
      language: this.language,
      fontSize: this.overlay.fontSize,
      showSource: this.overlay.showSource,
      overlayEnabled: this.overlay.enabled,
      glossaryId: this.glossary.getGlossaryId(),
      tierConfigs: {
        local_gguf: {
          model_id: $("ggufModelIdInput") ? $("ggufModelIdInput").value.trim() : "",
          model_path: $("ggufModelPathInput") ? $("ggufModelPathInput").value.trim() : "",
          context_size: $("ggufContextInput") ? Number($("ggufContextInput").value) || 4096 : 4096,
          system_prompt_override: $("ggufPromptInput") ? $("ggufPromptInput").value.trim() : "",
        },
        user_llm_api: {
          provider: $("llmProviderSelect") ? $("llmProviderSelect").value : "open_ai",
          model: $("llmModelInput") ? $("llmModelInput").value.trim() : "",
          api_key: $("llmApiKeyInput") ? $("llmApiKeyInput").value : "",
          base_url: $("llmBaseUrlInput") ? $("llmBaseUrlInput").value.trim() : "",
        },
        traditional_mt: {
          provider: $("mtProviderSelect") ? $("mtProviderSelect").value : "google",
          api_key: $("mtApiKeyInput") ? $("mtApiKeyInput").value : "",
          base_url: $("mtBaseUrlInput") ? $("mtBaseUrlInput").value.trim() : "",
        },
      },
    });
  }

  bindUiEvents() {
    // Prevent browser from navigating away on accidental file drop anywhere in window
    window.addEventListener("dragover", (evt) => evt.preventDefault());
    window.addEventListener("drop", (evt) => evt.preventDefault());

    const dropzone = $("dropzone");
    const stage = $("videoStage");
    const fileInput = $("fileInput");
    const openFileBtn = $("openFileBtn");
    const switchFileBtn = $("switchFileBtn");

    const openPicker = () => {
      if (fileInput) fileInput.click();
    };

    if (openFileBtn) openFileBtn.addEventListener("click", openPicker);
    if (switchFileBtn) switchFileBtn.addEventListener("click", openPicker);

    if (dropzone) {
      dropzone.addEventListener("click", (evt) => {
        if (evt.target && evt.target.closest("button, input")) return;
        openPicker();
      });
      dropzone.addEventListener("keydown", (evt) => {
        if (evt.key === "Enter" || evt.key === " ") {
          evt.preventDefault();
          openPicker();
        }
      });
    }

    if (stage) {
      stage.addEventListener("dragenter", (evt) => {
        evt.preventDefault();
        stage.classList.add("is-dragover");
      });
      stage.addEventListener("dragover", (evt) => {
        evt.preventDefault();
        stage.classList.add("is-dragover");
      });
      stage.addEventListener("dragleave", (evt) => {
        if (!stage.contains(evt.relatedTarget)) {
          stage.classList.remove("is-dragover");
        }
      });
      stage.addEventListener("drop", (evt) => {
        evt.preventDefault();
        evt.stopPropagation();
        stage.classList.remove("is-dragover");
        const files = evt.dataTransfer && evt.dataTransfer.files;
        if (files && files.length > 0) {
          this.handleSelectedFile(files[0]);
        }
      });
    }

    if (fileInput) {
      fileInput.addEventListener("change", () => {
        const files = fileInput.files;
        if (files && files.length > 0) {
          this.handleSelectedFile(files[0]);
        }
        fileInput.value = "";
      });
    }

    const loadUrlBtn = $("loadUrlBtn");
    const mediaUrlInput = $("mediaUrlInput");
    if (loadUrlBtn) {
      loadUrlBtn.addEventListener("click", () => {
        this.handleRegisterUrlOrPath();
      });
    }
    if (mediaUrlInput) {
      mediaUrlInput.addEventListener("keydown", (evt) => {
        if (evt.key === "Enter") {
          evt.preventDefault();
          this.handleRegisterUrlOrPath();
        }
      });
    }

    // Video player events
    const video = $("videoPlayer");
    if (video) {
      video.addEventListener("play", () => {
        this.startPlaybackTick();
        this.triggerSync(true);
      });
      video.addEventListener("pause", () => {
        this.stopPlaybackTick();
        this.renderActiveOverlay();
      });
      video.addEventListener("ended", () => {
        this.stopPlaybackTick();
      });
      video.addEventListener("seeked", () => {
        this.renderActiveOverlay();
        this.renderBufferBar();
        this.triggerSync(true);
      });
      video.addEventListener("ratechange", () => {
        this.triggerSync(true);
      });
      video.addEventListener("timeupdate", () => {
        this.renderActiveOverlay();
        this.renderBufferBar();
        this.maybePeriodicSync();
      });
      video.addEventListener("loadedmetadata", () => {
        if (Number.isFinite(video.duration) && video.duration > 0) {
          this.durationMs = Math.round(video.duration * 1000);
          this.renderBufferBar();
        }
      });
      video.addEventListener("error", () => {
        const mediaErr = video.error;
        const msg =
          mediaErr && mediaErr.message
            ? mediaErr.message
            : this.mediaInfo && this.mediaInfo.is_hls
            ? "Chromium native <video> cannot decode HLS .m3u8 without MSE/extension, but server-side HLS sync & lookahead buffering remain active."
            : "Video playback error in browser element.";
        this.showNotice("warn", "MEDIA_PLAYBACK_NOTICE", msg);
      });
    }

    // Overlay controls
    const fontSelect = $("overlayFontSelect");
    if (fontSelect) {
      fontSelect.addEventListener("change", () => {
        this.overlay.setFontSize(fontSelect.value);
        this.savePrefs();
      });
    }

    const sourceToggle = $("overlaySourceToggle");
    if (sourceToggle) {
      sourceToggle.addEventListener("change", () => {
        this.overlay.setShowSource(sourceToggle.checked);
        this.renderActiveOverlay();
        this.savePrefs();
      });
    }

    const enabledToggle = $("overlayEnabledToggle");
    if (enabledToggle) {
      enabledToggle.addEventListener("change", () => {
        this.overlay.setEnabled(enabledToggle.checked);
        this.renderActiveOverlay();
        this.savePrefs();
      });
    }

    const fullscreenBtn = $("stageFullscreenBtn");
    if (fullscreenBtn && stage) {
      fullscreenBtn.addEventListener("click", () => {
        try {
          if (document.fullscreenElement) {
            document.exitFullscreen().catch(() => {});
          } else if (stage.requestFullscreen) {
            stage.requestFullscreen().catch(() => {});
          }
        } catch {
          // Ignore fullscreen API rejections
        }
      });
    }

    const fullMovieBtn = $("fullMovieToggleBtn");
    if (fullMovieBtn) {
      fullMovieBtn.addEventListener("click", () => this.toggleFullMovie());
    }

    // Language selector
    const langSelect = $("languageSelect");
    if (langSelect) {
      langSelect.addEventListener("change", () => {
        this.language = langSelect.value || "ja";
        this.savePrefs();
        if (this.mediaInfo) {
          this.cueMap.clear();
          this.sortedCues = [];
          this.coverage = [];
          this.renderCueList();
          this.renderBufferBar();
          this.triggerSync(true);
        }
      });
    }

    // Device switcher
    const deviceSelect = $("devicePreferenceSelect");
    if (deviceSelect) {
      deviceSelect.addEventListener("change", async () => {
        const pref = deviceSelect.value;
        try {
          const status = await setDevicePreference(pref);
          this.renderDeviceStatus(status, null);
          this.logDiag(`Device preference updated to "${pref}" (active: ${status.active_device}).`);
        } catch (err) {
          this.showNotice("error", err.code || "DEVICE_SWITCH_FAILED", err.message);
          await this.refreshHealth();
        }
      });
    }

    // Tier config inputs + Apply button
    const applyTierConfigBtn = $("applyTierConfigBtn");
    if (applyTierConfigBtn) {
      applyTierConfigBtn.addEventListener("click", () => {
        this.savePrefs();
        this.showNotice("info", "TIER_CONFIG_SAVED", "Translation tier configuration applied.");
        if (this.mediaInfo) {
          this.cueMap.clear();
          this.sortedCues = [];
          this.coverage = [];
          this.renderCueList();
          this.renderBufferBar();
          this.triggerSync(true);
        }
      });
    }

    const clearCacheBtn = $("clearCacheBtn");
    if (clearCacheBtn) {
      clearCacheBtn.addEventListener("click", async () => {
        try {
          await clearCache(this.mediaInfo ? this.mediaInfo.media_id : null);
          this.cueMap.clear();
          this.sortedCues = [];
          this.coverage = [];
          this.overlay.clear();
          this.renderCueList();
          this.renderBufferBar();
          this.showNotice("info", "CACHE_CLEARED", "Subtitle cache cleared.");
          if (this.mediaInfo) {
            this.triggerSync(true);
          }
        } catch (err) {
          this.showNotice("error", err.code || "CACHE_CLEAR_FAILED", err.message);
        }
      });
    }

    // Buffer bar click-to-seek
    const bufferTrack = $("bufferTrack");
    if (bufferTrack) {
      bufferTrack.addEventListener("click", (evt) => {
        if (!video || !this.mediaInfo) return;
        const rect = bufferTrack.getBoundingClientRect();
        if (rect.width <= 0) return;
        const ratio = Math.min(1, Math.max(0, (evt.clientX - rect.left) / rect.width));
        const { startMs, endMs } = this.lastBufferViewRange;
        const targetMs = Math.round(startMs + ratio * (endMs - startMs));
        if (Number.isFinite(targetMs) && targetMs >= 0) {
          try {
            video.currentTime = targetMs / 1000;
          } catch {
            // Ignore if media not seekable yet
          }
        }
      });
    }

    // Sidebar tabs
    const tabBtns = document.querySelectorAll("[data-tab-target]");
    tabBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const targetId = btn.dataset.tabTarget;
        tabBtns.forEach((b) => b.classList.toggle("is-active", b === btn));
        document.querySelectorAll("[data-tab-panel]").forEach((panel) => {
          panel.classList.toggle("is-active", panel.dataset.tabPanel === targetId);
        });
      });
    });
  }

  startPlaybackTick() {
    if (this.playbackTickTimer) return;
    this.playbackTickTimer = window.setInterval(() => {
      this.renderActiveOverlay();
    }, 100);
  }

  stopPlaybackTick() {
    if (this.playbackTickTimer) {
      clearInterval(this.playbackTickTimer);
      this.playbackTickTimer = null;
    }
  }

  getCurrentPositionMs() {
    const video = $("videoPlayer");
    if (!video || !Number.isFinite(video.currentTime)) return 0;
    return Math.max(0, Math.round(video.currentTime * 1000));
  }

  async refreshHealth() {
    const connBadge = $("serverStatusBadge");
    try {
      const health = await getHealth();
      if (connBadge) {
        connBadge.textContent = health && health.warmed_up ? "Server Ready" : "Server Warming";
        connBadge.dataset.state = health && health.warmed_up ? "ok" : "warn";
      }
      this.renderDeviceStatus(health, health && health.engines ? health.engines : null);
    } catch {
      if (connBadge) {
        connBadge.textContent = "Server Offline";
        connBadge.dataset.state = "error";
      }
    }
  }

  renderDeviceStatus(status, engines) {
    if (!status) return;
    const badge = $("deviceBadge");
    const detailEl = $("deviceDetailText");
    const select = $("devicePreferenceSelect");
    const active = (status.active_device || "cpu").toLowerCase();

    if (badge) {
      badge.textContent = active === "cuda" ? "CUDA GPU" : "CPU Fallback";
      badge.dataset.device = active;
      const reason = status.fallback_reason ? `Fallback reason: ${status.fallback_reason}` : "";
      const gpu = status.gpu_name ? `${status.gpu_name}${status.vram_mb ? ` (${status.vram_mb} MiB)` : ""}` : "";
      badge.title = [gpu, reason].filter(Boolean).join(" — ") || "Hardware execution device";
    }

    if (detailEl) {
      const parts = [];
      if (status.gpu_name) {
        parts.push(`${status.gpu_name}${status.vram_mb ? ` · ${status.vram_mb} MiB` : ""}`);
      } else {
        parts.push(active === "cuda" ? "NVIDIA CUDA active" : "CPU execution mode");
      }
      if (status.fallback_reason) {
        parts.push(`Fallback: ${status.fallback_reason}`);
      }
      detailEl.textContent = parts.join(" — ");
    }

    if (select && status.preference && ["auto", "cuda", "cpu"].includes(status.preference)) {
      select.value = status.preference;
    } else if (select && status.device_preference && ["auto", "cuda", "cpu"].includes(status.device_preference)) {
      select.value = status.device_preference;
    }

    const enginesEl = $("enginesHealth");
    if (enginesEl && engines) {
      while (enginesEl.firstChild) enginesEl.removeChild(enginesEl.firstChild);
      for (const name of ["vad", "asr", "gguf"]) {
        const info = engines[name];
        if (!info) continue;
        const pill = document.createElement("span");
        pill.className = "engine-pill";
        pill.dataset.ready = info.ready ? "true" : "false";
        pill.textContent = `${name.toUpperCase()}: ${info.ready ? info.active_device || "ok" : "pending"}`;
        if (info.detail) pill.title = info.detail;
        enginesEl.appendChild(pill);
      }
    }
  }

  async refreshTiers() {
    try {
      const res = await getTiers();
      if (res && Array.isArray(res.tiers) && res.tiers.length > 0) {
        this.tiers = res.tiers;
        this.renderTiers();
        this.renderTierWarning(this.getTierWarning(this.selectedTier));
      }
    } catch {
      // Keep built-in canonical tiers if server is offline
    }
  }

  getTierWarning(tierId) {
    const found = this.tiers.find((t) => t.id === tierId);
    if (found && found.warning) return found.warning;
    return getCanonicalFallbackWarning(tierId);
  }

  renderTiers() {
    const container = $("tierSelector");
    if (!container) return;
    while (container.firstChild) container.removeChild(container.firstChild);

    for (const tier of this.tiers) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "tier-card";
      btn.dataset.tier = tier.id;
      btn.dataset.testid = `tier-btn-${tier.id}`;
      // Never block or disable any tier (blocks_selection is always false)
      btn.disabled = false;
      btn.setAttribute("aria-pressed", String(this.selectedTier === tier.id));
      if (this.selectedTier === tier.id) {
        btn.classList.add("is-selected");
      }

      const topRow = document.createElement("div");
      topRow.className = "tier-card-top";

      const title = document.createElement("span");
      title.className = "tier-card-title";
      title.textContent = tier.label || tier.id;

      const statusBadge = document.createElement("span");
      statusBadge.className = "tier-card-badge";
      const sev = (tier.warning && tier.warning.severity) || "info";
      statusBadge.dataset.severity = sev;
      statusBadge.textContent =
        tier.id === "local_gguf"
          ? "Private · Uncensored"
          : tier.id === "user_llm_api"
          ? "External API Warning"
          : "Fallback · Not Blocked";

      topRow.appendChild(title);
      topRow.appendChild(statusBadge);
      btn.appendChild(topRow);

      const sub = document.createElement("div");
      sub.className = "tier-card-sub";
      sub.textContent =
        tier.id === "local_gguf"
          ? "Local GGUF + Glossary + Emotional Polish"
          : tier.id === "user_llm_api"
          ? "OpenAI / Anthropic / Gemini (safety & rate warnings)"
          : "Google Translate / DeepL (literal, non-contextual)";
      btn.appendChild(sub);

      btn.addEventListener("click", () => {
        this.selectTier(tier.id);
      });

      container.appendChild(btn);
    }
  }

  selectTier(tierId) {
    if (!["local_gguf", "user_llm_api", "traditional_mt"].includes(tierId)) return;
    this.selectedTier = tierId;
    this.savePrefs();

    const cards = document.querySelectorAll(".tier-card");
    cards.forEach((c) => {
      const active = c.dataset.tier === tierId;
      c.classList.toggle("is-selected", active);
      c.setAttribute("aria-pressed", String(active));
    });

    this.renderTierWarning(this.getTierWarning(tierId));
    this.renderTierConfigVisibility();

    if (this.mediaInfo) {
      this.cueMap.clear();
      this.sortedCues = [];
      this.coverage = [];
      this.overlay.clear();
      this.renderCueList();
      this.renderBufferBar();
      this.triggerSync(true);
    }
  }

  renderTierConfigVisibility() {
    document.querySelectorAll("[data-tier-config]").forEach((panel) => {
      panel.classList.toggle("is-active", panel.dataset.tierConfig === this.selectedTier);
    });
  }

  renderTierWarning(warning) {
    const banner = $("tierWarningBanner");
    if (!banner || !warning) return;

    const severity = (warning.severity || "info").toLowerCase();
    banner.dataset.severity = severity;
    banner.dataset.warningCode = warning.code || "";

    const codeEl = $("tierWarningCode");
    const titleViEl = $("tierWarningTitleVi");
    const msgViEl = $("tierWarningMsgVi");
    const titleEnEl = $("tierWarningTitleEn");
    const msgEnEl = $("tierWarningMsgEn");

    if (codeEl) codeEl.textContent = warning.code || "";
    if (titleViEl) titleViEl.textContent = warning.title_vi || "";
    if (msgViEl) msgViEl.textContent = warning.message_vi || "";
    if (titleEnEl) titleEnEl.textContent = warning.title_en || "";
    if (msgEnEl) msgEnEl.textContent = warning.message_en || "";
  }

  buildTierConfig() {
    if (this.selectedTier === "local_gguf") {
      const modelId = $("ggufModelIdInput") ? $("ggufModelIdInput").value.trim() : "";
      const modelPath = $("ggufModelPathInput") ? $("ggufModelPathInput").value.trim() : "";
      const ctxVal = $("ggufContextInput") ? Number($("ggufContextInput").value) : 0;
      const prompt = $("ggufPromptInput") ? $("ggufPromptInput").value.trim() : "";
      if (!modelId && !modelPath && !prompt && (!ctxVal || ctxVal === 4096)) {
        return null;
      }
      return {
        tier: "local_gguf",
        model_id: modelId || null,
        model_path: modelPath || null,
        context_size: ctxVal > 0 ? ctxVal : 4096,
        system_prompt_override: prompt || null,
      };
    }

    if (this.selectedTier === "user_llm_api") {
      const provider = $("llmProviderSelect") ? $("llmProviderSelect").value : "open_ai";
      const model = $("llmModelInput") ? $("llmModelInput").value.trim() : "";
      const apiKey = $("llmApiKeyInput") ? $("llmApiKeyInput").value : "";
      const baseUrl = $("llmBaseUrlInput") ? $("llmBaseUrlInput").value.trim() : "";
      return {
        tier: "user_llm_api",
        provider,
        model: model || "gpt-4o-mini",
        api_key: apiKey,
        base_url: baseUrl || null,
      };
    }

    if (this.selectedTier === "traditional_mt") {
      const provider = $("mtProviderSelect") ? $("mtProviderSelect").value : "google";
      const apiKey = $("mtApiKeyInput") ? $("mtApiKeyInput").value.trim() : "";
      const baseUrl = $("mtBaseUrlInput") ? $("mtBaseUrlInput").value.trim() : "";
      return {
        tier: "traditional_mt",
        provider,
        api_key: apiKey || null,
        base_url: baseUrl || null,
      };
    }

    return null;
  }

  async handleSelectedFile(file) {
    if (!file) return;
    const progressWrap = $("uploadProgressWrap");
    const progressBar = $("uploadProgressBar");
    const progressText = $("uploadProgressText");

    if (progressWrap) progressWrap.classList.remove("is-hidden");
    if (progressBar) progressBar.style.width = "0%";
    if (progressText) {
      progressText.textContent = `Uploading ${file.name} (${formatBytes(file.size)})...`;
    }

    this.clearNotice();
    try {
      const mediaInfo = await uploadMediaFile(file, (pct, loaded, total) => {
        if (progressBar) progressBar.style.width = `${pct}%`;
        if (progressText) {
          progressText.textContent = `Uploading ${file.name}: ${pct}% (${formatBytes(loaded)} / ${formatBytes(total)})`;
        }
      });

      if (progressBar) progressBar.style.width = "100%";
      if (progressText) progressText.textContent = `Uploaded ${file.name} · Ready`;
      window.setTimeout(() => {
        if (progressWrap) progressWrap.classList.add("is-hidden");
      }, 1500);

      await this.activateMedia(mediaInfo, file.name);
    } catch (err) {
      if (progressWrap) progressWrap.classList.add("is-hidden");
      this.showNotice("error", err.code || "UPLOAD_FAILED", err.message || "Failed to upload video file.");
    }
  }

  async handleRegisterUrlOrPath() {
    const input = $("mediaUrlInput");
    const raw = input ? input.value.trim() : "";
    if (!raw) {
      this.showNotice("warn", "EMPTY_MEDIA_INPUT", "Enter an .m3u8 HLS URL, http(s) video URL, or local file path.");
      return;
    }

    let sourceType = "local_path";
    const lower = raw.toLowerCase();
    if (lower.includes(".m3u8")) {
      sourceType = "hls_url";
    } else if (lower.startsWith("http://") || lower.startsWith("https://")) {
      sourceType = "http_url";
    }

    this.clearNotice();
    try {
      const mediaInfo = await registerMedia({
        source_type: sourceType,
        path_or_url: raw,
        title: raw.split(/[\\/]/).pop() || raw,
      });
      await this.activateMedia(mediaInfo, mediaInfo.title || raw);
    } catch (err) {
      this.showNotice("error", err.code || "REGISTER_FAILED", err.message || "Failed to register media.");
    }
  }

  async activateMedia(mediaInfo, displayName) {
    if (!mediaInfo || !mediaInfo.media_id) {
      this.showNotice("error", "INVALID_MEDIA_INFO", "Server returned incomplete media metadata.");
      return;
    }

    this.mediaInfo = mediaInfo;
    this.durationMs = typeof mediaInfo.duration_ms === "number" ? mediaInfo.duration_ms : null;
    this.cueMap.clear();
    this.sortedCues = [];
    this.coverage = [];
    this.activeCueId = null;
    this.lastSyncedPosMs = -1;
    this.overlay.clear();

    const dropzone = $("dropzone");
    const playerShell = $("playerShell");
    const mediaLabel = $("activeMediaLabel");
    const video = $("videoPlayer");

    if (dropzone) dropzone.classList.add("is-hidden");
    if (playerShell) playerShell.classList.remove("is-hidden");
    if (mediaLabel) {
      mediaLabel.textContent = `${displayName || mediaInfo.media_id}${mediaInfo.is_hls ? " (HLS)" : ""}`;
      mediaLabel.title = `media_id: ${mediaInfo.media_id}`;
    }

    if (video) {
      video.src = mediaInfo.stream_url || `/api/v1/media/${encodeURIComponent(mediaInfo.media_id)}/stream`;
      try {
        video.load();
      } catch {
        // Ignore load errors
      }
    }

    this.connectEventStream(mediaInfo.media_id);
    this.fullMovieStatus = null;
    this.renderFullMoviePanel();
    this.renderCueList();
    this.renderBufferBar();

    // Load any cached cues first, then trigger active sync
    try {
      const cached = await querySubtitles({
        mediaId: mediaInfo.media_id,
        language: this.language,
        tier: this.selectedTier,
      });
      if (cached) {
        if (Array.isArray(cached.cues)) this.mergeCues(cached.cues);
        if (Array.isArray(cached.coverage)) this.coverage = mergeRanges(cached.coverage);
      }
    } catch {
      // Non-fatal; sync below will fetch
    }

    try {
      this.fullMovieStatus = await getFullMovieStatus(mediaInfo.media_id);
      this.renderFullMoviePanel();
    } catch {
      // Non-fatal
    }

    await this.triggerSync(true);
  }

  renderFullMoviePanel() {
    const btn = $("fullMovieToggleBtn");
    const statusEl = $("fullMovieStatusText");
    const ctxEl = $("fullMovieContextText");
    if (!btn || !statusEl) return;

    if (!this.mediaInfo) {
      btn.disabled = true;
      btn.textContent = "Dịch trọn bộ phim";
      statusEl.textContent = "Tải video để kích hoạt dịch trọn bộ — tua mọi mốc 0ms không cần chờ.";
      if (ctxEl) {
        ctxEl.textContent = "";
        ctxEl.classList.add("is-hidden");
      }
      return;
    }

    const fm = this.fullMovieStatus;
    btn.disabled = false;
    if (!fm || fm.phase === "idle") {
      btn.textContent = "Dịch trọn bộ phim";
      statusEl.textContent = "Sẵn sàng chạy ngầm toàn bộ phim (vẫn ưu tiên dịch ngay chỗ bạn đang xem/tua).";
      if (ctxEl) {
        ctxEl.textContent = "";
        ctxEl.classList.add("is-hidden");
      }
      return;
    }

    const pct = Math.max(0, Math.min(100, Number(fm.percent_complete) || 0));
    const dur = fm.duration_ms ? formatTimeMs(fm.duration_ms) : "--:--";
    if (fm.phase === "transcribing") {
      btn.textContent = "Tạm dừng dịch trọn bộ";
      statusEl.textContent = `Pha 1/3 · Đang nghe toàn phim (ASR): ${formatTimeMs(fm.asr_done_ms)} / ${dur} (${pct}%)`;
    } else if (fm.phase === "analyzing_context") {
      btn.textContent = "Tạm dừng dịch trọn bộ";
      statusEl.textContent = `Pha 2/3 · Đang phân tích cốt truyện & khóa bảng xưng hô (${pct}%)...`;
    } else if (fm.phase === "translating") {
      btn.textContent = "Tạm dừng dịch trọn bộ";
      statusEl.textContent = `Pha 3/3 · Đang dịch & chuốt lời thoại: ${formatTimeMs(fm.translated_done_ms)} / ${dur} · ${fm.translated_segments || 0}/${fm.total_segments || 0} câu (${pct}%)`;
    } else if (fm.phase === "completed") {
      btn.textContent = "Đã dịch xong 100%";
      btn.disabled = true;
      statusEl.textContent = `Hoàn tất 100% (${fm.translated_segments || 0} câu) — Tua tới mọi giây đều hiện phụ đề tức thì!`;
    } else if (fm.phase === "paused") {
      btn.textContent = "Tiếp tục dịch trọn bộ";
      statusEl.textContent = `Đã tạm dừng ở ${pct}% (đã giữ nguyên tiến độ trong cache).`;
    } else if (fm.phase === "failed") {
      btn.textContent = "Thử lại dịch trọn bộ";
      statusEl.textContent = `Lỗi dịch trọn bộ: ${fm.error || "unknown error"}`;
    }

    if (ctxEl) {
      if (fm.auto_context_summary) {
        ctxEl.textContent = `Bối cảnh & xưng hô tự khóa: ${fm.auto_context_summary}`;
        ctxEl.classList.remove("is-hidden");
      } else {
        ctxEl.textContent = "";
        ctxEl.classList.add("is-hidden");
      }
    }
  }

  async toggleFullMovie() {
    if (!this.mediaInfo) return;
    const fm = this.fullMovieStatus;
    try {
      if (fm && fm.active) {
        this.fullMovieStatus = await pauseFullMovie(this.mediaInfo.media_id);
        this.renderFullMoviePanel();
      } else {
        const req = {
          media_id: this.mediaInfo.media_id,
          language: this.language,
          tier: this.selectedTier,
          glossary_id: this.glossary.getGlossaryId(),
          tier_config: this.buildTierConfig(),
        };
        this.fullMovieStatus = await startFullMovie(req);
        this.renderFullMoviePanel();
      }
    } catch (err) {
      this.showNotice(
        "error",
        err.code || "FULL_MOVIE_ERROR",
        err.message || "Không thể điều khiển tiến trình dịch trọn bộ."
      );
    }
  }

  connectEventStream(mediaId) {
    if (this.subscription) {
      this.subscription.close();
      this.subscription = null;
    }

    const streamBadge = $("eventStreamBadge");
    this.subscription = subscribeSubtitleEvents(mediaId, {
      onStatus: (state, detail) => {
        if (streamBadge) {
          streamBadge.textContent =
            state === "sse_connected"
              ? "SSE Live"
              : state === "ws_connected"
              ? "WS Live"
              : state === "reconnecting"
              ? "Reconnecting"
              : "Disconnected";
          streamBadge.dataset.state =
            state === "sse_connected" || state === "ws_connected" ? "ok" : "warn";
          if (detail) streamBadge.title = detail;
        }
      },
      onEvent: (evt) => this.handleSchedulerEvent(evt),
      onError: () => {
        if (streamBadge) {
          streamBadge.textContent = "Stream Error";
          streamBadge.dataset.state = "error";
        }
      },
    });
  }

  handleSchedulerEvent(evt) {
    if (!evt || !evt.event) return;
    if (this.mediaInfo && evt.media_id && evt.media_id !== this.mediaInfo.media_id) {
      return;
    }

    switch (evt.event) {
      case "cue_ready":
        if (evt.cue) {
          this.mergeCues([evt.cue]);
          this.renderActiveOverlay();
          this.renderCueList();
        }
        break;
      case "coverage_updated":
        if (
          Array.isArray(evt.coverage) &&
          (!evt.tier || evt.tier === this.selectedTier) &&
          (!evt.language || evt.language === this.language)
        ) {
          this.coverage = mergeRanges(evt.coverage);
          this.renderBufferBar();
        }
        break;
      case "window_progress":
        this.logDiag(
          `[${evt.priority || "worker"}] ${formatTimeMs(evt.range && evt.range.start_ms)}–${formatTimeMs(
            evt.range && evt.range.end_ms
          )}: ${evt.status || "updated"}`
        );
        if (evt.status === "done" && evt.range) {
          this.coverage = mergeRanges([...this.coverage, evt.range]);
          this.renderBufferBar();
        }
        break;
      case "tier_warning_emitted":
        if (evt.warning && evt.warning.tier === this.selectedTier) {
          this.renderTierWarning(evt.warning);
        }
        break;
      case "full_movie_progress":
        if (evt.status) {
          this.fullMovieStatus = evt.status;
          this.renderFullMoviePanel();
        }
        break;
      case "job_error":
        this.showNotice(
          "error",
          evt.code || "JOB_ERROR",
          evt.message || "Background translation job reported an error."
        );
        this.logDiag(`ERROR [${evt.code}]: ${evt.message}`);
        break;
      default:
        break;
    }
  }

  mergeCues(newCues) {
    if (!Array.isArray(newCues) || newCues.length === 0) return;
    for (const cue of newCues) {
      if (!cue || !cue.id) continue;
      // Supersede any overlapping partial cues when a finalized cue arrives
      if (!cue.is_partial) {
        for (const [existingId, existing] of this.cueMap.entries()) {
          if (
            existing.is_partial &&
            existing.start_ms < cue.end_ms &&
            cue.start_ms < existing.end_ms
          ) {
            this.cueMap.delete(existingId);
          }
        }
      }
      this.cueMap.set(cue.id, cue);
    }

    this.sortedCues = Array.from(this.cueMap.values()).sort(
      (a, b) => a.start_ms - b.start_ms || a.end_ms - b.end_ms
    );
  }

  maybePeriodicSync() {
    if (!this.mediaInfo) return;
    const now = Date.now();
    const posMs = this.getCurrentPositionMs();
    const jumped = this.lastSyncedPosMs >= 0 && Math.abs(posMs - this.lastSyncedPosMs) > 6000;
    if (jumped || now - this.lastSyncSentAt >= SYNC_INTERVAL_MS) {
      this.triggerSync(false);
    }
  }

  async triggerSync(force = false) {
    if (!this.mediaInfo) return;
    if (this.syncInFlight) {
      if (force) this.pendingSyncForce = true;
      return;
    }

    const posMs = this.getCurrentPositionMs();
    this.syncInFlight = true;
    this.pendingSyncForce = false;
    this.lastSyncSentAt = Date.now();
    this.lastSyncedPosMs = posMs;

    const req = {
      media_id: this.mediaInfo.media_id,
      position_ms: posMs,
      language: this.language,
      tier: this.selectedTier,
      glossary_id: this.glossary.getGlossaryId(),
      tier_config: this.buildTierConfig(),
    };

    try {
      const res = await syncSubtitles(req);
      if (!res || res.media_id !== this.mediaInfo.media_id) return;

      if (typeof res.duration_ms === "number" && res.duration_ms > 0) {
        this.durationMs = res.duration_ms;
      }
      if (Array.isArray(res.cues)) {
        this.mergeCues(res.cues);
      }
      if (Array.isArray(res.coverage)) {
        this.coverage = mergeRanges(res.coverage);
      }
      if (res.tier_warning) {
        this.renderTierWarning(res.tier_warning);
      }

      const diagSyncEl = $("diagSyncStats");
      if (diagSyncEl) {
        diagSyncEl.textContent = `pos=${formatTimeMs(res.position_ms)} · jobs=${res.scheduled_jobs} · cache_hit=${
          res.cache_hit ? "yes" : "no"
        } · cues=${this.sortedCues.length}`;
      }

      this.renderActiveOverlay();
      this.renderBufferBar();
      this.renderCueList();
    } catch (err) {
      this.showNotice("error", err.code || "SYNC_FAILED", err.message || "Subtitle sync failed.");
      this.logDiag(`Sync error [${err.code}]: ${err.message}`);
    } finally {
      this.syncInFlight = false;
      if (this.pendingSyncForce) {
        this.pendingSyncForce = false;
        this.triggerSync(true);
      }
    }
  }

  renderActiveOverlay() {
    const posMs = this.getCurrentPositionMs();
    const activeCue = this.overlay.renderAt(this.sortedCues, posMs);
    const nextActiveId = activeCue ? activeCue.id : null;
    if (nextActiveId !== this.activeCueId) {
      this.activeCueId = nextActiveId;
      this.updateActiveCueHighlight();
    }
  }

  updateActiveCueHighlight() {
    const list = $("cueList");
    if (!list) return;
    list.querySelectorAll(".cue-item").forEach((item) => {
      item.classList.toggle("is-active", item.dataset.cueId === this.activeCueId);
    });
  }

  renderBufferBar() {
    const track = $("bufferTrack");
    const summary = $("bufferSummary");
    const targetBadge = $("bufferTargetBadge");
    if (!track) return;

    while (track.firstChild) track.removeChild(track.firstChild);

    const posMs = this.getCurrentPositionMs();
    const hasDuration = typeof this.durationMs === "number" && this.durationMs > 0;

    let viewStart = 0;
    let viewEnd = LOOKAHEAD_TARGET_MS;
    if (hasDuration) {
      viewStart = 0;
      viewEnd = Math.max(this.durationMs, posMs + HOT_WINDOW_MS);
    } else {
      viewStart = Math.max(0, posMs - 15_000);
      viewEnd = viewStart + LOOKAHEAD_TARGET_MS + 30_000;
    }

    this.lastBufferViewRange = { startMs: viewStart, endMs: viewEnd };
    const span = Math.max(1, viewEnd - viewStart);

    const toPct = (ms) => `${Math.min(100, Math.max(0, ((ms - viewStart) / span) * 100)).toFixed(3)}%`;

    // Hot Window [T, T + 20s]
    const hotEnd = hasDuration ? Math.min(this.durationMs, posMs + HOT_WINDOW_MS) : posMs + HOT_WINDOW_MS;
    const hotEl = document.createElement("div");
    hotEl.className = "buffer-window-hot";
    hotEl.style.left = toPct(posMs);
    hotEl.style.width = `${Math.max(0.5, ((hotEnd - posMs) / span) * 100).toFixed(3)}%`;
    hotEl.title = `Tier A Hot Window: ${formatTimeMs(posMs)} - ${formatTimeMs(hotEnd)}`;
    track.appendChild(hotEl);

    // Lookahead Window [T + 20s, T + 180s]
    const lookEnd = hasDuration
      ? Math.min(this.durationMs, posMs + LOOKAHEAD_TARGET_MS)
      : posMs + LOOKAHEAD_TARGET_MS;
    if (lookEnd > hotEnd) {
      const lookEl = document.createElement("div");
      lookEl.className = "buffer-window-lookahead";
      lookEl.style.left = toPct(hotEnd);
      lookEl.style.width = `${Math.max(0.5, ((lookEnd - hotEnd) / span) * 100).toFixed(3)}%`;
      lookEl.title = `Tier B 3-Min Lookahead Target: ${formatTimeMs(hotEnd)} - ${formatTimeMs(lookEnd)}`;
      track.appendChild(lookEl);
    }

    // Coverage segments
    for (const seg of this.coverage) {
      const s = Math.max(viewStart, seg.start_ms);
      const e = Math.min(viewEnd, seg.end_ms);
      if (e <= s) continue;
      const segEl = document.createElement("div");
      segEl.className = "buffer-coverage-segment";
      segEl.style.left = toPct(s);
      segEl.style.width = `${Math.max(0.4, ((e - s) / span) * 100).toFixed(3)}%`;
      segEl.title = `Cached: ${formatTimeMs(seg.start_ms)} – ${formatTimeMs(seg.end_ms)}`;
      track.appendChild(segEl);
    }

    // Playhead
    const head = document.createElement("div");
    head.className = "buffer-playhead";
    head.style.left = toPct(posMs);
    head.title = `Playhead T = ${formatTimeMs(posMs)}`;
    track.appendChild(head);

    // Compute lookahead coverage within [T, min(duration, T + 180s)]
    const targetEnd = hasDuration
      ? Math.min(this.durationMs, posMs + LOOKAHEAD_TARGET_MS)
      : posMs + LOOKAHEAD_TARGET_MS;
    const targetDurMs = Math.max(0, targetEnd - posMs);
    const coveredMs = computeWindowCoveredMs(this.coverage, posMs, targetEnd);
    const coveredSec = Math.round(coveredMs / 1000);
    const targetSec = Math.round(targetDurMs / 1000);
    const pct = targetDurMs > 0 ? Math.min(100, Math.round((coveredMs / targetDurMs) * 100)) : 0;

    if (summary) {
      summary.textContent = `T = ${formatTimeMs(posMs)} · Lookahead cached: ${coveredSec}s / ${targetSec}s (${pct}%)`;
    }
    if (targetBadge) {
      targetBadge.textContent = `${pct}% · ${coveredSec}s ahead`;
      targetBadge.dataset.ready = coveredMs >= Math.min(targetDurMs, LOOKAHEAD_TARGET_MS) ? "full" : "partial";
    }
  }

  renderCueList() {
    const list = $("cueList");
    const countBadge = $("cueCountBadge");
    if (countBadge) {
      countBadge.textContent = String(this.sortedCues.length);
    }
    if (!list) return;

    while (list.firstChild) list.removeChild(list.firstChild);

    if (this.sortedCues.length === 0) {
      const empty = document.createElement("div");
      empty.className = "empty-state";
      empty.textContent = this.mediaInfo
        ? "Waiting for ASR + translation cues for this window..."
        : "Drop a video file or load a URL to start live translation.";
      list.appendChild(empty);
      return;
    }

    const video = $("videoPlayer");
    for (const cue of this.sortedCues) {
      const item = document.createElement("button");
      item.type = "button";
      item.className = "cue-item";
      item.dataset.cueId = cue.id;
      if (cue.id === this.activeCueId) {
        item.classList.add("is-active");
      }

      const head = document.createElement("div");
      head.className = "cue-item-head";

      const time = document.createElement("span");
      time.className = "cue-time";
      time.textContent = `${formatTimeMs(cue.start_ms)} → ${formatTimeMs(cue.end_ms)}`;

      const meta = document.createElement("span");
      meta.className = "cue-meta-tag";
      meta.textContent = `${cue.source_lang || this.language}${cue.is_partial ? " · draft" : ""}`;

      head.appendChild(time);
      head.appendChild(meta);
      item.appendChild(head);

      const vi = document.createElement("div");
      vi.className = "cue-vi";
      vi.textContent = cue.translated_text || "";
      item.appendChild(vi);

      if (cue.source_text) {
        const src = document.createElement("div");
        src.className = "cue-src";
        src.textContent = cue.source_text;
        item.appendChild(src);
      }

      item.addEventListener("click", () => {
        if (!video) return;
        try {
          video.currentTime = cue.start_ms / 1000;
          this.renderActiveOverlay();
          this.triggerSync(true);
        } catch {
          // Ignore seek errors if player not ready
        }
      });

      list.appendChild(item);
    }
  }

  showNotice(tone, code, message) {
    const el = $("runtimeNotice");
    if (!el) return;
    el.dataset.tone = tone;
    el.classList.remove("is-hidden");
    el.textContent = code ? `[${code}] ${message}` : message;
  }

  clearNotice() {
    const el = $("runtimeNotice");
    if (!el) return;
    el.classList.add("is-hidden");
    el.textContent = "";
  }

  logDiag(line) {
    const log = $("diagEventLog");
    if (!log) return;
    const entry = document.createElement("div");
    entry.className = "diag-log-line";
    const now = new Date();
    const ts = now.toTimeString().slice(0, 8);
    entry.textContent = `[${ts}] ${line}`;
    log.prepend(entry);
    while (log.children.length > 60) {
      log.removeChild(log.lastChild);
    }
  }
}

function bootstrap() {
  const app = new StudioApp();
  app.init().catch(() => {
    // Never surface unhandled promise rejections to console
  });
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", bootstrap);
} else {
  bootstrap();
}
