(() => {
  "use strict";

  const FALLBACK_WARNINGS = {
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

  let activeTabId = null;
  let currentSettings = null;
  let currentTabState = null;
  let tierWarningsMap = { ...FALLBACK_WARNINGS };

  const el = {
    healthBadge: document.getElementById("health-badge"),
    deviceBadge: document.getElementById("device-badge"),
    toggleEnabled: document.getElementById("toggle-enabled"),
    toggleSourceLine: document.getElementById("toggle-source-line"),
    selectLanguage: document.getElementById("select-language"),
    mediaSourceLabel: document.getElementById("media-source-label"),
    lookaheadSummary: document.getElementById("lookahead-summary"),
    lookaheadProgress: document.getElementById("lookahead-progress"),
    fullMovieSummary: document.getElementById("fullmovie-summary"),
    fullMovieProgress: document.getElementById("fullmovie-progress"),
    fullMovieContext: document.getElementById("fullmovie-context"),
    btnFullMovieToggle: document.getElementById("btn-fullmovie-toggle"),
    mediaDiagnostic: document.getElementById("media-diagnostic"),
    tierRadios: Array.from(document.querySelectorAll('input[name="translation_tier"]')),
    tierOptions: Array.from(document.querySelectorAll(".tier-option")),
    warningBox: document.getElementById("tier-warning-box"),
    warningTitle: document.getElementById("tier-warning-title"),
    warningCode: document.getElementById("tier-warning-code"),
    warningVi: document.getElementById("tier-warning-vi"),
    warningEn: document.getElementById("tier-warning-en"),
    quickTier2: document.getElementById("quick-tier2-config"),
    quickTier3: document.getElementById("quick-tier3-config"),
    qLlmProvider: document.getElementById("q-llm-provider"),
    qLlmModel: document.getElementById("q-llm-model"),
    qLlmKey: document.getElementById("q-llm-key"),
    qLlmBaseUrl: document.getElementById("q-llm-baseurl"),
    qMtProvider: document.getElementById("q-mt-provider"),
    qMtKey: document.getElementById("q-mt-key"),
    qMtBaseUrl: document.getElementById("q-mt-baseurl"),
    btnSaveSync: document.getElementById("btn-save-sync"),
    btnResync: document.getElementById("btn-resync"),
    btnOpenOptions: document.getElementById("btn-open-options"),
    popupStatus: document.getElementById("popup-status")
  };

  function sendBg(payload) {
    return new Promise((resolve) => {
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

  function getActiveTabId() {
    return new Promise((resolve) => {
      try {
        chrome.tabs.query({ active: true, currentWindow: true }, (tabs) => {
          if (chrome.runtime.lastError || !Array.isArray(tabs) || tabs.length === 0) {
            resolve(null);
            return;
          }
          resolve(typeof tabs[0].id === "number" ? tabs[0].id : null);
        });
      } catch (_) {
        resolve(null);
      }
    });
  }

  function showToast(text, isError = false) {
    el.popupStatus.textContent = text;
    el.popupStatus.classList.remove("hidden", "error");
    if (isError) {
      el.popupStatus.classList.add("error");
    }
    window.setTimeout(() => {
      el.popupStatus.classList.add("hidden");
    }, 3000);
  }

  function renderHealth(res) {
    if (!res || !res.ok || !res.data) {
      el.healthBadge.textContent = "Server Offline";
      el.healthBadge.className = "badge offline";
      el.deviceBadge.textContent = "--";
      el.deviceBadge.className = "badge";
      el.deviceBadge.title = (res && res.error) || "Local server unreachable";
      return;
    }

    const h = res.data;
    el.healthBadge.textContent = h.warmed_up === false ? "Warming Up" : "Online";
    el.healthBadge.className = "badge ok";

    const dev = String(h.active_device || "cpu").toUpperCase();
    el.deviceBadge.textContent = dev;
    el.deviceBadge.className = dev === "CUDA" ? "badge cuda" : "badge cpu";
    const details = [
      h.gpu_name ? `GPU: ${h.gpu_name}` : null,
      h.vram_mb ? `VRAM: ${h.vram_mb} MiB` : null,
      h.fallback_reason ? `Fallback: ${h.fallback_reason}` : null
    ]
      .filter(Boolean)
      .join(" | ");
    el.deviceBadge.title = details || `Active device: ${dev}`;
  }

  function computeLookaheadAheadMs(coverage, positionMs) {
    if (!Array.isArray(coverage) || coverage.length === 0) {
      return 0;
    }
    const sorted = coverage
      .filter((r) => r && typeof r.start_ms === "number" && typeof r.end_ms === "number" && r.end_ms > r.start_ms)
      .slice()
      .sort((a, b) => a.start_ms - b.start_ms);

    let frontier = Math.max(0, Number(positionMs) || 0);
    let maxEnd = frontier;
    for (const r of sorted) {
      if (r.start_ms <= frontier + 1500 && r.end_ms > frontier) {
        frontier = r.end_ms;
      }
      if (r.end_ms > maxEnd) {
        maxEnd = r.end_ms;
      }
    }
    const contiguousAhead = Math.max(0, frontier - (Number(positionMs) || 0));
    return contiguousAhead > 0 ? contiguousAhead : Math.max(0, maxEnd - (Number(positionMs) || 0));
  }

  function formatMinSec(ms) {
    const s = Math.max(0, Math.floor((Number(ms) || 0) / 1000));
    const m = Math.floor(s / 60);
    const rem = s % 60;
    return `${String(m).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
  }

  function renderFullMovieStatus(fm, hasMedia) {
    if (!el.fullMovieSummary || !el.fullMovieProgress || !el.btnFullMovieToggle) {
      return;
    }
    if (!hasMedia) {
      el.fullMovieSummary.textContent = "Chưa phát hiện video";
      el.fullMovieProgress.style.width = "0%";
      el.btnFullMovieToggle.disabled = true;
      el.btnFullMovieToggle.textContent = "Dịch trọn bộ phim";
      if (el.fullMovieContext) {
        el.fullMovieContext.classList.add("hidden");
        el.fullMovieContext.textContent = "";
      }
      return;
    }
    el.btnFullMovieToggle.disabled = false;
    if (!fm || fm.phase === "idle") {
      el.fullMovieSummary.textContent = "Sẵn sàng (bấm để dịch 100%)";
      el.fullMovieProgress.style.width = "0%";
      el.btnFullMovieToggle.textContent = "Dịch trọn bộ phim";
      if (el.fullMovieContext) {
        el.fullMovieContext.classList.add("hidden");
        el.fullMovieContext.textContent = "";
      }
      return;
    }

    const pct = Math.max(0, Math.min(100, Number(fm.percent_complete) || 0));
    el.fullMovieProgress.style.width = `${pct}%`;
    const durStr = fm.duration_ms ? formatMinSec(fm.duration_ms) : "--:--";

    if (fm.phase === "transcribing") {
      el.fullMovieSummary.textContent = `Pha 1 · Nghe ASR ${formatMinSec(fm.asr_done_ms)} / ${durStr} (${pct}%)`;
      el.btnFullMovieToggle.textContent = "Tạm dừng dịch trọn bộ";
    } else if (fm.phase === "analyzing_context") {
      el.fullMovieSummary.textContent = `Pha 2 · Đang phân tích cốt truyện & xưng hô (${pct}%)`;
      el.btnFullMovieToggle.textContent = "Tạm dừng dịch trọn bộ";
    } else if (fm.phase === "translating") {
      el.fullMovieSummary.textContent = `Pha 3 · Dịch & chuốt ${formatMinSec(fm.translated_done_ms)} / ${durStr} (${pct}%)`;
      el.btnFullMovieToggle.textContent = "Tạm dừng dịch trọn bộ";
    } else if (fm.phase === "completed") {
      el.fullMovieSummary.textContent = `Hoàn tất 100% (${fm.translated_segments || 0} câu) — Tua 0ms!`;
      el.btnFullMovieToggle.textContent = "Đã dịch xong 100%";
      el.btnFullMovieToggle.disabled = true;
    } else if (fm.phase === "paused") {
      el.fullMovieSummary.textContent = `Đã tạm dừng (${pct}%)`;
      el.btnFullMovieToggle.textContent = "Tiếp tục dịch trọn bộ";
    } else if (fm.phase === "failed") {
      el.fullMovieSummary.textContent = `Lỗi: ${String(fm.error || "failed").slice(0, 40)}`;
      el.btnFullMovieToggle.textContent = "Thử lại dịch trọn bộ";
    } else {
      el.fullMovieSummary.textContent = `${fm.phase} (${pct}%)`;
      el.btnFullMovieToggle.textContent = fm.active ? "Tạm dừng dịch trọn bộ" : "Dịch trọn bộ phim";
    }

    if (el.fullMovieContext) {
      if (fm.auto_context_summary) {
        el.fullMovieContext.textContent = `Bối cảnh & xưng hô: ${fm.auto_context_summary}`;
        el.fullMovieContext.classList.remove("hidden");
      } else {
        el.fullMovieContext.classList.add("hidden");
        el.fullMovieContext.textContent = "";
      }
    }
  }

  function renderTabState(state) {
    currentTabState = state || null;
    if (!state) {
      el.mediaSourceLabel.textContent = "No video detected";
      el.lookaheadSummary.textContent = "0s ahead";
      el.lookaheadProgress.style.width = "0%";
      el.mediaDiagnostic.classList.add("hidden");
      renderFullMovieStatus(null, false);
      return;
    }

    if (state.mediaId) {
      const tag = state.isHls || state.sourceType === "hls_url" ? "HLS" : "HTTP";
      const shortId = String(state.mediaId).slice(0, 10);
      el.mediaSourceLabel.textContent = `${tag} • ${shortId}…`;
      el.mediaSourceLabel.title = state.sourceUrl || state.mediaId;
    } else if (state.primaryHlsUrl) {
      el.mediaSourceLabel.textContent = "HLS (.m3u8 detected, pending sync)";
      el.mediaSourceLabel.title = state.primaryHlsUrl;
    } else if (state.videoDetected) {
      el.mediaSourceLabel.textContent = state.sourceType === "blob" ? "blob: MSE stream" : "HTML5 <video>";
    } else {
      el.mediaSourceLabel.textContent = "No video detected on tab";
    }

    const aheadMs = computeLookaheadAheadMs(state.coverage, state.positionMs);
    const aheadSec = Math.round(aheadMs / 1000);
    const pct = Math.min(100, Math.round((aheadSec / 180) * 100));
    const totalIntervals = Array.isArray(state.coverage) ? state.coverage.length : 0;
    el.lookaheadSummary.textContent = `${aheadSec}s ahead (${totalIntervals} cached range${totalIntervals === 1 ? "" : "s"})`;
    el.lookaheadProgress.style.width = `${pct}%`;

    const diag = state.diagnostic || state.lastError;
    if (diag) {
      el.mediaDiagnostic.textContent = diag;
      el.mediaDiagnostic.classList.remove("hidden");
    } else {
      el.mediaDiagnostic.textContent = "";
      el.mediaDiagnostic.classList.add("hidden");
    }
    renderFullMovieStatus(state.fullMovie || null, Boolean(state.mediaId));
  }

  function renderSelectedTier(tier) {
    for (const radio of el.tierRadios) {
      radio.checked = radio.value === tier;
      radio.disabled = false;
    }
    for (const opt of el.tierOptions) {
      opt.classList.toggle("active", opt.dataset.tier === tier);
    }

    const w = tierWarningsMap[tier] || FALLBACK_WARNINGS[tier] || FALLBACK_WARNINGS.local_gguf;
    el.warningTitle.textContent = w.title_vi || w.title_en || "";
    el.warningCode.textContent = w.code || "";
    el.warningVi.textContent = w.message_vi || "";
    el.warningEn.textContent = w.message_en || "";

    el.warningBox.className = "warning-box";
    if (w.severity === "warning" || w.severity === "critical") {
      el.warningBox.classList.add("severity-warning");
    }

    el.quickTier2.classList.toggle("hidden", tier !== "user_llm_api");
    el.quickTier3.classList.toggle("hidden", tier !== "traditional_mt");
  }

  function populateSettingsForm(s) {
    currentSettings = s;
    el.toggleEnabled.checked = s.enabled !== false;
    el.toggleSourceLine.checked = Boolean(s.showSourceLine);
    el.selectLanguage.value = s.language || "ja";

    const llm = s.userLlmApi || {};
    el.qLlmProvider.value = llm.provider || "open_ai";
    el.qLlmModel.value = llm.model || "gpt-4o-mini";
    el.qLlmKey.value = llm.api_key || "";
    el.qLlmBaseUrl.value = llm.base_url || "";

    const mt = s.traditionalMt || {};
    el.qMtProvider.value = mt.provider || "google";
    el.qMtKey.value = mt.api_key || "";
    el.qMtBaseUrl.value = mt.base_url || "";

    renderSelectedTier(s.tier || "local_gguf");
  }

  function collectSettingsPatch() {
    const selectedRadio = el.tierRadios.find((r) => r.checked);
    const tier = selectedRadio ? selectedRadio.value : "local_gguf";
    return {
      enabled: el.toggleEnabled.checked,
      showSourceLine: el.toggleSourceLine.checked,
      language: el.selectLanguage.value || "ja",
      tier,
      userLlmApi: {
        provider: el.qLlmProvider.value || "open_ai",
        model: el.qLlmModel.value.trim() || "gpt-4o-mini",
        api_key: el.qLlmKey.value.trim(),
        base_url: el.qLlmBaseUrl.value.trim()
      },
      traditionalMt: {
        provider: el.qMtProvider.value || "google",
        api_key: el.qMtKey.value.trim(),
        base_url: el.qMtBaseUrl.value.trim()
      }
    };
  }

  async function saveAndSync(forceResync = false) {
    const patch = collectSettingsPatch();
    const saveRes = await sendBg({ type: "SAVE_SETTINGS", settings: patch });
    if (saveRes && saveRes.ok && saveRes.data) {
      currentSettings = saveRes.data;
      if (forceResync && activeTabId !== null) {
        await sendBg({ type: "FORCE_RESYNC_TAB", tabId: activeTabId });
      }
      showToast("Settings saved & synced");
      await refreshTabState();
    } else {
      showToast((saveRes && saveRes.error) || "Failed to save settings", true);
    }
  }

  async function refreshTabState() {
    if (activeTabId === null) {
      renderTabState(null);
      return;
    }
    const tabRes = await sendBg({ type: "GET_TAB_STATE", tabId: activeTabId });
    if (tabRes && tabRes.ok) {
      const st = tabRes.data;
      if (st && st.mediaId) {
        const fmRes = await sendBg({ type: "FULL_MOVIE_STATUS", media_id: st.mediaId, tabId: activeTabId });
        if (fmRes && fmRes.ok && fmRes.data) {
          st.fullMovie = fmRes.data;
        }
      }
      renderTabState(st);
    }
  }

  async function init() {
    activeTabId = await getActiveTabId();

    const [settingsRes, healthRes, tiersRes, tabRes] = await Promise.all([
      sendBg({ type: "GET_SETTINGS" }),
      sendBg({ type: "GET_HEALTH" }),
      sendBg({ type: "GET_TIERS" }),
      activeTabId !== null ? sendBg({ type: "GET_TAB_STATE", tabId: activeTabId }) : Promise.resolve({ ok: false })
    ]);

    if (tiersRes && tiersRes.ok && tiersRes.data && Array.isArray(tiersRes.data.tiers)) {
      for (const item of tiersRes.data.tiers) {
        if (item && item.id && item.warning) {
          tierWarningsMap[item.id] = item.warning;
        }
      }
    }

    if (settingsRes && settingsRes.ok && settingsRes.data) {
      populateSettingsForm(settingsRes.data);
    } else {
      renderSelectedTier("local_gguf");
    }

    renderHealth(healthRes);
    renderTabState(tabRes && tabRes.ok ? tabRes.data : null);

    for (const radio of el.tierRadios) {
      radio.addEventListener("change", () => {
        if (radio.checked) {
          renderSelectedTier(radio.value);
          saveAndSync(true);
        }
      });
    }

    el.toggleEnabled.addEventListener("change", () => saveAndSync(false));
    el.toggleSourceLine.addEventListener("change", () => saveAndSync(false));
    el.selectLanguage.addEventListener("change", () => saveAndSync(true));

    el.btnSaveSync.addEventListener("click", () => saveAndSync(true));
    el.btnResync.addEventListener("click", async () => {
      if (activeTabId !== null) {
        await sendBg({ type: "FORCE_RESYNC_TAB", tabId: activeTabId });
        showToast("Re-sync requested");
        window.setTimeout(refreshTabState, 600);
      }
    });
    if (el.btnFullMovieToggle) {
      el.btnFullMovieToggle.addEventListener("click", async () => {
        if (!currentTabState || !currentTabState.mediaId) {
          showToast("Chưa phát hiện video trên tab này", true);
          return;
        }
        const fm = currentTabState.fullMovie;
        if (fm && fm.active) {
          const res = await sendBg({
            type: "FULL_MOVIE_PAUSE",
            media_id: currentTabState.mediaId,
            tabId: activeTabId
          });
          if (res && res.ok) {
            showToast("Đã tạm dừng dịch trọn bộ");
            await refreshTabState();
          } else {
            showToast((res && res.error) || "Không tạm dừng được", true);
          }
        } else {
          await saveAndSync(false);
          const res = await sendBg({
            type: "FULL_MOVIE_START",
            media_id: currentTabState.mediaId,
            tabId: activeTabId
          });
          if (res && res.ok) {
            showToast("Đã bắt đầu dịch trọn bộ phim (chạy ngầm)");
            await refreshTabState();
          } else {
            showToast((res && res.error) || "Không khởi chạy được dịch trọn bộ", true);
          }
        }
      });
    }

    el.btnOpenOptions.addEventListener("click", () => {
      try {
        chrome.runtime.openOptionsPage();
      } catch (_) {
        // Ignore
      }
    });

    window.setInterval(() => {
      refreshTabState().catch(() => {});
    }, 1500);
  }

  init().catch(() => {
    // Prevent uncaught promise rejections in popup
  });
})();
