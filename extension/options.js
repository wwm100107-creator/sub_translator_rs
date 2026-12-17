(() => {
  "use strict";

  const FALLBACK_WARNINGS = {
    local_gguf: {
      code: "LOCAL_GGUF_PRIVATE_UNCENSORED",
      severity: "info",
      title_vi: "AI GGUF cục bộ không kiểm duyệt (Riêng tư & Giàu ngữ cảnh)",
      message_vi:
        "Chạy hoàn toàn cục bộ bằng mô hình GGUF không kiểm duyệt (uncensored/abliterated), kết hợp bảng thuật ngữ nhân vật/đại từ xưng hô và cửa sổ ngữ cảnh trượt để dịch câu tiếng Việt trọn vẹn, giàu cảm xúc. Dữ liệu không rời khỏi máy của bạn.",
      title_en: "Local Uncensored GGUF AI (Private & Contextual)",
      message_en:
        "Runs privately on your local machine using an uncensored/abliterated GGUF model with your character/pronoun glossary and sliding-window context to produce polished, emotionally faithful Vietnamese subtitles. No dialogue leaves your machine."
    },
    user_llm_api: {
      code: "USER_LLM_API_CENSORSHIP_RATE_PRIVACY",
      severity: "warning",
      title_vi: "API LLM bên thứ ba: Cảnh báo kiểm duyệt, giới hạn tốc độ & quyền riêng tư",
      message_vi:
        "Cảnh báo khi dùng API LLM bên ngoài: (1) Bộ lọc an toàn / kiểm duyệt của nhà cung cấp có thể từ chối hoặc làm nhạt lời thoại nhạy cảm/kịch tính; (2) Giới hạn tốc độ API (rate limit) hoặc tăng độ trễ có thể làm chậm tiến trình đệm trước; (3) Quyền riêng tư dữ liệu bên ngoài — lời thoại và ngữ cảnh sẽ rời khỏi máy cục bộ để gửi tới máy chủ bên thứ ba.",
      title_en: "User LLM API: Safety Filters, Rate Limits & Data Privacy Warning",
      message_en:
        "Warning for external LLM APIs: (1) Provider safety filters and censorship may refuse or sanitize mature or dramatic dialogue; (2) API rate limits and latency spikes can stall lookahead buffering; (3) External data privacy risk — dialogue and context leave your local machine to the third-party provider."
    },
    traditional_mt: {
      code: "TRADITIONAL_MT_LITERAL_SOULLESS",
      severity: "warning",
      title_vi: "Dịch máy truyền thống (Không bị chặn — Dịch sát nghĩa, thiếu cảm xúc)",
      message_vi:
        "Lưu ý: Google Translate / DeepL KHÔNG bị chặn và vẫn luôn có thể chọn dùng, nhưng dịch word-by-word hoặc từng câu rời rạc không có ngữ cảnh nhân vật/mối quan hệ. Phụ đề tiếng Việt có thể dịch sát nghĩa, vô hồn, cứng nhắc, sai đại từ xưng hô hoặc tối nghĩa.",
      title_en: "Traditional MT Fallback (Not Blocked — Literal & Non-Contextual)",
      message_en:
        "Notice: Traditional MT (Google Translate / DeepL) is NOT blocked and remains selectable, but it translates word-by-word or in isolated sentences without character/relationship context. Vietnamese subtitles may be literal, soulless, stiff, use wrong pronouns, or become nonsensical."
    }
  };

  const el = {
    healthBadge: document.getElementById("opt-health-badge"),
    deviceBadge: document.getElementById("opt-device-badge"),
    serverUrl: document.getElementById("opt-server-url"),
    devicePref: document.getElementById("opt-device-pref"),
    btnApplyDevice: document.getElementById("btn-apply-device"),
    language: document.getElementById("opt-language"),
    fontSize: document.getElementById("opt-font-size"),
    enabled: document.getElementById("opt-enabled"),
    showSource: document.getElementById("opt-show-source"),
    activeTier: document.getElementById("opt-active-tier"),
    ggufModelId: document.getElementById("opt-gguf-model-id"),
    ggufCtx: document.getElementById("opt-gguf-ctx"),
    ggufPath: document.getElementById("opt-gguf-path"),
    ggufPrompt: document.getElementById("opt-gguf-prompt"),
    llmProvider: document.getElementById("opt-llm-provider"),
    llmModel: document.getElementById("opt-llm-model"),
    llmKey: document.getElementById("opt-llm-key"),
    llmBaseUrl: document.getElementById("opt-llm-baseurl"),
    mtProvider: document.getElementById("opt-mt-provider"),
    mtKey: document.getElementById("opt-mt-key"),
    mtBaseUrl: document.getElementById("opt-mt-baseurl"),
    btnSaveOptions: document.getElementById("btn-save-options"),
    btnClearCache: document.getElementById("btn-clear-cache"),
    saveStatus: document.getElementById("opt-save-status"),
    glossaryId: document.getElementById("opt-glossary-id"),
    btnLoadGlossary: document.getElementById("btn-load-glossary"),
    btnAddGlossaryRow: document.getElementById("btn-add-glossary-row"),
    btnSaveGlossary: document.getElementById("btn-save-glossary"),
    glossaryTbody: document.getElementById("glossary-tbody"),
    glossaryStatus: document.getElementById("opt-glossary-status")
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

  function showStatus(node, text, isError = false) {
    node.textContent = text;
    node.classList.remove("hidden", "error");
    if (isError) {
      node.classList.add("error");
    }
    window.setTimeout(() => {
      node.classList.add("hidden");
    }, 3500);
  }

  function renderWarningBox(containerId, warning) {
    const box = document.getElementById(containerId);
    if (!box || !warning) return;
    box.textContent = "";

    const header = document.createElement("div");
    header.className = "warning-header";

    const title = document.createElement("span");
    title.className = "warning-title";
    title.textContent = warning.title_vi || warning.title_en || "";

    const code = document.createElement("span");
    code.className = "warning-code";
    code.textContent = warning.code || "";

    header.appendChild(title);
    header.appendChild(code);

    const bodyVi = document.createElement("div");
    bodyVi.className = "warning-body";
    bodyVi.textContent = warning.message_vi || "";

    const bodyEn = document.createElement("div");
    bodyEn.className = "warning-body-en";
    bodyEn.textContent = warning.message_en || "";

    box.appendChild(header);
    box.appendChild(bodyVi);
    box.appendChild(bodyEn);
  }

  function renderHealth(res) {
    if (!res || !res.ok || !res.data) {
      el.healthBadge.textContent = "Server Offline";
      el.healthBadge.className = "badge offline";
      el.deviceBadge.textContent = "--";
      el.deviceBadge.className = "badge";
      return;
    }
    const h = res.data;
    el.healthBadge.textContent = h.warmed_up === false ? "Warming Up" : "Online";
    el.healthBadge.className = "badge ok";
    const dev = String(h.active_device || "cpu").toUpperCase();
    el.deviceBadge.textContent = dev;
    el.deviceBadge.className = dev === "CUDA" ? "badge cuda" : "badge cpu";
    if (h.device_preference) {
      el.devicePref.value = h.device_preference;
    }
  }

  function populateForm(s) {
    el.serverUrl.value = s.serverUrl || "http://127.0.0.1:8765";
    el.language.value = s.language || "ja";
    el.fontSize.value = s.fontSizePx || 20;
    el.enabled.checked = s.enabled !== false;
    el.showSource.checked = Boolean(s.showSourceLine);
    el.activeTier.value = s.tier || "local_gguf";
    el.glossaryId.value = s.glossaryId || "default";

    const gguf = s.localGguf || {};
    el.ggufModelId.value = gguf.model_id || "";
    el.ggufCtx.value = gguf.context_size || 4096;
    el.ggufPath.value = gguf.model_path || "";
    el.ggufPrompt.value = gguf.system_prompt_override || "";

    const llm = s.userLlmApi || {};
    el.llmProvider.value = llm.provider || "open_ai";
    el.llmModel.value = llm.model || "gpt-4o-mini";
    el.llmKey.value = llm.api_key || "";
    el.llmBaseUrl.value = llm.base_url || "";

    const mt = s.traditionalMt || {};
    el.mtProvider.value = mt.provider || "google";
    el.mtKey.value = mt.api_key || "";
    el.mtBaseUrl.value = mt.base_url || "";
  }

  function addGlossaryRow(entry = {}) {
    const tr = document.createElement("tr");

    const fields = [
      { key: "speaker", placeholder: "e.g. Tanaka", value: entry.speaker || "" },
      { key: "source_term", placeholder: "e.g. 先輩", value: entry.source_term || "" },
      { key: "target_pronoun_or_term", placeholder: "e.g. tiền bối / anh", value: entry.target_pronoun_or_term || "" },
      { key: "relationship_note", placeholder: "e.g. junior->senior warm polite", value: entry.relationship_note || "" }
    ];

    for (const f of fields) {
      const td = document.createElement("td");
      const input = document.createElement("input");
      input.type = "text";
      input.dataset.field = f.key;
      input.placeholder = f.placeholder;
      input.value = f.value;
      td.appendChild(input);
      tr.appendChild(td);
    }

    const tdAction = document.createElement("td");
    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "danger";
    delBtn.textContent = "Remove";
    delBtn.addEventListener("click", () => {
      tr.remove();
    });
    tdAction.appendChild(delBtn);
    tr.appendChild(tdAction);

    el.glossaryTbody.appendChild(tr);
  }

  function collectGlossaryEntries() {
    const rows = Array.from(el.glossaryTbody.querySelectorAll("tr"));
    const entries = [];
    for (const row of rows) {
      const getVal = (field) => {
        const inp = row.querySelector(`input[data-field="${field}"]`);
        return inp ? inp.value.trim() : "";
      };
      const sourceTerm = getVal("source_term");
      const targetTerm = getVal("target_pronoun_or_term");
      if (!sourceTerm || !targetTerm) {
        continue;
      }
      const speaker = getVal("speaker");
      const note = getVal("relationship_note");
      entries.push({
        speaker: speaker || null,
        source_term: sourceTerm,
        target_pronoun_or_term: targetTerm,
        relationship_note: note || null
      });
    }
    return entries;
  }

  async function loadGlossary() {
    const id = el.glossaryId.value.trim() || "default";
    const res = await sendBg({ type: "GET_GLOSSARY", id });
    el.glossaryTbody.textContent = "";
    if (res && res.ok && res.data && Array.isArray(res.data.entries)) {
      if (res.data.entries.length === 0) {
        addGlossaryRow();
      } else {
        for (const entry of res.data.entries) {
          addGlossaryRow(entry);
        }
      }
      showStatus(el.glossaryStatus, `Loaded ${res.data.entries.length} entries for "${id}"`);
    } else {
      addGlossaryRow({
        speaker: "",
        source_term: "先輩",
        target_pronoun_or_term: "tiền bối / anh",
        relationship_note: "junior->senior male, warm polite"
      });
      if (res && res.status && res.status !== 404) {
        showStatus(el.glossaryStatus, res.error || "Could not load glossary from server", true);
      }
    }
  }

  async function saveGlossary() {
    const id = el.glossaryId.value.trim() || "default";
    const entries = collectGlossaryEntries();
    await sendBg({ type: "SAVE_SETTINGS", settings: { glossaryId: id } });
    const res = await sendBg({ type: "PUT_GLOSSARY", id, entries });
    if (res && res.ok) {
      showStatus(el.glossaryStatus, `Saved ${entries.length} glossary entries to "${id}"`);
    } else {
      showStatus(el.glossaryStatus, (res && res.error) || "Failed to save glossary", true);
    }
  }

  async function saveAllOptions() {
    const patch = {
      serverUrl: el.serverUrl.value.trim() || "http://127.0.0.1:8765",
      language: el.language.value || "ja",
      fontSizePx: Math.max(12, Math.min(44, Number(el.fontSize.value) || 20)),
      enabled: el.enabled.checked,
      showSourceLine: el.showSource.checked,
      tier: el.activeTier.value || "local_gguf",
      glossaryId: el.glossaryId.value.trim() || "default",
      localGguf: {
        model_id: el.ggufModelId.value.trim(),
        context_size: Math.max(512, Number(el.ggufCtx.value) || 4096),
        model_path: el.ggufPath.value.trim(),
        system_prompt_override: el.ggufPrompt.value.trim()
      },
      userLlmApi: {
        provider: el.llmProvider.value || "open_ai",
        model: el.llmModel.value.trim() || "gpt-4o-mini",
        api_key: el.llmKey.value.trim(),
        base_url: el.llmBaseUrl.value.trim()
      },
      traditionalMt: {
        provider: el.mtProvider.value || "google",
        api_key: el.mtKey.value.trim(),
        base_url: el.mtBaseUrl.value.trim()
      }
    };

    const res = await sendBg({ type: "SAVE_SETTINGS", settings: patch });
    if (res && res.ok) {
      showStatus(el.saveStatus, "All settings saved and broadcast to open tabs.");
      const healthRes = await sendBg({ type: "GET_HEALTH" });
      renderHealth(healthRes);
    } else {
      showStatus(el.saveStatus, (res && res.error) || "Failed to save settings", true);
    }
  }

  async function init() {
    const [settingsRes, healthRes, tiersRes] = await Promise.all([
      sendBg({ type: "GET_SETTINGS" }),
      sendBg({ type: "GET_HEALTH" }),
      sendBg({ type: "GET_TIERS" })
    ]);

    if (settingsRes && settingsRes.ok && settingsRes.data) {
      populateForm(settingsRes.data);
    }
    renderHealth(healthRes);

    const warnings = { ...FALLBACK_WARNINGS };
    if (tiersRes && tiersRes.ok && tiersRes.data && Array.isArray(tiersRes.data.tiers)) {
      for (const t of tiersRes.data.tiers) {
        if (t && t.id && t.warning) {
          warnings[t.id] = t.warning;
        }
      }
    }
    renderWarningBox("warn-local_gguf", warnings.local_gguf);
    renderWarningBox("warn-user_llm_api", warnings.user_llm_api);
    renderWarningBox("warn-traditional_mt", warnings.traditional_mt);

    await loadGlossary();

    el.btnSaveOptions.addEventListener("click", saveAllOptions);
    el.btnApplyDevice.addEventListener("click", async () => {
      const pref = el.devicePref.value || "auto";
      const res = await sendBg({ type: "SET_DEVICE", preference: pref });
      if (res && res.ok) {
        showStatus(el.saveStatus, `Device preference switched to "${pref}"`);
        const h = await sendBg({ type: "GET_HEALTH" });
        renderHealth(h);
      } else {
        showStatus(el.saveStatus, (res && res.error) || "Failed to switch device", true);
      }
    });
    el.btnClearCache.addEventListener("click", async () => {
      const res = await sendBg({ type: "CLEAR_CACHE" });
      if (res && res.ok) {
        showStatus(el.saveStatus, "Server subtitle cache cleared.");
      } else {
        showStatus(el.saveStatus, (res && res.error) || "Failed to clear cache", true);
      }
    });

    el.btnLoadGlossary.addEventListener("click", loadGlossary);
    el.btnAddGlossaryRow.addEventListener("click", () => addGlossaryRow());
    el.btnSaveGlossary.addEventListener("click", saveGlossary);
  }

  init().catch(() => {
    // Prevent unhandled rejections on options page
  });
})();
