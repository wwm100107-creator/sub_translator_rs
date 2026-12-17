/**
 * Live synchronized subtitle overlay renderer for the local video stage.
 * Uses safe DOM textContent updates (zero innerHTML XSS risk).
 */

export class SubtitleOverlay {
  /**
   * @param {object} opts
   * @param {HTMLElement | null} opts.container
   * @param {HTMLElement | null} opts.primaryEl
   * @param {HTMLElement | null} opts.sourceEl
   * @param {HTMLElement | null} opts.badgeEl
   */
  constructor({ container, primaryEl, sourceEl, badgeEl }) {
    this.container = container || null;
    this.primaryEl = primaryEl || null;
    this.sourceEl = sourceEl || null;
    this.badgeEl = badgeEl || null;

    this.enabled = true;
    this.showSource = false;
    this.fontSize = "md"; // sm | md | lg | xl
    this.lastRenderKey = "";
  }

  setEnabled(enabled) {
    this.enabled = Boolean(enabled);
    if (this.container) {
      this.container.classList.toggle("is-hidden", !this.enabled);
    }
    this.lastRenderKey = "";
  }

  setShowSource(showSource) {
    this.showSource = Boolean(showSource);
    this.lastRenderKey = "";
  }

  setFontSize(size) {
    const valid = ["sm", "md", "lg", "xl"].includes(size) ? size : "md";
    this.fontSize = valid;
    if (this.container) {
      this.container.classList.remove("size-sm", "size-md", "size-lg", "size-xl");
      this.container.classList.add(`size-${valid}`);
    }
  }

  /**
   * Finds all active cues matching `start_ms <= tMs <= end_ms`.
   * Finalized cues (`!is_partial`) take precedence over partial cues.
   */
  static findActiveCues(cues, positionMs) {
    if (!Array.isArray(cues) || cues.length === 0) return [];
    const t = Math.max(0, Math.floor(positionMs));
    const active = cues.filter(
      (cue) =>
        cue &&
        typeof cue.start_ms === "number" &&
        typeof cue.end_ms === "number" &&
        cue.start_ms <= t &&
        t <= cue.end_ms
    );

    active.sort((a, b) => {
      if (Boolean(a.is_partial) !== Boolean(b.is_partial)) {
        return a.is_partial ? 1 : -1;
      }
      return a.start_ms - b.start_ms;
    });
    return active;
  }

  renderAt(cues, positionMs) {
    if (!this.container || !this.primaryEl) return null;

    if (!this.enabled) {
      this.container.classList.add("is-empty");
      return null;
    }

    const activeCues = SubtitleOverlay.findActiveCues(cues, positionMs);
    if (activeCues.length === 0) {
      if (this.lastRenderKey !== "__EMPTY__") {
        this.lastRenderKey = "__EMPTY__";
        this.container.classList.add("is-empty");
        this.primaryEl.textContent = "";
        if (this.sourceEl) {
          this.sourceEl.textContent = "";
          this.sourceEl.classList.add("is-hidden");
        }
        if (this.badgeEl) {
          this.badgeEl.textContent = "";
          this.badgeEl.classList.add("is-hidden");
        }
      }
      return null;
    }

    const primaryCue = activeCues[0];
    const translatedLines = activeCues
      .map((c) => (c.translated_text || "").trim())
      .filter(Boolean);
    const sourceLines = activeCues
      .map((c) => (c.source_text || "").trim())
      .filter(Boolean);

    const primaryText = translatedLines.join("\n");
    const sourceText = this.showSource ? sourceLines.join(" / ") : "";
    const partialTag = primaryCue.is_partial ? "Draft" : "";
    const renderKey = `${primaryCue.id}|${primaryText}|${sourceText}|${partialTag}|${this.showSource}`;

    if (renderKey === this.lastRenderKey) {
      return primaryCue;
    }
    this.lastRenderKey = renderKey;

    this.container.classList.remove("is-empty");
    this.primaryEl.textContent = primaryText || sourceText || "";

    if (this.sourceEl) {
      if (this.showSource && sourceText && sourceText !== primaryText) {
        this.sourceEl.textContent = sourceText;
        this.sourceEl.classList.remove("is-hidden");
      } else {
        this.sourceEl.textContent = "";
        this.sourceEl.classList.add("is-hidden");
      }
    }

    if (this.badgeEl) {
      if (primaryCue.is_partial) {
        this.badgeEl.textContent = "LIVE";
        this.badgeEl.classList.remove("is-hidden");
      } else {
        this.badgeEl.textContent = "";
        this.badgeEl.classList.add("is-hidden");
      }
    }

    return primaryCue;
  }

  clear() {
    this.lastRenderKey = "";
    if (this.container) this.container.classList.add("is-empty");
    if (this.primaryEl) this.primaryEl.textContent = "";
    if (this.sourceEl) {
      this.sourceEl.textContent = "";
      this.sourceEl.classList.add("is-hidden");
    }
    if (this.badgeEl) {
      this.badgeEl.textContent = "";
      this.badgeEl.classList.add("is-hidden");
    }
  }
}
