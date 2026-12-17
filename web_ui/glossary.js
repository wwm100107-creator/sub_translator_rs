import { deleteGlossary, getGlossary, putGlossary } from "./api.js";

/**
 * Character & Pronoun Glossary Editor controller.
 * Persists GlossaryEntry[] via GET/PUT/DELETE /api/v1/glossary/{id}.
 */
export class GlossaryController {
  /**
   * @param {object} opts
   * @param {HTMLInputElement | null} opts.glossaryIdInput
   * @param {HTMLElement | null} opts.listEl
   * @param {HTMLInputElement | null} opts.speakerInput
   * @param {HTMLInputElement | null} opts.sourceTermInput
   * @param {HTMLInputElement | null} opts.targetTermInput
   * @param {HTMLInputElement | null} opts.noteInput
   * @param {HTMLButtonElement | null} opts.addBtn
   * @param {HTMLButtonElement | null} opts.loadBtn
   * @param {HTMLButtonElement | null} opts.saveBtn
   * @param {HTMLButtonElement | null} opts.deleteBtn
   * @param {HTMLElement | null} opts.statusEl
   * @param {(glossaryId: string, entries: Array) => void} [opts.onGlossaryChanged]
   */
  constructor(opts) {
    this.els = opts;
    this.glossaryId = (opts.glossaryIdInput && opts.glossaryIdInput.value.trim()) || "default";
    this.entries = [];
    this.editingIndex = -1;
    this.confirmDeleteArmed = false;
    this.confirmDeleteTimer = null;
    this.onGlossaryChanged = opts.onGlossaryChanged || (() => {});

    this.bindEvents();
  }

  getGlossaryId() {
    const val = this.els.glossaryIdInput ? this.els.glossaryIdInput.value.trim() : "";
    return val || "default";
  }

  setStatus(message, tone = "muted") {
    const el = this.els.statusEl;
    if (!el) return;
    el.textContent = message;
    el.dataset.tone = tone;
  }

  bindEvents() {
    const { addBtn, loadBtn, saveBtn, deleteBtn, glossaryIdInput } = this.els;

    if (addBtn) {
      addBtn.addEventListener("click", () => {
        this.handleAddOrUpdate();
      });
    }

    if (loadBtn) {
      loadBtn.addEventListener("click", () => {
        this.load(this.getGlossaryId());
      });
    }

    if (saveBtn) {
      saveBtn.addEventListener("click", () => {
        this.save();
      });
    }

    if (deleteBtn) {
      deleteBtn.addEventListener("click", () => {
        this.handleDeleteGlossary();
      });
    }

    if (glossaryIdInput) {
      glossaryIdInput.addEventListener("keydown", (evt) => {
        if (evt.key === "Enter") {
          evt.preventDefault();
          this.load(this.getGlossaryId());
        }
      });
    }
  }

  async load(id = "default") {
    const targetId = (id || "default").trim() || "default";
    this.glossaryId = targetId;
    if (this.els.glossaryIdInput) {
      this.els.glossaryIdInput.value = targetId;
    }

    this.setStatus(`Loading "${targetId}"...`, "muted");
    try {
      const doc = await getGlossary(targetId);
      this.entries = Array.isArray(doc && doc.entries) ? doc.entries : [];
      this.editingIndex = -1;
      this.resetForm();
      this.render();
      this.setStatus(
        `Loaded ${this.entries.length} entr${this.entries.length === 1 ? "y" : "ies"} for "${targetId}".`,
        "ok"
      );
    } catch (err) {
      if (err && err.status === 404) {
        this.entries = [];
        this.render();
        this.setStatus(`New glossary "${targetId}" (not saved yet).`, "muted");
      } else {
        this.render();
        this.setStatus(
          `Could not load glossary: ${(err && err.message) || "Server offline"}`,
          "warn"
        );
      }
    }
  }

  async save() {
    const targetId = this.getGlossaryId();
    this.glossaryId = targetId;
    this.setStatus(`Saving "${targetId}"...`, "muted");
    try {
      const doc = await putGlossary(targetId, this.entries);
      this.entries = Array.isArray(doc && doc.entries) ? doc.entries : this.entries;
      this.render();
      this.setStatus(`Saved ${this.entries.length} glossary entries to "${targetId}".`, "ok");
      this.onGlossaryChanged(targetId, this.entries);
    } catch (err) {
      this.setStatus(`Save failed: ${(err && err.message) || "Unknown error"}`, "error");
    }
  }

  async handleDeleteGlossary() {
    const btn = this.els.deleteBtn;
    if (!this.confirmDeleteArmed) {
      this.confirmDeleteArmed = true;
      if (btn) btn.textContent = "Confirm Clear";
      this.setStatus("Click 'Confirm Clear' again within 4s to delete glossary.", "warn");
      if (this.confirmDeleteTimer) clearTimeout(this.confirmDeleteTimer);
      this.confirmDeleteTimer = setTimeout(() => {
        this.confirmDeleteArmed = false;
        if (btn) btn.textContent = "Delete Glossary";
      }, 4000);
      return;
    }

    this.confirmDeleteArmed = false;
    if (this.confirmDeleteTimer) {
      clearTimeout(this.confirmDeleteTimer);
      this.confirmDeleteTimer = null;
    }
    if (btn) btn.textContent = "Delete Glossary";

    const targetId = this.getGlossaryId();
    try {
      await deleteGlossary(targetId);
      this.entries = [];
      this.editingIndex = -1;
      this.resetForm();
      this.render();
      this.setStatus(`Deleted glossary "${targetId}".`, "ok");
      this.onGlossaryChanged(targetId, this.entries);
    } catch (err) {
      this.setStatus(`Delete failed: ${(err && err.message) || "Unknown error"}`, "error");
    }
  }

  handleAddOrUpdate() {
    const speaker = this.els.speakerInput ? this.els.speakerInput.value.trim() : "";
    const sourceTerm = this.els.sourceTermInput ? this.els.sourceTermInput.value.trim() : "";
    const targetTerm = this.els.targetTermInput ? this.els.targetTermInput.value.trim() : "";
    const note = this.els.noteInput ? this.els.noteInput.value.trim() : "";

    if (!sourceTerm || !targetTerm) {
      this.setStatus("Both Source Term and Vietnamese Pronoun/Term are required.", "warn");
      return;
    }

    const entry = {
      speaker: speaker || null,
      source_term: sourceTerm,
      target_pronoun_or_term: targetTerm,
      relationship_note: note || null,
    };

    if (this.editingIndex >= 0 && this.editingIndex < this.entries.length) {
      this.entries[this.editingIndex] = entry;
      this.editingIndex = -1;
      if (this.els.addBtn) this.els.addBtn.textContent = "Add Entry";
    } else {
      this.entries.push(entry);
    }

    this.resetForm();
    this.render();
    this.save();
  }

  startEdit(index) {
    const entry = this.entries[index];
    if (!entry) return;
    this.editingIndex = index;
    if (this.els.speakerInput) this.els.speakerInput.value = entry.speaker || "";
    if (this.els.sourceTermInput) this.els.sourceTermInput.value = entry.source_term || "";
    if (this.els.targetTermInput) this.els.targetTermInput.value = entry.target_pronoun_or_term || "";
    if (this.els.noteInput) this.els.noteInput.value = entry.relationship_note || "";
    if (this.els.addBtn) this.els.addBtn.textContent = "Update Entry";
    this.setStatus(`Editing entry #${index + 1}. Click Update Entry to save.`, "muted");
  }

  removeEntry(index) {
    if (index < 0 || index >= this.entries.length) return;
    this.entries.splice(index, 1);
    if (this.editingIndex === index) {
      this.editingIndex = -1;
      this.resetForm();
    } else if (this.editingIndex > index) {
      this.editingIndex -= 1;
    }
    this.render();
    this.save();
  }

  resetForm() {
    if (this.els.speakerInput) this.els.speakerInput.value = "";
    if (this.els.sourceTermInput) this.els.sourceTermInput.value = "";
    if (this.els.targetTermInput) this.els.targetTermInput.value = "";
    if (this.els.noteInput) this.els.noteInput.value = "";
    if (this.els.addBtn) this.els.addBtn.textContent = "Add Entry";
  }

  render() {
    const listEl = this.els.listEl;
    if (!listEl) return;

    while (listEl.firstChild) {
      listEl.removeChild(listEl.firstChild);
    }

    if (this.entries.length === 0) {
      const empty = document.createElement("div");
      empty.className = "empty-state";
      empty.textContent =
        "No glossary rules yet. Add Japanese/source names, honorifics (e.g. 先輩 -> tiền bối / anh), and relationship notes.";
      listEl.appendChild(empty);
      return;
    }

    this.entries.forEach((entry, idx) => {
      const row = document.createElement("div");
      row.className = "glossary-row";
      row.dataset.index = String(idx);

      const main = document.createElement("div");
      main.className = "glossary-row-main";

      const termLine = document.createElement("div");
      termLine.className = "glossary-terms";

      const srcSpan = document.createElement("span");
      srcSpan.className = "glossary-source";
      srcSpan.textContent = entry.source_term;

      const arrowSpan = document.createElement("span");
      arrowSpan.className = "glossary-arrow";
      arrowSpan.textContent = "→";

      const tgtSpan = document.createElement("span");
      tgtSpan.className = "glossary-target";
      tgtSpan.textContent = entry.target_pronoun_or_term;

      termLine.appendChild(srcSpan);
      termLine.appendChild(arrowSpan);
      termLine.appendChild(tgtSpan);
      main.appendChild(termLine);

      const metaParts = [];
      if (entry.speaker) metaParts.push(`Speaker: ${entry.speaker}`);
      if (entry.relationship_note) metaParts.push(entry.relationship_note);
      if (metaParts.length > 0) {
        const meta = document.createElement("div");
        meta.className = "glossary-meta";
        meta.textContent = metaParts.join(" · ");
        main.appendChild(meta);
      }

      const actions = document.createElement("div");
      actions.className = "glossary-actions";

      const editBtn = document.createElement("button");
      editBtn.type = "button";
      editBtn.className = "btn-mini";
      editBtn.textContent = "Edit";
      editBtn.addEventListener("click", () => this.startEdit(idx));

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "btn-mini btn-mini-danger";
      delBtn.textContent = "Remove";
      delBtn.addEventListener("click", () => this.removeEntry(idx));

      actions.appendChild(editBtn);
      actions.appendChild(delBtn);

      row.appendChild(main);
      row.appendChild(actions);
      listEl.appendChild(row);
    });
  }
}
