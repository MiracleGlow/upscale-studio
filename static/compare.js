/**
 * Interactive Before/After comparison studio with synced Zoom & Pan.
 */
export class CompareStudio {
  constructor(els) {
    this.stage = els.stage;
    this.canvas = els.canvas;
    this.beforeClip = els.beforeClip;
    this.divider = els.divider;
    this.imgBefore = els.imgBefore;
    this.imgAfter = els.imgAfter;
    this.zoomReadout = els.zoomReadout;
    this.zoomButtons = els.zoomButtons;

    this.splitPct = 50;
    this.zoomMode = "fit"; // "fit" | number (1, 2, 4)
    this.scale = 1;
    this.panX = 0;
    this.panY = 0;
    this.naturalW = 0;
    this.naturalH = 0;

    this._draggingSplit = false;
    this._panning = false;
    this._panStartX = 0;
    this._panStartY = 0;

    this._bindEvents();
  }

  _bindEvents() {
    // Split handle drag
    this.divider.addEventListener("pointerdown", (e) => {
      e.stopPropagation();
      this._draggingSplit = true;
      this.divider.setPointerCapture(e.pointerId);
      this._updateSplitFromClientX(e.clientX);
    });

    this.divider.addEventListener("pointermove", (e) => {
      if (!this._draggingSplit) return;
      this._updateSplitFromClientX(e.clientX);
    });

    this.divider.addEventListener("pointerup", (e) => {
      this._draggingSplit = false;
      try { this.divider.releasePointerCapture(e.pointerId); } catch {}
    });

    // Keyboard accessibility for split slider
    this.divider.addEventListener("keydown", (e) => {
      if (e.key === "ArrowLeft") {
        e.preventDefault();
        this.setSplit(this.splitPct - 3);
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        this.setSplit(this.splitPct + 3);
      }
    });

    // Pan on stage drag
    this.stage.addEventListener("pointerdown", (e) => {
      if (e.target.closest("#compareDivider")) return;
      this._panning = true;
      this.stage.classList.add("panning");
      this.stage.setPointerCapture(e.pointerId);
      this._panStartX = e.clientX - this.panX;
      this._panStartY = e.clientY - this.panY;
    });

    this.stage.addEventListener("pointermove", (e) => {
      if (!this._panning) return;
      this.panX = e.clientX - this._panStartX;
      this.panY = e.clientY - this._panStartY;
      this._applyTransform();
    });

    this.stage.addEventListener("pointerup", (e) => {
      this._panning = false;
      this.stage.classList.remove("panning");
      try { this.stage.releasePointerCapture(e.pointerId); } catch {}
    });

    // Mouse wheel zoom around cursor
    this.stage.addEventListener("wheel", (e) => {
      e.preventDefault();
      if (!this.naturalW) return;
      const rect = this.stage.getBoundingClientRect();
      const cx = e.clientX - rect.left;
      const cy = e.clientY - rect.top;

      const factor = e.deltaY < 0 ? 1.18 : 0.85;
      const nextScale = Math.max(0.1, Math.min(8, this.scale * factor));
      const ratio = nextScale / this.scale;

      this.panX = cx - (cx - this.panX) * ratio;
      this.panY = cy - (cy - this.panY) * ratio;
      this.scale = nextScale;
      this.zoomMode = "custom";
      this._updateZoomUI();
      this._applyTransform();
    }, { passive: false });

    // Zoom toolbar buttons
    this.zoomButtons.forEach((btn) => {
      btn.addEventListener("click", () => {
        const z = btn.dataset.zoom;
        if (z === "fit") {
          this.fitToStage();
        } else {
          this.setZoomCentered(parseFloat(z));
        }
      });
    });

    window.addEventListener("resize", () => {
      if (this.zoomMode === "fit" && this.naturalW) {
        this.fitToStage();
      }
    });
  }

  loadImages(beforeUrl, afterUrl, outW, outH) {
    this.naturalW = outW;
    this.naturalH = outH;
    this.canvas.style.width = `${outW}px`;
    this.canvas.style.height = `${outH}px`;
    this.imgBefore.src = beforeUrl;
    this.imgAfter.src = afterUrl;
    this.setSplit(50);
    this.fitToStage();
  }

  fitToStage() {
    if (!this.naturalW || !this.naturalH) return;
    const rect = this.stage.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const s = Math.min(rect.width / this.naturalW, rect.height / this.naturalH) * 0.96;
    this.scale = s;
    this.panX = (rect.width - this.naturalW * s) / 2;
    this.panY = (rect.height - this.naturalH * s) / 2;
    this.zoomMode = "fit";
    this._updateZoomUI();
    this._applyTransform();
  }

  setZoomCentered(targetScale) {
    if (!this.naturalW || !this.naturalH) return;
    const rect = this.stage.getBoundingClientRect();
    const cx = rect.width / 2;
    const cy = rect.height / 2;
    const ratio = targetScale / this.scale;
    this.panX = cx - (cx - this.panX) * ratio;
    this.panY = cy - (cy - this.panY) * ratio;
    this.scale = targetScale;
    this.zoomMode = targetScale;
    this._updateZoomUI();
    this._applyTransform();
  }

  setSplit(pct) {
    this.splitPct = Math.max(0, Math.min(100, pct));
    this.divider.style.left = `${this.splitPct}%`;
    this.divider.setAttribute("aria-valuenow", String(Math.round(this.splitPct)));
    this._applyClip();
  }

  _updateSplitFromClientX(clientX) {
    const rect = this.stage.getBoundingClientRect();
    const pct = ((clientX - rect.left) / rect.width) * 100;
    this.setSplit(pct);
  }

  _applyTransform() {
    this.canvas.style.transform = `translate(${this.panX}px, ${this.panY}px) scale(${this.scale})`;
    this._applyClip();
  }

  _applyClip() {
    if (!this.naturalW || !this.scale) return;
    const rect = this.stage.getBoundingClientRect();
    const splitStageX = (this.splitPct / 100) * rect.width;
    const splitCanvasX = (splitStageX - this.panX) / this.scale;
    const rightCropPx = Math.max(0, Math.min(this.naturalW, this.naturalW - splitCanvasX));
    this.beforeClip.style.clipPath = `inset(0 ${rightCropPx}px 0 0)`;
  }

  _updateZoomUI() {
    this.zoomButtons.forEach((btn) => {
      const z = btn.dataset.zoom;
      const active = (z === "fit" && this.zoomMode === "fit") || (parseFloat(z) === this.zoomMode);
      btn.classList.toggle("active", active);
    });
    this.zoomReadout.textContent =
      this.zoomMode === "fit" ? `Fit (${Math.round(this.scale * 100)}%)` : `${Math.round(this.scale * 100)}%`;
  }
}
