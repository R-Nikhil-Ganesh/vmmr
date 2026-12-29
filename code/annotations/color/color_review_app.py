#!/usr/bin/env python3
"""
Clean local web frontend for reviewing Qwen3-VL color classifications grouped by color.

Features:
  - Zero extra dependencies (uses Python stdlib http.server + pandas).
  - Auto-loads `missing_external_annotated.csv` or `parity_check_results.csv`
    (switchable via dropdown or `--csv`).
  - Groups images cleanly by predicted color (13 classes) with swatch dots, counts,
    confidence badges, disagreement highlights (when `base_color` exists), and
    "lowest confidence first" sorting for fast mislabel hunting.
  - Native `<dialog>` lightbox with keyboard navigation (ArrowLeft/ArrowRight, F to flag,
    Esc to close) and optional label correction persisted to `review_flags.json`.
  - Exports flagged/corrected rows as CSV (`/api/export`).

Usage:
  /home/researchadmin/Econ-n/repo-clone/pt-env/bin/python \
    code/annotations/color/color_review_app.py --port 8765
"""

import argparse
import csv
import io
import json
import mimetypes
import os
import sys
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
MOBILENET_DIR = SCRIPT_DIR.parent.parent
if str(MOBILENET_DIR) not in sys.path:
    sys.path.insert(0, str(MOBILENET_DIR))

import paths

COLORS = [
    "white", "black", "silver", "gray", "red", "blue",
    "green", "yellow", "orange", "brown", "beige", "gold", "other",
]
COLOR_SWATCHES = {
    "white": "#f8fafc",
    "black": "#0f172a",
    "silver": "#cbd5e1",
    "gray": "#64748b",
    "red": "#ef4444",
    "blue": "#3b82f6",
    "green": "#22c55e",
    "yellow": "#eab308",
    "orange": "#f97316",
    "brown": "#92400e",
    "beige": "#d6c5a3",
    "gold": "#d4af37",
    "other": "#a855f7",
}

DEFAULT_DATA_DIR = Path(paths.ANNOT_OUT_DIR) / "annotation_run4_external_complete"
EXT_IMG_DIR = Path(paths.EXT_DATASETS_DIR).resolve()
PLOTLY_JS_CANDIDATES = [
    Path(paths.ANNOT_OUT_DIR) / "annotation_run3_letters" / "plotly.min.js",
    Path(paths.ANNOT_OUT_DIR) / "annotation_run2" / "plotly.min.js",
    Path(paths.ARCHIVE_DIR) / "mobilenet_archive" / "annotation" / "plotly.min.js",
]
# Clean 2D anchor positions: chromatic colors around outer ring, neutrals nicely spaced near top/center
CLUSTER_ANCHORS = {
    "white":  (0.00, 1.35),
    "silver": (-0.65, 0.72),
    "gray":   (0.00, 0.25),
    "black":  (0.68, 0.68),
    "red":    (-1.45, -0.35),
    "orange": (-1.15, -1.05),
    "yellow": (-0.45, -1.42),
    "gold":   (0.20, -1.15),
    "beige":  (0.25, -0.45),
    "brown":  (0.88, -1.08),
    "green":  (1.38, -0.40),
    "blue":   (1.25, 0.45),
    "other":  (-1.32, 0.48),
}


def resolve_image_path(raw_p: str, base_dir: Path) -> Optional[Path]:
    p = str(raw_p).strip()
    if not p:
        return None
    if os.path.isabs(p):
        cand = Path(p).resolve()
    elif "/external_resized_512/" in p:
        cand = (base_dir / p.split("/external_resized_512/", 1)[1].lstrip("/")).resolve()
    else:
        cand = (base_dir / p.lstrip("/")).resolve()
    try:
        cand.relative_to(base_dir)
    except ValueError:
        return None
    return cand if cand.is_file() else None


class ReviewState:
    def __init__(self, data_dir: Path, initial_csv: Optional[Path], base_img_dir: Path):
        self.data_dir = data_dir.resolve()
        self.base_img_dir = base_img_dir.resolve()
        self.flags_path = self.data_dir / "color_manual_corrections.json"
        self.csv_path = self._pick_csv(initial_csv)
        self.flags: Dict[str, dict] = self._load_flags()
        self.df_cache: pd.DataFrame = pd.DataFrame()
        self.df_mtime: float = -1.0
        self.df_csv_path: Optional[Path] = None
        self.probs_cache: Optional[pd.DataFrame] = None
        self.probs_mtime: float = -1.0
        self.probs_path: Optional[Path] = self._pick_probs_csv()

    def _pick_probs_csv(self) -> Optional[Path]:
        for name in ("probs_ext_lt98_31k_qwen30b.csv", "probs_pm_lt75_45k_qwen30b.csv", "probs_ext_212k_qwen8b.csv"):
            p = self.data_dir / name
            if p.is_file():
                return p.resolve()
        cands = sorted(self.data_dir.glob("*probs*.csv"))
        return cands[0].resolve() if cands else None

    def list_probs_csvs(self) -> List[str]:
        if not self.data_dir.is_dir():
            return []
        return sorted(p.name for p in self.data_dir.glob("*probs*.csv"))

    def set_probs_csv(self, name: str) -> bool:
        cand = (self.data_dir / Path(name).name).resolve()
        try:
            cand.relative_to(self.data_dir)
        except ValueError:
            return False
        if not cand.is_file():
            return False
        self.probs_path = cand
        self.probs_cache = None
        self.probs_mtime = -1.0
        return True

    def _pick_csv(self, explicit: Optional[Path]) -> Optional[Path]:
        if explicit is not None and explicit.is_file():
            return explicit.resolve()
        for name in ("annotations_color_complete.csv", "missing_external_annotated.csv", "parity_check_results.csv", "annotations.csv"):
            p = self.data_dir / name
            if p.is_file():
                return p.resolve()
        return None

    def list_csvs(self) -> List[str]:
        if not self.data_dir.is_dir():
            return []
        return sorted(
            p.name for p in self.data_dir.glob("*.csv")
            if "probs" not in p.name
        )

    def _load_flags(self) -> Dict[str, dict]:
        if self.flags_path.is_file():
            try:
                return json.loads(self.flags_path.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    def save_flag(self, path: str, flagged: bool, corrected_color: Optional[str] = None, note: str = ""):
        if not flagged and not corrected_color and not note:
            self.flags.pop(path, None)
        else:
            self.flags[path] = {
                "flagged": bool(flagged),
                "corrected_color": corrected_color or "",
                "note": note or "",
            }
        self.flags_path.parent.mkdir(parents=True, exist_ok=True)
        self.flags_path.write_text(json.dumps(self.flags, indent=2), encoding="utf-8")

    def set_csv(self, name: str) -> bool:
        cand = (self.data_dir / Path(name).name).resolve()
        try:
            cand.relative_to(self.data_dir)
        except ValueError:
            return False
        if not cand.is_file():
            return False
        self.csv_path = cand
        return True

    def load_df(self, force: bool = False) -> pd.DataFrame:
        if self.csv_path is None or not self.csv_path.is_file():
            return pd.DataFrame()
        mtime = self.csv_path.stat().st_mtime
        if not force and self.df_csv_path == self.csv_path and self.df_mtime == mtime:
            return self.df_cache

        df = pd.read_csv(self.csv_path, low_memory=False)
        # Normalize column names across parity_check_results.csv and missing_external_annotated.csv
        if "vllm_color" in df.columns and "color" not in df.columns:
            df = df.rename(columns={"vllm_color": "color", "vllm_conf": "color_conf"})
        if "color" in df.columns:
            df["color"] = df["color"].astype(str).str.strip().str.lower()
        if "color_conf" in df.columns:
            df["color_conf"] = pd.to_numeric(df["color_conf"], errors="coerce").fillna(0.0)
        else:
            df["color_conf"] = 1.0
        if "option_mass" in df.columns:
            df["option_mass"] = pd.to_numeric(df["option_mass"], errors="coerce").fillna(1.0)
        else:
            df["option_mass"] = 1.0
        if "source" not in df.columns:
            df["source"] = "external"
        if "base_color" in df.columns:
            df["base_color"] = df["base_color"].astype(str).str.strip().str.lower()
            df["agree"] = df["base_color"] == df["color"]
        else:
            df["base_color"] = ""
            df["agree"] = True

        self.df_cache = df
        self.df_mtime = mtime
        self.df_csv_path = self.csv_path
        return df

    def load_probs(self) -> pd.DataFrame:
        if self.probs_path is None or not self.probs_path.is_file():
            return pd.DataFrame()
        mtime = self.probs_path.stat().st_mtime
        if self.probs_cache is not None and self.probs_mtime == mtime:
            return self.probs_cache
        import numpy as np
        df = pd.read_csv(self.probs_path, low_memory=False)
        pcols = [f"p_{c}" for c in COLORS]
        P = df[pcols].to_numpy(dtype=np.float32)
        pred_idx = P.argmax(axis=1)
        df["color"] = [COLORS[i] for i in pred_idx]
        df["color_conf"] = P.max(axis=1)

        anchors = np.array([CLUSTER_ANCHORS[c] for c in COLORS], dtype=np.float32)
        xy = P @ anchors  # (N, 2) simplex projection: ambiguous points sit on bridges!
        rng = np.random.default_rng(42)
        # Tight deterministic jitter inside clusters so points form visible clouds without blurring bridges
        ang = rng.uniform(0, 2 * np.pi, size=len(df))
        rad = np.sqrt(rng.uniform(0, 1, size=len(df))) * 0.16
        df["x"] = (xy[:, 0] + np.cos(ang) * rad).astype(np.float32)
        df["y"] = (xy[:, 1] + np.sin(ang) * rad).astype(np.float32)

        # Runner-up color & prob for fast hover tooltips
        part = np.argpartition(-P, 1, axis=1)
        top2_idx = part[:, :2]
        # Ensure sorted order [top1, top2]
        s0 = P[np.arange(len(df)), top2_idx[:, 0]]
        s1 = P[np.arange(len(df)), top2_idx[:, 1]]
        swap = s1 > s0
        r2_idx = np.where(swap, top2_idx[:, 0], top2_idx[:, 1])
        r2_prob = np.where(swap, s0, s1)
        df["second_color"] = [COLORS[i] for i in r2_idx]
        df["second_prob"] = r2_prob.astype(np.float32)

        self.probs_cache = df
        self.probs_mtime = mtime
        return df


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Color Classification Review</title>
  <style>
    :root {
      --bg: #0b1020;
      --surface: #131a2e;
      --surface-2: #1a233d;
      --border: #263254;
      --text: #e2e8f0;
      --muted: #94a3b8;
      --accent: #60a5fa;
      --danger: #f87171;
      --warn: #fbbf24;
      --ok: #34d399;
      --radius: 12px;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.4;
    }
    header {
      position: sticky;
      top: 0;
      z-index: 20;
      background: rgba(11, 16, 32, 0.94);
      backdrop-filter: blur(10px);
      border-bottom: 1px solid var(--border);
      padding: 12px 20px;
    }
    .header-top {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 10px;
    }
    .title {
      display: flex;
      align-items: center;
      gap: 10px;
      font-size: 1.05rem;
      font-weight: 700;
      letter-spacing: -0.01em;
    }
    .stats {
      display: flex;
      gap: 14px;
      font-size: 0.85rem;
      color: var(--muted);
    }
    .stats strong { color: var(--text); }
    .controls {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
    }
    select, input[type="search"], button {
      background: var(--surface);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 6px 10px;
      font-size: 0.84rem;
      font-family: inherit;
    }
    input[type="search"] { width: 200px; }
    button {
      cursor: pointer;
      transition: background 0.12s ease, border-color 0.12s ease;
    }
    button:hover { background: var(--surface-2); border-color: #3b4c7a; }
    button.primary { background: #1d4ed8; border-color: #2563eb; }
    button.primary:hover { background: #2563eb; }
    .conf-control {
      display: flex;
      align-items: center;
      gap: 6px;
      font-size: 0.82rem;
      color: var(--muted);
      padding: 0 6px;
    }
    .color-bar {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin-top: 10px;
    }
    .color-pill {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 5px 10px;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--text);
      font-size: 0.8rem;
      cursor: pointer;
      user-select: none;
    }
    .color-pill.active {
      border-color: var(--accent);
      background: rgba(96, 165, 250, 0.16);
      font-weight: 600;
    }
    .dot {
      width: 11px;
      height: 11px;
      border-radius: 50%;
      border: 1px solid rgba(255,255,255,0.35);
      flex-shrink: 0;
    }
    .pill-count { color: var(--muted); font-variant-numeric: tabular-nums; }
    main {
      padding: 18px 20px 60px;
      max-width: 1800px;
      margin: 0 auto;
    }
    .group-section {
      margin-bottom: 26px;
    }
    .group-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 8px 12px;
      border-radius: 10px;
      background: var(--surface);
      border: 1px solid var(--border);
      margin-bottom: 12px;
      cursor: pointer;
    }
    .group-title {
      display: flex;
      align-items: center;
      gap: 10px;
      font-weight: 650;
      text-transform: capitalize;
    }
    .grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(195px, 1fr));
      gap: 12px;
    }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      overflow: hidden;
      display: flex;
      flex-direction: column;
      transition: transform 0.1s ease, border-color 0.12s ease;
    }
    .card:hover { transform: translateY(-1px); border-color: #3e5287; }
    .card.disagree { border-color: var(--warn); box-shadow: 0 0 0 1px rgba(251,191,36,0.25) inset; }
    .card.flagged { border-color: var(--danger); box-shadow: 0 0 0 1px rgba(248,113,113,0.35) inset; }
    .thumb-wrap {
      position: relative;
      aspect-ratio: 1 / 1;
      background: #060913;
      cursor: pointer;
      overflow: hidden;
    }
    .thumb-wrap img {
      width: 100%;
      height: 100%;
      object-fit: cover;
      display: block;
    }
    .conf-badge {
      position: absolute;
      top: 8px;
      right: 8px;
      padding: 2px 7px;
      border-radius: 999px;
      font-size: 0.72rem;
      font-weight: 700;
      font-variant-numeric: tabular-nums;
      background: rgba(11, 16, 32, 0.85);
      border: 1px solid rgba(255,255,255,0.14);
    }
    .conf-hi { color: var(--ok); }
    .conf-mid { color: var(--warn); }
    .conf-lo { color: var(--danger); }
    .card-body {
      padding: 8px 10px 10px;
      display: flex;
      flex-direction: column;
      gap: 6px;
      font-size: 0.78rem;
    }
    .row-top {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
    }
    .color-tag {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      font-weight: 600;
      text-transform: capitalize;
    }
    .source-tag {
      color: var(--muted);
      font-size: 0.72rem;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .diff-line {
      color: var(--warn);
      font-size: 0.73rem;
      font-weight: 600;
    }
    .path-line {
      color: var(--muted);
      font-size: 0.71rem;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .card-actions {
      display: flex;
      gap: 6px;
      margin-top: 2px;
    }
    .card-actions button {
      flex: 1;
      padding: 4px 6px;
      font-size: 0.73rem;
      border-radius: 6px;
    }
    .card-actions button.flag-active {
      background: rgba(248, 113, 113, 0.2);
      border-color: var(--danger);
      color: #fecaca;
    }
    .pagination {
      display: flex;
      justify-content: center;
      align-items: center;
      gap: 10px;
      margin-top: 20px;
      color: var(--muted);
      font-size: 0.85rem;
    }
    .empty {
      text-align: center;
      padding: 50px 20px;
      color: var(--muted);
      background: var(--surface);
      border: 1px dashed var(--border);
      border-radius: var(--radius);
    }

    /* Native modal dialog */
    dialog {
      width: min(960px, 94vw);
      max-height: 92vh;
      padding: 0;
      border: 1px solid var(--border);
      border-radius: 16px;
      background: var(--surface);
      color: var(--text);
      overflow: hidden;
    }
    dialog:modal {
      overscroll-behavior: contain;
    }
    dialog::backdrop {
      background: rgba(3, 6, 15, 0.82);
      backdrop-filter: blur(4px);
      overflow: hidden;
      overscroll-behavior: contain;
    }
    dialog[open] {
      display: grid;
      grid-template-columns: minmax(0, 1.35fr) minmax(260px, 0.85fr);
    }
    @media (max-width: 760px) {
      dialog[open] { grid-template-columns: 1fr; }
    }
    .modal-img-box {
      background: #050811;
      display: flex;
      align-items: center;
      justify-content: center;
      min-height: 320px;
      max-height: 82vh;
    }
    .modal-img-box img {
      max-width: 100%;
      max-height: 82vh;
      object-fit: contain;
    }
    .modal-side {
      padding: 18px;
      display: flex;
      flex-direction: column;
      gap: 12px;
      overflow-y: auto;
    }
    .modal-side h1 {
      font-size: 1.05rem;
      margin: 0;
      text-transform: capitalize;
    }
    .meta-kv {
      display: grid;
      grid-template-columns: auto 1fr;
      gap: 6px 12px;
      font-size: 0.82rem;
    }
    .meta-kv span:nth-child(odd) { color: var(--muted); }
    .modal-nav {
      display: flex;
      gap: 8px;
      margin-top: auto;
    }
    .modal-nav button { flex: 1; }
    .relabel-grid {
      display: flex;
      flex-wrap: wrap;
      gap: 5px;
    }
    .relabel-btn {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      padding: 4px 8px;
      font-size: 0.75rem;
      border-radius: 6px;
      text-transform: capitalize;
    }
    .relabel-btn.active {
      border-color: var(--accent);
      background: rgba(96,165,250,0.22);
    }
    .hint { color: var(--muted); font-size: 0.72rem; }
  </style>
</head>
<body>
  <header>
    <div class="header-top">
      <div class="title">
        <span>Color Classification Review</span>
        <a href="/cluster" style="text-decoration:none;"><button type="button">Cluster Graph</button></a>
        <select id="csvSelect" aria-label="Dataset CSV"></select>
        <button id="refreshBtn" type="button">Refresh</button>
        <a href="/api/export" style="text-decoration:none;"><button type="button" class="primary">Export Flags CSV</button></a>
      </div>
      <div class="stats" id="statsBar"></div>
    </div>
    <div class="controls">
      <select id="sourceSelect" aria-label="Filter by source"><option value="">All sources</option></select>
      <select id="statusSelect" aria-label="Filter by status">
        <option value="all">All items</option>
        <option value="disagree">Disagreements only</option>
        <option value="flagged">Flagged / corrected</option>
        <option value="low_conf">Confidence &lt; 0.85</option>
      </select>
      <select id="sortSelect" aria-label="Sort order">
        <option value="conf_asc">Lowest conf first</option>
        <option value="conf_desc">Highest conf first</option>
        <option value="source">Source</option>
        <option value="path">Path</option>
      </select>
      <div class="conf-control">
        <label for="maxConf">Max conf:</label>
        <input id="maxConf" type="range" min="0" max="1" step="0.05" value="1">
        <span id="maxConfVal">1.00</span>
      </div>
      <input id="searchInput" type="search" placeholder="Search path / make / model...">
      <label style="font-size:0.82rem;color:var(--muted);display:flex;align-items:center;gap:5px;">
        <input id="groupToggle" type="checkbox" checked> Group by color
      </label>
    </div>
    <div class="color-bar" id="colorBar"></div>
  </header>

  <main id="mainContent">
    <div class="empty">Loading classifications...</div>
  </main>

  <dialog id="lightbox" closedby="any" aria-labelledby="lightboxTitle">
    <div class="modal-img-box">
      <img id="lbImg" alt="">
    </div>
    <div class="modal-side">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
        <h1 id="lightboxTitle">Inspect</h1>
        <form method="dialog" style="margin:0;">
          <button type="submit" aria-label="Close">Close</button>
        </form>
      </div>
      <div class="meta-kv" id="lbMeta"></div>
      <div>
        <div class="hint" style="margin-bottom:5px;">Mark as mislabel / pick correct color:</div>
        <div class="relabel-grid" id="lbRelabel"></div>
      </div>
      <div style="display:flex;gap:8px;">
        <button id="lbFlagBtn" type="button" style="flex:1;">Flag Mislabel (F)</button>
        <button id="lbClearBtn" type="button">Clear</button>
      </div>
      <div class="hint">Keys: <code>←</code> / <code>→</code> navigate · <code>F</code> flag · <code>Esc</code> close</div>
      <div class="modal-nav">
        <button id="lbPrev" type="button">← Previous</button>
        <button id="lbNext" type="button">Next →</button>
      </div>
    </div>
  </dialog>

  <script>
    const COLORS = __COLORS_JSON__;
    const SWATCHES = __SWATCHES_JSON__;

    let state = {
      color: "",
      source: "",
      status: "all",
      sort: "conf_asc",
      maxConf: 1.0,
      q: "",
      groupByColor: true,
      page: 1,
      pageSize: 120,
      items: [],
      total: 0,
      counts: {},
      lbIndex: -1,
    };

    const $ = (id) => document.getElementById(id);
    const lb = $("lightbox");

    if (!('closedBy' in HTMLDialogElement.prototype)) {
      lb.addEventListener('click', (e) => {
        const r = lb.getBoundingClientRect();
        if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) {
          lb.close();
        }
      });
    }

    function confClass(c) {
      if (c >= 0.90) return "conf-hi";
      if (c >= 0.75) return "conf-mid";
      return "conf-lo";
    }

    async function fetchMeta(refresh = false) {
      const res = await fetch(`/api/meta${refresh ? "?refresh=1" : ""}`);
      const meta = await res.json();

      const csvSel = $("csvSelect");
      csvSel.innerHTML = meta.csvs.map(c => `<option value="${c}" ${c === meta.active_csv ? "selected" : ""}>${c}</option>`).join("");

      const srcSel = $("sourceSelect");
      const curSrc = state.source;
      srcSel.innerHTML = `<option value="">All sources</option>` + meta.sources.map(s => `<option value="${s}" ${s === curSrc ? "selected" : ""}>${s}</option>`).join("");

      $("statsBar").innerHTML = `
        <span>Total: <strong>${meta.total.toLocaleString()}</strong></span>
        ${meta.has_base ? `<span>Disagreements: <strong style="color:var(--warn)">${meta.disagree_count.toLocaleString()}</strong></span>` : ""}
        <span>Flagged: <strong style="color:var(--danger)">${meta.flagged_count.toLocaleString()}</strong></span>
      `;

      state.counts = meta.color_counts;
      renderColorBar(meta.total);
    }

    function renderColorBar(total) {
      const bar = $("colorBar");
      const allBtn = `<button type="button" class="color-pill ${state.color === "" ? "active" : ""}" data-color="">All <span class="pill-count">${total.toLocaleString()}</span></button>`;
      const pills = COLORS.map(c => {
        const cnt = state.counts[c] || 0;
        if (cnt === 0) return "";
        return `<button type="button" class="color-pill ${state.color === c ? "active" : ""}" data-color="${c}">
          <span class="dot" style="background:${SWATCHES[c] || '#888'}"></span>
          <span style="text-transform:capitalize">${c}</span>
          <span class="pill-count">${cnt.toLocaleString()}</span>
        </button>`;
      }).join("");
      bar.innerHTML = allBtn + pills;
      bar.querySelectorAll(".color-pill").forEach(btn => {
        btn.addEventListener("click", () => {
          state.color = btn.dataset.color;
          state.page = 1;
          renderColorBar(total);
          fetchItems();
        });
      });
    }

    async function fetchItems() {
      const params = new URLSearchParams({
        color: state.color,
        source: state.source,
        status: state.status,
        sort: state.sort,
        max_conf: String(state.maxConf),
        q: state.q,
        page: String(state.page),
        page_size: String(state.pageSize),
      });
      const res = await fetch(`/api/items?${params}`);
      const data = await res.json();
      state.items = data.items;
      state.total = data.total;
      renderMain();
    }

    function cardHTML(item, idx) {
      const flagged = item.flagged || !!item.corrected_color;
      const disagree = item.base_color && item.base_color !== item.color;
      const cls = ["card", disagree ? "disagree" : "", flagged ? "flagged" : ""].filter(Boolean).join(" ");
      const imgUrl = `/image?path=${encodeURIComponent(item.path)}`;
      const fname = item.path.split("/").slice(-2).join("/");
      const badge = `${(item.color_conf * 100).toFixed(1)}%`;
      return `
        <article class="${cls}" data-idx="${idx}">
          <div class="thumb-wrap" data-open="${idx}">
            <img src="${imgUrl}" loading="lazy" alt="${item.color}">
            <span class="conf-badge ${confClass(item.color_conf)}">${badge}</span>
          </div>
          <div class="card-body">
            <div class="row-top">
              <span class="color-tag">
                <span class="dot" style="background:${SWATCHES[item.color] || '#888'}"></span>
                ${item.color}
              </span>
              <span class="source-tag">${item.source}</span>
            </div>
            ${disagree ? `<div class="diff-line">base: ${item.base_color} → ${item.color}</div>` : ""}
            ${item.corrected_color ? `<div class="diff-line" style="color:var(--accent)">corrected: ${item.corrected_color}</div>` : ""}
            <div class="path-line" title="${item.path}">${fname}</div>
            <div class="card-actions">
              <button type="button" class="${flagged ? "flag-active" : ""}" data-flag="${idx}">
                ${flagged ? "Flagged" : "Flag"}
              </button>
              <button type="button" data-open="${idx}">Inspect</button>
            </div>
          </div>
        </article>
      `;
    }

    function renderMain() {
      const main = $("mainContent");
      if (state.items.length === 0) {
        main.innerHTML = `<div class="empty">No images match the current filters.</div>`;
        return;
      }

      let html = "";
      if (state.groupByColor && state.color === "") {
        const groups = {};
        state.items.forEach((it, idx) => {
          (groups[it.color] ||= []).push({ it, idx });
        });
        COLORS.forEach(c => {
          const list = groups[c];
          if (!list || !list.length) return;
          html += `
            <section class="group-section">
              <div class="group-header">
                <div class="group-title">
                  <span class="dot" style="background:${SWATCHES[c] || '#888'};width:13px;height:13px;"></span>
                  <span>${c}</span>
                  <span class="pill-count">(${list.length} shown of ${(state.counts[c] || list.length).toLocaleString()})</span>
                </div>
              </div>
              <div class="grid">${list.map(({ it, idx }) => cardHTML(it, idx)).join("")}</div>
            </section>
          `;
        });
      } else {
        html += `<div class="grid">${state.items.map((it, idx) => cardHTML(it, idx)).join("")}</div>`;
      }

      const totalPages = Math.max(1, Math.ceil(state.total / state.pageSize));
      html += `
        <div class="pagination">
          <button type="button" id="prevPage" ${state.page <= 1 ? "disabled" : ""}>← Prev</button>
          <span>Page ${state.page} / ${totalPages} (${state.total.toLocaleString()} matching)</span>
          <button type="button" id="nextPage" ${state.page >= totalPages ? "disabled" : ""}>Next →</button>
        </div>
      `;
      main.innerHTML = html;

      main.querySelectorAll("[data-open]").forEach(el => {
        el.addEventListener("click", () => openLightbox(Number(el.dataset.open)));
      });
      main.querySelectorAll("[data-flag]").forEach(el => {
        el.addEventListener("click", async (e) => {
          e.stopPropagation();
          const idx = Number(el.dataset.flag);
          const item = state.items[idx];
          await saveFlag(item, !(item.flagged || !!item.corrected_color), item.corrected_color || "");
        });
      });
      const pp = $("prevPage"), np = $("nextPage");
      if (pp) pp.onclick = () => { state.page--; fetchItems(); window.scrollTo({ top: 0, behavior: "smooth" }); };
      if (np) np.onclick = () => { state.page++; fetchItems(); window.scrollTo({ top: 0, behavior: "smooth" }); };
    }

    async function saveFlag(item, flagged, correctedColor) {
      await fetch("/api/flag", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path: item.path, flagged, corrected_color: correctedColor }),
      });
      item.flagged = flagged;
      item.corrected_color = correctedColor;
      renderMain();
      await fetchMeta(false);
      if (lb.open && state.lbIndex >= 0) populateLightbox(state.lbIndex);
    }

    function openLightbox(idx) {
      state.lbIndex = idx;
      populateLightbox(idx);
      if (!lb.open) lb.showModal();
    }

    function populateLightbox(idx) {
      const item = state.items[idx];
      if (!item) return;
      $("lbImg").src = `/image?path=${encodeURIComponent(item.path)}`;
      $("lightboxTitle").textContent = item.color;
      $("lbMeta").innerHTML = `
        <span>Predicted</span><span><strong style="text-transform:capitalize">${item.color}</strong> (${(item.color_conf * 100).toFixed(2)}%)</span>
        ${item.base_color ? `<span>Base CSV</span><span style="text-transform:capitalize">${item.base_color}</span>` : ""}
        <span>Source</span><span>${item.source}</span>
        <span>Option mass</span><span>${Number(item.option_mass).toFixed(4)}</span>
        <span>Path</span><span style="word-break:break-all;font-size:0.74rem">${item.path}</span>
      `;
      const flagBtn = $("lbFlagBtn");
      const isFlagged = item.flagged || !!item.corrected_color;
      flagBtn.textContent = isFlagged ? "Unflag Mislabel (F)" : "Flag Mislabel (F)";
      flagBtn.className = isFlagged ? "flag-active" : "";
      flagBtn.onclick = () => saveFlag(item, !isFlagged, item.corrected_color || "");
      $("lbClearBtn").onclick = () => saveFlag(item, false, "");

      const rel = $("lbRelabel");
      rel.innerHTML = COLORS.map(c => `
        <button type="button" class="relabel-btn ${item.corrected_color === c ? "active" : ""}" data-c="${c}">
          <span class="dot" style="background:${SWATCHES[c] || '#888'}"></span>${c}
        </button>
      `).join("");
      rel.querySelectorAll("button").forEach(b => {
        b.onclick = () => saveFlag(item, true, b.dataset.c);
      });

      $("lbPrev").disabled = idx <= 0;
      $("lbNext").disabled = idx >= state.items.length - 1;
    }

    $("lbPrev").onclick = () => { if (state.lbIndex > 0) openLightbox(state.lbIndex - 1); };
    $("lbNext").onclick = () => { if (state.lbIndex < state.items.length - 1) openLightbox(state.lbIndex + 1); };
    document.addEventListener("keydown", (e) => {
      if (!lb.open) return;
      if (e.key === "ArrowLeft" && state.lbIndex > 0) openLightbox(state.lbIndex - 1);
      else if (e.key === "ArrowRight" && state.lbIndex < state.items.length - 1) openLightbox(state.lbIndex + 1);
      else if (e.key.toLowerCase() === "f" && state.lbIndex >= 0) {
        const it = state.items[state.lbIndex];
        saveFlag(it, !(it.flagged || !!it.corrected_color), it.corrected_color || "");
      }
    });

    $("csvSelect").onchange = async (e) => {
      await fetch(`/api/select_csv?name=${encodeURIComponent(e.target.value)}`);
      state.color = "";
      state.source = "";
      state.page = 1;
      await fetchMeta(true);
      await fetchItems();
    };
    $("refreshBtn").onclick = async () => { await fetchMeta(true); await fetchItems(); };
    $("sourceSelect").onchange = (e) => { state.source = e.target.value; state.page = 1; fetchItems(); };
    $("statusSelect").onchange = (e) => { state.status = e.target.value; state.page = 1; fetchItems(); };
    $("sortSelect").onchange = (e) => { state.sort = e.target.value; state.page = 1; fetchItems(); };
    $("maxConf").oninput = (e) => {
      state.maxConf = Number(e.target.value);
      $("maxConfVal").textContent = state.maxConf.toFixed(2);
      state.page = 1;
      fetchItems();
    };
    let searchTimer = null;
    $("searchInput").oninput = (e) => {
      clearTimeout(searchTimer);
      searchTimer = setTimeout(() => { state.q = e.target.value.trim(); state.page = 1; fetchItems(); }, 180);
    };
    $("groupToggle").onchange = (e) => { state.groupByColor = e.target.checked; renderMain(); };

    (async () => {
      await fetchMeta(true);
      await fetchItems();
    })();
  </script>
</body>
</html>
"""


CLUSTER_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Color Cluster Graph</title>
  <script src="/plotly.min.js"></script>
  <style>
    :root {
      --bg: #0b1020;
      --surface: #131a2e;
      --surface-2: #1a233d;
      --border: #263254;
      --text: #e2e8f0;
      --muted: #94a3b8;
      --accent: #60a5fa;
      --danger: #f87171;
      --ok: #34d399;
    }
    * { box-sizing: border-box; }
    html, body {
      margin: 0; height: 100%;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: var(--bg); color: var(--text);
      overflow: hidden;
    }
    .app {
      display: grid;
      grid-template-rows: auto 1fr;
      height: 100vh;
    }
    header {
      background: rgba(11, 16, 32, 0.96);
      border-bottom: 1px solid var(--border);
      padding: 10px 18px;
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
    }
    .left, .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
    .brand { font-weight: 700; font-size: 1rem; margin-right: 4px; }
    select, button {
      background: var(--surface); color: var(--text); border: 1px solid var(--border);
      border-radius: 8px; padding: 6px 10px; font-size: 0.82rem; font-family: inherit; cursor: pointer;
    }
    button:hover { background: var(--surface-2); }
    button.primary { background: #1d4ed8; border-color: #2563eb; }
    .stat { color: var(--muted); font-size: 0.82rem; }
    .stat strong { color: var(--text); }
    .workspace {
      display: grid;
      grid-template-columns: minmax(0, 1fr) 360px;
      min-height: 0;
    }
    @media (max-width: 900px) {
      .workspace { grid-template-columns: 1fr; grid-template-rows: 1fr auto; }
    }
    #plot { width: 100%; height: 100%; min-height: 400px; }
    aside {
      background: var(--surface);
      border-left: 1px solid var(--border);
      padding: 16px;
      overflow-y: auto;
      display: flex; flex-direction: column; gap: 12px;
    }
    .img-box {
      width: 100%; aspect-ratio: 1 / 1; background: #050811;
      border-radius: 10px; border: 1px solid var(--border);
      overflow: hidden; display: flex; align-items: center; justify-content: center;
      color: var(--muted); font-size: 0.85rem;
    }
    .img-box img { width: 100%; height: 100%; object-fit: contain; display: block; }
    .kv { display: grid; grid-template-columns: auto 1fr; gap: 5px 10px; font-size: 0.8rem; }
    .kv span:nth-child(odd) { color: var(--muted); }
    .bars { display: flex; flex-direction: column; gap: 6px; }
    .bar-row { display: grid; grid-template-columns: 62px 1fr 48px; align-items: center; gap: 8px; font-size: 0.78rem; }
    .bar-track { height: 8px; background: var(--surface-2); border-radius: 99px; overflow: hidden; }
    .bar-fill { height: 100%; border-radius: 99px; }
    .relabel-grid { display: flex; flex-wrap: wrap; gap: 5px; }
    .relabel-btn {
      display: inline-flex; align-items: center; gap: 5px;
      padding: 4px 8px; font-size: 0.74rem; border-radius: 6px; text-transform: capitalize;
    }
    .relabel-btn.active { border-color: var(--accent); background: rgba(96,165,250,0.22); }
    .dot { width: 10px; height: 10px; border-radius: 50%; border: 1px solid rgba(255,255,255,0.35); flex-shrink: 0; }
    .flag-active { background: rgba(248,113,113,0.2); border-color: var(--danger); color: #fecaca; }
    .hint { color: var(--muted); font-size: 0.76rem; }
  </style>
</head>
<body>
  <div class="app">
    <header>
      <div class="left">
        <span class="brand">Color Cluster Graph</span>
        <a href="/" style="text-decoration:none;"><button type="button">Grid View</button></a>
        <select id="probsSelect" aria-label="Probability CSV"></select>
        <a href="/api/export" style="text-decoration:none;"><button type="button" class="primary">Export Flags CSV</button></a>
        <span class="stat" id="clusterStat">Loading probability vectors...</span>
      </div>
      <div class="controls">
        <select id="srcFilter"><option value="">All sources</option></select>
        <select id="sampleFilter">
          <option value="12000">12k points (fast)</option>
          <option value="25000" selected>25k points</option>
          <option value="50000">50k points</option>
          <option value="0">All matching</option>
        </select>
        <label class="stat" style="display:flex;align-items:center;gap:6px;">
          Max conf:
          <input id="maxConf" type="range" min="0.2" max="1" step="0.05" value="1">
          <span id="maxConfVal">1.00</span>
        </label>
        <button id="reloadBtn" type="button">Reload</button>
      </div>
    </header>
    <div class="workspace">
      <div id="plot"></div>
      <aside id="inspector">
        <div class="img-box" id="insImgBox">Click any point in the cluster graph</div>
        <div class="hint">Ambiguous cars sit on the <strong>bridges between color clusters</strong>. Zoom in and click any bridge point to catch mislabels.</div>
        <div id="insDetails" style="display:none;flex-direction:column;gap:12px;">
          <div class="kv" id="insKv"></div>
          <div>
            <div class="hint" style="margin-bottom:6px;">Top-5 color probabilities:</div>
            <div class="bars" id="insBars"></div>
          </div>
          <div>
            <div class="hint" style="margin-bottom:5px;">Flag mislabel / pick correct color:</div>
            <div class="relabel-grid" id="insRelabel"></div>
          </div>
          <div style="display:flex;gap:8px;">
            <button id="insFlagBtn" type="button" style="flex:1;">Flag Mislabel</button>
            <button id="insClearBtn" type="button">Clear</button>
          </div>
        </div>
      </aside>
    </div>
  </div>
  <script>
    const COLORS = __COLORS_JSON__;
    const SWATCHES = __SWATCHES_JSON__;
    const ANCHORS = __ANCHORS_JSON__;
    const $ = (id) => document.getElementById(id);

    async function loadGraph() {
      $("clusterStat").textContent = "Loading...";
      const params = new URLSearchParams({
        source: $("srcFilter").value,
        max_conf: $("maxConf").value,
        sample_n: $("sampleFilter").value,
      });
      const res = await fetch(`/api/cluster?${params}`);
      const data = await res.json();

      const probsSel = $("probsSelect");
      probsSel.innerHTML = (data.probs_csvs || []).map(c => `<option value="${c}" ${c === data.active_probs ? "selected" : ""}>${c}</option>`).join("");

      const srcSel = $("srcFilter");
      const curSrc = srcSel.value;
      srcSel.innerHTML = `<option value="">All sources</option>` + data.sources.map(s => `<option value="${s}" ${s === curSrc ? "selected" : ""}>${s}</option>`).join("");

      $("clusterStat").innerHTML = `Showing <strong>${data.shown.toLocaleString()}</strong> / ${data.matching.toLocaleString()} matching (${data.total.toLocaleString()} total)`;

      const traces = [];
      COLORS.forEach(c => {
        const grp = data.clusters[c];
        if (!grp || !grp.x.length) return;
        const customdata = grp.path.map((p, i) => [p, grp.source[i], grp.conf[i], grp.second[i], grp.second_p[i], c]);
        traces.push({
          type: "scattergl",
          mode: "markers",
          name: `${c} (${(data.counts[c] || grp.x.length).toLocaleString()})`,
          x: grp.x,
          y: grp.y,
          customdata,
          marker: {
            color: SWATCHES[c] || "#888",
            size: 5,
            opacity: 0.72,
            line: { width: 0.5, color: "rgba(255,255,255,0.25)" },
          },
          hovertemplate: "<b>%{customdata[5]}</b> (%{customdata[2]:.1%})<br>2nd: %{customdata[3]} (%{customdata[4]:.1%})<br>%{customdata[1]}<br>%{customdata[0]}<extra></extra>",
        });
      });

      const annotations = COLORS.map(c => ({
        x: ANCHORS[c][0],
        y: ANCHORS[c][1] + 0.19,
        text: c.toUpperCase(),
        showarrow: false,
        font: { color: "#e2e8f0", size: 11, family: "Inter, sans-serif" },
        bgcolor: "rgba(11,16,32,0.72)",
        borderpad: 2,
      }));

      const layout = {
        paper_bgcolor: "#0b1020",
        plot_bgcolor: "#0b1020",
        margin: { l: 20, r: 20, t: 20, b: 20 },
        xaxis: { visible: false, scaleanchor: "y", scaleratio: 1 },
        yaxis: { visible: false },
        legend: {
          font: { color: "#cbd5e1", size: 11 },
          bgcolor: "rgba(19,26,46,0.85)",
          bordercolor: "#263254",
          borderwidth: 1,
          itemsizing: "constant",
        },
        hovermode: "closest",
        annotations,
      };

      Plotly.newPlot("plot", traces, layout, { responsive: true, displaylogo: false });
      $("plot").on("plotly_click", (ev) => {
        const pt = ev.points && ev.points[0];
        if (pt && pt.customdata) inspectPoint(pt.customdata[0]);
      });
    }

    async function inspectPoint(path) {
      const res = await fetch(`/api/prob_detail?path=${encodeURIComponent(path)}`);
      const d = await res.json();
      if (!d.ok) return;

      $("insImgBox").innerHTML = `<img src="/image?path=${encodeURIComponent(d.path)}" alt="${d.color}">`;
      $("insDetails").style.display = "flex";
      $("insKv").innerHTML = `
        <span>Predicted</span><span><strong style="text-transform:capitalize">${d.color}</strong> (${(d.color_conf * 100).toFixed(2)}%)</span>
        <span>Source</span><span>${d.source} (${d.split})</span>
        <span>Option mass</span><span>${d.option_mass.toFixed(4)}</span>
        <span>Path</span><span style="word-break:break-all;font-size:0.72rem">${d.path}</span>
      `;

      const top5 = Object.entries(d.probs).sort((a, b) => b[1] - a[1]).slice(0, 5);
      $("insBars").innerHTML = top5.map(([c, p]) => `
        <div class="bar-row">
          <span style="text-transform:capitalize">${c}</span>
          <div class="bar-track"><div class="bar-fill" style="width:${Math.max(1, p*100)}%;background:${SWATCHES[c]||'#888'}"></div></div>
          <span style="text-align:right;font-variant-numeric:tabular-nums">${(p*100).toFixed(1)}%</span>
        </div>
      `).join("");

      const isFlagged = d.flagged || !!d.corrected_color;
      const fb = $("insFlagBtn");
      fb.textContent = isFlagged ? "Unflag Mislabel" : "Flag Mislabel";
      fb.className = isFlagged ? "flag-active" : "";
      fb.onclick = async () => {
        await postFlag(d.path, !isFlagged, d.corrected_color || "");
        inspectPoint(d.path);
      };
      $("insClearBtn").onclick = async () => {
        await postFlag(d.path, false, "");
        inspectPoint(d.path);
      };

      const rel = $("insRelabel");
      rel.innerHTML = COLORS.map(c => `
        <button type="button" class="relabel-btn ${d.corrected_color === c ? "active" : ""}" data-c="${c}">
          <span class="dot" style="background:${SWATCHES[c]||'#888'}"></span>${c}
        </button>
      `).join("");
      rel.querySelectorAll("button").forEach(b => {
        b.onclick = async () => {
          await postFlag(d.path, true, b.dataset.c);
          inspectPoint(d.path);
        };
      });
    }

    async function postFlag(path, flagged, corrected_color) {
      await fetch("/api/flag", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path, flagged, corrected_color }),
      });
    }

    $("probsSelect").onchange = async (e) => {
      await fetch(`/api/select_probs?name=${encodeURIComponent(e.target.value)}`);
      $("srcFilter").value = "";
      loadGraph();
    };
    $("srcFilter").onchange = loadGraph;
    $("sampleFilter").onchange = loadGraph;
    $("maxConf").oninput = (e) => { $("maxConfVal").textContent = Number(e.target.value).toFixed(2); };
    $("maxConf").onchange = loadGraph;
    $("reloadBtn").onclick = loadGraph;

    loadGraph();
  </script>
</body>
</html>
"""


def make_handler(review: ReviewState):
    page_bytes = (
        HTML_PAGE
        .replace("__COLORS_JSON__", json.dumps(COLORS))
        .replace("__SWATCHES_JSON__", json.dumps(COLOR_SWATCHES))
        .encode("utf-8")
    )
    cluster_bytes = (
        CLUSTER_PAGE
        .replace("__COLORS_JSON__", json.dumps(COLORS))
        .replace("__SWATCHES_JSON__", json.dumps(COLOR_SWATCHES))
        .replace("__ANCHORS_JSON__", json.dumps(CLUSTER_ANCHORS))
        .encode("utf-8")
    )
    plotly_path = next((p for p in PLOTLY_JS_CANDIDATES if p.is_file()), None)
    plotly_bytes = plotly_path.read_bytes() if plotly_path else b""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def _send_json(self, obj, status=200):
            data = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)

            if parsed.path == "/":
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page_bytes)))
                self.end_headers()
                self.wfile.write(page_bytes)
                return

            if parsed.path == "/cluster":
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(cluster_bytes)))
                self.end_headers()
                self.wfile.write(cluster_bytes)
                return

            if parsed.path == "/plotly.min.js":
                if not plotly_bytes:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/javascript; charset=utf-8")
                self.send_header("Cache-Control", "public, max-age=86400")
                self.send_header("Content-Length", str(len(plotly_bytes)))
                self.end_headers()
                self.wfile.write(plotly_bytes)
                return

            if parsed.path == "/api/select_probs":
                name = qs.get("name", [""])[0]
                ok = review.set_probs_csv(name)
                self._send_json({"ok": ok, "active_probs": review.probs_path.name if review.probs_path else ""})
                return

            if parsed.path == "/api/cluster":
                df = review.load_probs()
                if len(df) == 0:
                    self._send_json({
                        "total": 0, "shown": 0, "matching": 0, "sources": [], "clusters": {}, "counts": {},
                        "active_probs": review.probs_path.name if review.probs_path else "",
                        "probs_csvs": review.list_probs_csvs(),
                    })
                    return
                source = qs.get("source", [""])[0].strip()
                max_conf = float(qs.get("max_conf", ["1.0"])[0])
                sample_n = int(qs.get("sample_n", ["25000"])[0])
                sources = sorted(df["source"].dropna().astype(str).unique().tolist())

                sub = df
                if source:
                    sub = sub[sub["source"].astype(str) == source]
                if max_conf < 0.999:
                    sub = sub[sub["color_conf"] <= max_conf]
                total_matching = int(len(sub))
                counts = {k: int(v) for k, v in sub["color"].value_counts().to_dict().items()}

                if sample_n > 0 and len(sub) > sample_n:
                    # Keep up to half from lowest-confidence bridge points + half random stratified
                    n_bridge = min(len(sub) // 2, sample_n // 3)
                    low_df = sub.nsmallest(n_bridge, "color_conf")
                    rest_df = sub.drop(index=low_df.index)
                    n_rand = min(len(rest_df), sample_n - len(low_df))
                    rand_df = rest_df.sample(n=n_rand, random_state=42) if n_rand > 0 else rest_df.iloc[:0]
                    sub = pd.concat([low_df, rand_df], ignore_index=True)

                clusters = {}
                for c, grp in sub.groupby("color"):
                    clusters[str(c)] = {
                        "x": [round(float(v), 4) for v in grp["x"].values],
                        "y": [round(float(v), 4) for v in grp["y"].values],
                        "path": grp["path"].astype(str).tolist(),
                        "source": grp["source"].astype(str).tolist(),
                        "conf": [round(float(v), 3) for v in grp["color_conf"].values],
                        "second": grp["second_color"].astype(str).tolist(),
                        "second_p": [round(float(v), 3) for v in grp["second_prob"].values],
                    }
                self._send_json({
                    "total": int(len(df)),
                    "matching": total_matching,
                    "shown": int(len(sub)),
                    "sources": sources,
                    "counts": counts,
                    "clusters": clusters,
                    "active_probs": review.probs_path.name if review.probs_path else "",
                    "probs_csvs": review.list_probs_csvs(),
                })
                return

            if parsed.path == "/api/prob_detail":
                raw_p = qs.get("path", [""])[0].strip()
                df = review.load_probs()
                row = df[df["path"].astype(str) == raw_p] if len(df) else df
                if len(row) == 0:
                    self._send_json({"ok": False})
                    return
                r = row.iloc[0]
                fl = review.flags.get(raw_p, {})
                probs = {c: float(r[f"p_{c}"]) for c in COLORS}
                self._send_json({
                    "ok": True,
                    "path": raw_p,
                    "source": str(r["source"]),
                    "split": str(r["split"]),
                    "color": str(r["color"]),
                    "color_conf": float(r["color_conf"]),
                    "option_mass": float(r["option_mass"]),
                    "probs": probs,
                    "flagged": bool(fl.get("flagged", False)),
                    "corrected_color": str(fl.get("corrected_color", "")),
                })
                return

            if parsed.path == "/api/select_csv":
                name = qs.get("name", [""])[0]
                ok = review.set_csv(name)
                self._send_json({"ok": ok, "active_csv": review.csv_path.name if review.csv_path else ""})
                return

            if parsed.path == "/api/meta":
                force = qs.get("refresh", ["0"])[0] == "1"
                df = review.load_df(force=force)
                color_counts = df["color"].value_counts().to_dict() if "color" in df.columns and len(df) else {}
                sources = sorted(df["source"].dropna().astype(str).unique().tolist()) if "source" in df.columns and len(df) else []
                has_base = "base_color" in df.columns and bool((df["base_color"] != "").any()) if len(df) else False
                disagree_count = int((df["base_color"] != df["color"]).sum()) if has_base else 0
                flagged_count = sum(1 for v in review.flags.values() if v.get("flagged") or v.get("corrected_color"))
                self._send_json({
                    "active_csv": review.csv_path.name if review.csv_path else "",
                    "csvs": review.list_csvs(),
                    "total": int(len(df)),
                    "color_counts": {k: int(v) for k, v in color_counts.items()},
                    "sources": sources,
                    "has_base": has_base,
                    "disagree_count": disagree_count,
                    "flagged_count": flagged_count,
                })
                return

            if parsed.path == "/api/items":
                df = review.load_df(force=False)
                if len(df) == 0:
                    self._send_json({"total": 0, "items": []})
                    return

                color = qs.get("color", [""])[0].strip().lower()
                source = qs.get("source", [""])[0].strip()
                status = qs.get("status", ["all"])[0].strip()
                sort = qs.get("sort", ["conf_asc"])[0].strip()
                max_conf = float(qs.get("max_conf", ["1.0"])[0])
                q = qs.get("q", [""])[0].strip().lower()
                page = max(1, int(qs.get("page", ["1"])[0]))
                page_size = min(300, max(12, int(qs.get("page_size", ["120"])[0])))

                sub = df
                if color:
                    sub = sub[sub["color"] == color]
                if source:
                    sub = sub[sub["source"].astype(str) == source]
                if max_conf < 0.999:
                    sub = sub[sub["color_conf"] <= max_conf]
                if status == "disagree":
                    sub = sub[(sub["base_color"] != "") & (sub["base_color"] != sub["color"])]
                elif status == "low_conf":
                    sub = sub[sub["color_conf"] < 0.85]
                elif status == "flagged":
                    flagged_set = {k for k, v in review.flags.items() if v.get("flagged") or v.get("corrected_color")}
                    sub = sub[sub["path"].astype(str).isin(flagged_set)]
                if q:
                    sub = sub[sub["path"].astype(str).str.lower().str.contains(q, regex=False)]

                if sort == "conf_asc":
                    sub = sub.sort_values("color_conf", ascending=True)
                elif sort == "conf_desc":
                    sub = sub.sort_values("color_conf", ascending=False)
                elif sort == "source":
                    sub = sub.sort_values(["source", "color_conf"], ascending=[True, True])
                else:
                    sub = sub.sort_values("path", ascending=True)

                total = int(len(sub))
                start = (page - 1) * page_size
                page_df = sub.iloc[start : start + page_size]

                items = []
                for r in page_df.to_dict("records"):
                    p = str(r.get("path", ""))
                    fl = review.flags.get(p, {})
                    items.append({
                        "path": p,
                        "source": str(r.get("source", "")),
                        "color": str(r.get("color", "")),
                        "color_conf": float(r.get("color_conf", 0.0)),
                        "option_mass": float(r.get("option_mass", 1.0)),
                        "base_color": str(r.get("base_color", "")),
                        "flagged": bool(fl.get("flagged", False)),
                        "corrected_color": str(fl.get("corrected_color", "")),
                    })
                self._send_json({"total": total, "items": items})
                return

            if parsed.path == "/api/export":
                buf = io.StringIO()
                w = csv.writer(buf)
                w.writerow(["path", "flagged", "corrected_color", "note"])
                for p, info in sorted(review.flags.items()):
                    w.writerow([p, info.get("flagged", False), info.get("corrected_color", ""), info.get("note", "")])
                raw = buf.getvalue().encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header("Content-Disposition", 'attachment; filename="color_review_flags.csv"')
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if parsed.path == "/image":
                raw_p = qs.get("path", [""])[0]
                img_path = resolve_image_path(raw_p, review.base_img_dir)
                if img_path is None:
                    self.send_response(404)
                    self.end_headers()
                    return
                ctype = mimetypes.guess_type(str(img_path))[0] or "image/jpeg"
                data = img_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "public, max-age=3600")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            if self.path == "/api/flag":
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
                p = str(body.get("path", "")).strip()
                if p:
                    review.save_flag(
                        p,
                        flagged=bool(body.get("flagged", False)),
                        corrected_color=str(body.get("corrected_color", "")).strip().lower(),
                        note=str(body.get("note", "")).strip(),
                    )
                self._send_json({"ok": True})
                return
            self.send_response(404)
            self.end_headers()

    return Handler


def main():
    parser = argparse.ArgumentParser(description="Local web UI for reviewing Qwen3-VL color classifications.")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--csv", default="", help="Optional explicit CSV filename or path")
    parser.add_argument("--ext-img-dir", default=paths.EXT_DATASETS_DIR)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    initial_csv = Path(args.csv) if args.csv else None
    review = ReviewState(Path(args.data_dir), initial_csv, Path(args.ext_img_dir))
    server = ThreadingHTTPServer((args.host, args.port), make_handler(review))
    print(f"Color Classification Review UI running at http://{args.host}:{args.port}")
    print(f"  Data dir:   {review.data_dir}")
    print(f"  Active CSV: {review.csv_path}")
    print(f"  Images dir: {review.base_img_dir}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")


if __name__ == "__main__":
    main()
