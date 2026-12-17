"""Gradio Blocks studio frontend with decoupled background sync, refresh persistence, and offline auto-recovery."""

from __future__ import annotations

import html
import inspect
import re
import threading
import time
from pathlib import Path
from typing import Any

import gradio as gr

from app.config import AppConfig
from app.llm.backends.base import detect_gpus
from app.llm.manager import LLMManager
from app.pipeline.orchestrator import ExplainerOrchestrator, JobRequest, JobSnapshot
from app.storage import (
    clear_all_videos,
    create_library_zip,
    delete_video_bundle,
    format_resource_scan_markdown,
    format_temp_space_markdown,
    human_bytes,
    list_unfinished_projects,
    list_video_bundles,
    load_project_bundle,
    record_video_download,
    resolve_video_bundle_id,
    scan_runtime_resources,
    scan_temp_space,
)

EXAMPLE_PROMPTS = [
    ("Backpropagation in neural networks", "Explain how backpropagation updates neural network weights step by step"),
    ("Visual proof of Pythagoras' theorem", "Why does Pythagoras' theorem a^2 + b^2 = c^2 hold visually?"),
    ("Transformer self-attention", "How does self-attention let Transformers connect words across a sentence?"),
    ("Bayes' theorem intuition", "Explain Bayes' theorem using an intuitive medical screening example"),
    ("Gradient descent intuition", "How does gradient descent find a valley without overshooting?"),
    ("Fourier transforms & circles", "Why do Fourier transforms decompose any wave into rotating circles?"),
]

LENGTH_OPTIONS = {
    "30 seconds (quick)": 30,
    "1 minute (standard)": 60,
    "2 minutes (detailed)": 120,
    "3 minutes (deep dive)": 180,
}

HEAD_RESILIENCE_SCRIPT = """
<script>
(function() {
  if (window.__explainerReconnectInstalled) return;
  window.__explainerReconnectInstalled = true;

  var lastSyncClick = 0;
  var wasOffline = !navigator.onLine;

  function updateConnBadge(state, label) {
    var pill = document.getElementById("studio-conn-pill");
    if (!pill) return;
    var dotCls = state === "online" ? "dot-ok" : (state === "reconnecting" ? "dot-warn" : "dot-err");
    pill.innerHTML = '<span class="dot ' + dotCls + '"></span><span class="pill-label">Link:</span> ' + label;
  }

  function clickSync(force) {
    var now = Date.now();
    if (!force && (now - lastSyncClick) < 1200) return;
    var btnWrap = document.getElementById("studio-sync-btn");
    if (!btnWrap) return;
    var btn = btnWrap.tagName === "BUTTON" ? btnWrap : btnWrap.querySelector("button");
    if (btn && !btn.disabled) {
      lastSyncClick = now;
      btn.click();
    }
  }

  function handleOffline() {
    wasOffline = true;
    updateConnBadge("offline", "Offline — generation keeps running on server");
  }

  function handleOnline() {
    updateConnBadge("reconnecting", "Reconnecting...");
    clickSync(true);
    setTimeout(function() { clickSync(true); }, 800);
    setTimeout(function() {
      clickSync(true);
      updateConnBadge("online", "Connected · Auto-sync");
      wasOffline = false;
    }, 2200);
  }

  window.addEventListener("offline", handleOffline);
  window.addEventListener("online", handleOnline);
  document.addEventListener("visibilitychange", function() {
    if (document.visibilityState === "visible" && navigator.onLine) {
      updateConnBadge("online", "Connected · Auto-sync");
      clickSync(true);
    }
  });

  // Watchdog: if running or just recovered from offline and UI hasn't updated recently, trigger stateless sync.
  setInterval(function() {
    if (!navigator.onLine) {
      handleOffline();
      return;
    }
    if (wasOffline) {
      handleOnline();
      return;
    }
    var st = document.getElementById("studio-stage-wrap");
    if (st && st.dataset && st.dataset.running === "1") {
      var updatedMs = Number(st.dataset.ts || "0");
      if (updatedMs && (Date.now() - updatedMs) > 4500) {
        clickSync(false);
      }
    }
  }, 2500);
})();
</script>
"""

CUSTOM_CSS = """
:root {
    color-scheme: dark;
}
body, .gradio-container {
    background: #070B14 !important;
    color: #F8FAFC !important;
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
}
.gradio-container {
    max-width: 1460px !important;
    margin: 0 auto !important;
    padding: 18px 22px 28px 22px !important;
}
.studio-header {
    background: linear-gradient(135deg, #0D1425 0%, #111C38 100%);
    border: 1px solid #1E293B;
    border-radius: 14px;
    padding: 16px 20px;
    margin-bottom: 14px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
}
.studio-title-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
}
.studio-title {
    margin: 0;
    font-size: 21px;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #F8FAFC;
}
.studio-subtitle {
    margin-top: 3px;
    font-size: 13px;
    color: #94A3B8;
}
.pill-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 12px;
}
.pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(15, 23, 42, 0.9);
    border: 1px solid #253349;
    border-radius: 999px;
    padding: 5px 12px;
    font-size: 12.5px;
    color: #E2E8F0;
}
.pill-label {
    color: #94A3B8;
    font-weight: 500;
}
.dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    display: inline-block;
}
.dot-ok { background: #10B981; box-shadow: 0 0 8px #10B981; }
.dot-warn { background: #FACC15; box-shadow: 0 0 8px #FACC15; }
.dot-err { background: #EF4444; box-shadow: 0 0 8px #EF4444; }
.side-card, .main-card, .library-card {
    background: #0C1322 !important;
    border: 1px solid #1E293B !important;
    border-radius: 14px !important;
    padding: 16px !important;
}
.section-kicker {
    font-size: 12px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #60A5FA;
    margin-bottom: 6px;
}
.topic-btn button {
    justify-content: flex-start !important;
    text-align: left !important;
    font-size: 12.5px !important;
    padding: 7px 11px !important;
    border-radius: 8px !important;
    background: #111B30 !important;
    border: 1px solid #22304A !important;
    color: #CBD5E1 !important;
}
.topic-btn button:hover {
    background: #172542 !important;
    border-color: #3B82F6 !important;
    color: #FFFFFF !important;
}
.stage-card {
    background: #090F1C;
    border: 1px solid #1E293B;
    border-radius: 12px;
    padding: 12px 14px;
    margin: 8px 0 12px 0;
}
.stage-track {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-bottom: 8px;
}
.stage-pill {
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 11.5px;
    font-weight: 500;
    border: 1px solid #1E293B;
    background: #0F172A;
    color: #64748B;
}
.stage-pill.active {
    background: #1D4ED8;
    border-color: #60A5FA;
    color: #FFFFFF;
}
.stage-pill.done {
    background: #064E3B;
    border-color: #10B981;
    color: #A7F3D0;
}
.prog-outer {
    width: 100%;
    height: 7px;
    background: #1E293B;
    border-radius: 999px;
    overflow: hidden;
    margin-bottom: 8px;
}
.prog-inner {
    height: 100%;
    background: linear-gradient(90deg, #3B82F6 0%, #10B981 100%);
    transition: width 0.25s ease;
}
.friendly-error {
    background: rgba(127, 29, 29, 0.35);
    border: 1px solid #EF4444;
    color: #FECACA;
    border-radius: 8px;
    padding: 9px 12px;
    margin-top: 8px;
    font-size: 13px;
}
.video-hero video {
    border-radius: 12px !important;
    background: #050811 !important;
}
.inv-box {
    background: #090F1C;
    border: 1px solid #1E293B;
    border-radius: 12px;
    padding: 12px 14px;
    margin-top: 12px;
}
.inv-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 12.5px;
    margin-top: 8px;
}
.inv-table th {
    text-align: left;
    color: #94A3B8;
    font-weight: 600;
    padding: 7px 8px;
    border-bottom: 1px solid #1E293B;
}
.inv-table td {
    padding: 8px;
    border-bottom: 1px solid rgba(30, 41, 59, 0.55);
    color: #E2E8F0;
    vertical-align: top;
}
.badge-gen, .badge-dl, .badge-pend {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
    white-space: nowrap;
}
.badge-gen {
    background: rgba(37, 99, 235, 0.22);
    border: 1px solid #3B82F6;
    color: #93C5FD;
}
.badge-dl {
    background: rgba(6, 78, 59, 0.55);
    border: 1px solid #10B981;
    color: #6EE7B7;
}
.badge-pend {
    background: rgba(120, 53, 15, 0.35);
    border: 1px solid #F59E0B;
    color: #FCD34D;
}
footer { display: none !important; }
"""


def _build_dark_theme() -> gr.themes.Base:
    theme = gr.themes.Base(
        primary_hue="blue",
        secondary_hue="emerald",
        neutral_hue="slate",
    )
    tokens = {
        "body_background_fill": "#070B14",
        "body_background_fill_dark": "#070B14",
        "background_fill_primary": "#0C1322",
        "background_fill_primary_dark": "#0C1322",
        "background_fill_secondary": "#111827",
        "background_fill_secondary_dark": "#111827",
        "block_background_fill": "#0C1322",
        "block_background_fill_dark": "#0C1322",
        "block_border_color": "#1E293B",
        "block_border_color_dark": "#1E293B",
        "block_label_background_fill": "#0C1322",
        "block_label_background_fill_dark": "#0C1322",
        "block_label_text_color": "#94A3B8",
        "block_label_text_color_dark": "#94A3B8",
        "block_title_text_color": "#E2E8F0",
        "block_title_text_color_dark": "#E2E8F0",
        "input_background_fill": "#070B14",
        "input_background_fill_dark": "#070B14",
        "input_border_color": "#2A3952",
        "input_border_color_dark": "#2A3952",
        "body_text_color": "#F8FAFC",
        "body_text_color_dark": "#F8FAFC",
        "body_text_color_subdued": "#94A3B8",
        "body_text_color_subdued_dark": "#94A3B8",
        "button_primary_background_fill": "#2563EB",
        "button_primary_background_fill_dark": "#2563EB",
        "button_primary_background_fill_hover": "#1D4ED8",
        "button_primary_background_fill_hover_dark": "#1D4ED8",
        "button_primary_text_color": "#FFFFFF",
        "button_primary_text_color_dark": "#FFFFFF",
        "button_secondary_background_fill": "#162035",
        "button_secondary_background_fill_dark": "#162035",
        "button_secondary_background_fill_hover": "#1E293B",
        "button_secondary_background_fill_hover_dark": "#1E293B",
        "button_secondary_text_color": "#E2E8F0",
        "button_secondary_text_color_dark": "#E2E8F0",
        "border_color_primary": "#1E293B",
        "border_color_primary_dark": "#1E293B",
    }
    valid_params = set(inspect.signature(theme.set).parameters.keys())
    filtered = {k: v for k, v in tokens.items() if k in valid_params}
    if filtered:
        theme = theme.set(**filtered)
    return theme


def _length_label_for_seconds(seconds: Any) -> str:
    try:
        target = int(seconds)
    except (TypeError, ValueError):
        return "1 minute (standard)"
    for label, sec in LENGTH_OPTIONS.items():
        if sec == target:
            return label
    return min(LENGTH_OPTIONS.items(), key=lambda kv: abs(kv[1] - target))[0]


def _render_header_from_telemetry(
    config: AppConfig,
    llm_manager: LLMManager,
    gpus: list[Any],
    report: Any,
    public_url: str = "",
    startup_state: dict[str, Any] | None = None,
) -> str:
    status = llm_manager.status
    st = startup_state or {"ready": True, "phase": "Ready", "error": ""}
    if gpus:
        vram_text = " · ".join(
            f"GPU{g.index} {g.memory_used_mb}/{g.memory_total_mb} MB" for g in gpus
        )
    else:
        vram_text = "CPU / Mock"

    temp_label = "/kaggle/temp" if report.is_kaggle_temp else report.temp_root

    if st.get("error"):
        dot_cls = "dot-err"
        engine_text = f"Error: {str(st['error']).splitlines()[0][:70]}"
    elif not st.get("ready", True):
        dot_cls = "dot-warn"
        engine_text = f"Warming up: {st.get('phase', 'Loading model...')}"
    else:
        dot_cls = "dot-ok"
        engine_text = (
            f"{status.active_backend} · {status.served_model_id or config.model_id}"
            f" · {status.tokens_per_second:.1f} tok/s"
        )

    url_pill = (
        f'<span class="pill"><span class="pill-label">Public:</span> <code>{html.escape(public_url)}</code></span>'
        if public_url
        else ""
    )

    return f"""
    <div class="studio-header">
      <div class="studio-title-row">
        <div>
          <h1 class="studio-title">{html.escape(config.app_name)}</h1>
          <div class="studio-subtitle">
            Narrated 3Blue1Brown-style ManimCE explainer videos &middot; Stored in <code>{html.escape(report.namespace_root)}</code>
          </div>
        </div>
        <span id="studio-conn-pill" class="pill"><span class="dot dot-ok"></span><span class="pill-label">Link:</span> Connected · Auto-sync</span>
      </div>
      <div class="pill-row">
        <span class="pill"><span class="dot {dot_cls}"></span><span class="pill-label">Engine:</span> {html.escape(engine_text)}</span>
        <span class="pill"><span class="pill-label">GPUs:</span> {html.escape(vram_text)}</span>
        <span class="pill"><span class="pill-label">Ports:</span> UI :{config.ui_port} &middot; LLM :{config.llm_port}</span>
        <span class="pill"><span class="pill-label">Temp ({html.escape(temp_label)}):</span> {human_bytes(report.disk_free_bytes)} free &middot; {report.videos_count} video(s)</span>
        <span class="pill"><span class="pill-label">Working:</span> {human_bytes(report.working_used_bytes)} used</span>
        {url_pill}
      </div>
    </div>
    """


def _render_stage_html(
    current_stage: str,
    progress: float,
    message: str,
    error_text: str = "",
    *,
    is_running: bool = False,
) -> str:
    display_stages = [
        "Planning",
        "Writing",
        "Draft render",
        "Fixing",
        "Narration",
        "Final render",
        "Assembling",
        "Done",
    ]
    stage_norm = current_stage if current_stage in display_stages else (
        "Draft render" if current_stage in {"Static check", "Layout lint"} else "Planning"
    )
    cur_idx = display_stages.index(stage_norm) if stage_norm in display_stages else 0

    pills: list[str] = []
    for idx, name in enumerate(display_stages):
        cls = "stage-pill"
        if current_stage == "Done" and progress >= 0.99 and not error_text:
            cls += " done"
        elif idx < cur_idx:
            cls += " done"
        elif idx == cur_idx and (progress > 0.0 or current_stage != "Planning"):
            cls += " active"
        pills.append(f'<span class="{cls}">{html.escape(name)}</span>')

    pct = int(max(0, min(100, round(progress * 100))))
    ts_ms = int(time.time() * 1000)
    run_flag = "1" if is_running else "0"
    err_block = (
        f'<div class="friendly-error"><strong>Issue:</strong> {html.escape(error_text)}</div>'
        if error_text
        else ""
    )
    return f"""
    <div id="studio-stage-wrap" class="stage-card" data-running="{run_flag}" data-ts="{ts_ms}">
      <div class="stage-track">{''.join(pills)}</div>
      <div class="prog-outer"><div class="prog-inner" style="width:{pct}%;"></div></div>
      <div style="font-size:13px;color:#CBD5E1;"><strong>{pct}%</strong> &mdash; {html.escape(message)}</div>
      {err_block}
    </div>
    """


def _friendly_error(raw_error: str) -> str:
    low = raw_error.lower()
    if "cancelled" in low:
        return "Generation stopped cleanly."
    if "interrupted" in low or "restart" in low:
        return raw_error
    if "latex" in low or "dvisvgm" in low or "mathtex" in low:
        return "A math formula failed LaTeX compilation even after automatic retries. Try rephrasing or inspect Live Console."
    if "out of memory" in low or "oom" in low:
        return "Memory limit reached. Try 480p15/720p30 quality or a shorter target length."
    if "connection" in low or "refused" in low:
        return "Local LLM server on port 8000 is not reachable yet. Check the Engine badge or Live Console."
    first_line = raw_error.strip().splitlines()[0] if raw_error.strip() else "Unexpected error."
    return f"Generation stopped: {first_line[:220]}"


def _extract_video_path(val: Any) -> str:
    if not val:
        return ""
    if isinstance(val, (str, Path)):
        return str(val)
    if isinstance(val, dict):
        if val.get("video"):
            return str(val["video"])
        if val.get("path"):
            return str(val["path"])
    return ""


def _render_library_inventory_html(
    config: AppConfig,
    bundles: list[dict[str, Any]],
    report: Any,
) -> str:
    dl_count = sum(1 for b in bundles if b.get("downloaded"))
    pend_count = len(bundles) - dl_count
    assets_total = len(report.models_detected) + len(report.downloaded_tools) + len(report.zip_exports)

    stats_bar = f"""
    <div class="pill-row" style="margin-top:0;margin-bottom:8px;">
      <span class="pill"><span class="dot dot-ok"></span><span class="pill-label">Generated Videos:</span> {len(bundles)}</span>
      <span class="pill"><span class="dot {"dot-ok" if dl_count else "dot-warn"}"></span><span class="pill-label">Downloaded Videos:</span> {dl_count} / {len(bundles)}</span>
      <span class="pill"><span class="pill-label">Pending Download:</span> {pend_count}</span>
      <span class="pill"><span class="pill-label">ZIP Exports:</span> {len(report.zip_exports)}</span>
      <span class="pill"><span class="pill-label">Downloaded Models &amp; Tools:</span> {assets_total}</span>
    </div>
    """

    if bundles:
        rows: list[str] = []
        for b in bundles:
            dl = bool(b.get("downloaded"))
            dl_cnt = int(b.get("download_count", 0))
            dl_at = str(b.get("last_downloaded_at") or "")
            via = str(b.get("last_via") or "")
            via_label = "ZIP" if via == "zip_export" else "MP4"
            dl_badge = (
                f'<span class="badge-dl">Downloaded &check; (&times;{dl_cnt} &middot; {html.escape(via_label)})</span>'
                f'<div style="font-size:11px;color:#94A3B8;margin-top:3px;">{html.escape(dl_at)}</div>'
                if dl
                else '<span class="badge-pend">Not Downloaded Yet</span>'
            )
            prompt_snip = str(b.get("prompt") or "")[:95]
            if len(str(b.get("prompt") or "")) > 95:
                prompt_snip += "..."
            scenes_cnt = int(b.get("scenes_count", 0))
            rows.append(
                f"""
                <tr>
                  <td>
                    <div style="font-weight:600;color:#F8FAFC;">{html.escape(str(b.get("title") or b["id"]))}</div>
                    <div style="font-size:11.5px;color:#94A3B8;margin-top:2px;">{html.escape(prompt_snip)}</div>
                    <code style="font-size:10.5px;color:#64748B;">{html.escape(b["id"])}</code>
                  </td>
                  <td>
                    <span class="badge-gen">Generated &check;</span>
                    <div style="font-size:11px;color:#94A3B8;margin-top:3px;">{scenes_cnt} scene(s)</div>
                  </td>
                  <td>{dl_badge}</td>
                  <td>
                    <div>{html.escape(str(b.get("quality") or "-"))} &middot; {b.get("duration_seconds", 0)}s</div>
                    <div style="font-size:11px;color:#94A3B8;">{html.escape(str(b.get("size_human") or ""))}</div>
                  </td>
                  <td style="font-size:11.5px;color:#94A3B8;">{html.escape(str(b.get("created_at") or ""))}</td>
                </tr>
                """
            )
        videos_table = f"""
        <table class="inv-table">
          <thead>
            <tr>
              <th>Video / Prompt</th>
              <th>Generated</th>
              <th>Downloaded Status</th>
              <th>Format &amp; Size</th>
              <th>Created</th>
            </tr>
          </thead>
          <tbody>{''.join(rows)}</tbody>
        </table>
        """
    else:
        videos_table = (
            '<div style="color:#94A3B8;font-size:12.5px;padding:6px 0;">'
            "No generated videos in Kaggle temporary storage yet. Enter a topic above to generate one."
            "</div>"
        )

    asset_chips: list[str] = []
    for m in report.models_detected:
        asset_chips.append(f'<span class="pill"><span class="pill-label">Model:</span> {html.escape(m)}</span>')
    for t in report.downloaded_tools:
        asset_chips.append(f'<span class="pill"><span class="pill-label">Tool:</span> {html.escape(t)}</span>')
    for z in report.zip_exports:
        asset_chips.append(
            f'<span class="pill"><span class="dot dot-ok"></span><span class="pill-label">ZIP:</span> '
            f'{html.escape(z["name"])} ({html.escape(z["size_human"])})</span>'
        )
    assets_html = (
        f'<div style="margin-top:10px;padding-top:10px;border-top:1px solid #1E293B;">'
        f'<div style="font-size:11.5px;font-weight:600;color:#94A3B8;margin-bottom:6px;text-transform:uppercase;letter-spacing:.04em;">'
        f'All Downloaded Assets &amp; Exports Scanned ({html.escape(report.namespace_root)})</div>'
        f'<div class="pill-row" style="margin-top:0;">{"".join(asset_chips) if asset_chips else "<span style=color:#64748B;font-size:12px;>No cached models, tools, or ZIP exports detected yet.</span>"}</div>'
        f"</div>"
    )

    return f'<div class="inv-box">{stats_bar}{videos_table}{assets_html}</div>'


def _library_state_raw(
    config: AppConfig,
    report: Any = None,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]], str | None, str, str]:
    bundles = list_video_bundles(config.paths)
    rep = report if report is not None else scan_temp_space(config.paths)
    gallery_items: list[tuple[str, str]] = []
    choices: list[tuple[str, str]] = []
    for b in bundles:
        dl_tag = "Downloaded ✓" if b.get("downloaded") else "Pending Download"
        caption = f"[Generated · {dl_tag}] {b['title']} ({b['duration_seconds']}s · {b['size_human']})"
        thumb = b["thumbnail_path"] or ""
        if thumb:
            gallery_items.append((thumb, caption))
        choices.append((f"[{dl_tag}] {b['title']} ({b['duration_seconds']}s · {b['size_human']}) — {b['id']}", b["id"]))
    default_id = choices[0][1] if choices else None
    dl_count = sum(1 for b in bundles if b.get("downloaded"))
    pend_count = len(bundles) - dl_count
    summary = (
        f"**{len(bundles)}** Generated · **{dl_count}** Downloaded · **{pend_count}** Pending Download · "
        f"**{len(rep.zip_exports)}** ZIP Export(s) · "
        f"**{len(rep.models_detected) + len(rep.downloaded_tools)}** Cached Model/Tool Download(s) "
        f"in `{config.paths.videos}`"
    )
    inv_html = _render_library_inventory_html(config, bundles, rep)
    return gallery_items, choices, default_id, summary, inv_html


def _library_state(
    config: AppConfig,
    report: Any = None,
    preferred_id: str | None = None,
) -> tuple[list[tuple[str, str]], Any, str, str]:
    gallery_items, choices, default_id, summary, inv_html = _library_state_raw(config, report=report)
    valid_ids = {cid for _, cid in choices}
    selected = preferred_id if (preferred_id and preferred_id in valid_ids) else default_id
    return gallery_items, gr.update(choices=choices, value=selected), summary, inv_html


def _load_bundle_details(config: AppConfig, video_id: str | None) -> tuple[str | None, str | None, str, str, str]:
    if not video_id:
        return None, None, "{}", "# Select a video from the library.", "Ready — generated videos appear here."
    bundles = {b["id"]: b for b in list_video_bundles(config.paths)}
    b = bundles.get(video_id)
    if not b:
        return None, None, "{}", "# Video bundle not found.", "Video not found."

    sb_text = "{}"
    if b["storyboard_path"] and Path(b["storyboard_path"]).exists():
        sb_text = Path(b["storyboard_path"]).read_text(encoding="utf-8")

    scenes_dir = Path(b["dir"]) / "scenes"
    code_parts: list[str] = []
    if scenes_dir.exists():
        for py in sorted(scenes_dir.glob("*.py")):
            code_parts.append(f"# === {py.name} ===\n{py.read_text(encoding='utf-8')}")
    code_text = "\n\n".join(code_parts) or "# No scene files recorded."
    dl_status = (
        f"Downloaded \u2713 (\u00d7{b.get('download_count', 1)}, {b.get('last_downloaded_at', '')})"
        if b.get("downloaded")
        else "Generated (Not downloaded yet)"
    )
    info = (
        f"**{b['title']}**  \n"
        f"Status: **{dl_status}**  \n"
        f"Prompt: _{b['prompt']}_  \n"
        f"Saved in temp space: `{b['video_path']}` ({b['size_human']}, {b['duration_seconds']}s)"
    )
    return b["video_path"], b["video_path"], sb_text, code_text, info


def _format_console_text(snap: JobSnapshot) -> str:
    logs_txt = "\n".join(snap.log_lines[-120:])
    if snap.status == "running" and snap.token_tail:
        return (logs_txt + "\n\n--- Live Token Stream ---\n" + snap.token_tail).strip()
    if snap.status == "error" and snap.error and snap.error not in logs_txt:
        return (logs_txt + f"\n\n[ERROR]\n{snap.error}").strip()
    return logs_txt


def _format_scene_codes(scene_codes: dict[int, str]) -> str:
    if not scene_codes:
        return "# Generated ManimCE scenes appear here."
    return "\n\n".join(f"# === Scene {k} ===\n{v}" for k, v in sorted(scene_codes.items()))


def _parse_edited_scene_codes(code_text: str) -> dict[int, str]:
    """Parse multi-scene editor text (`# === Scene N ===` or `# === scene_01.py ===`) into {idx: code}."""
    text = (code_text or "").strip()
    if not text or text.startswith("# No scene files") or text.startswith("# Generated ManimCE") or text.startswith("# Cleared"):
        return {}

    header_re = re.compile(r"^#\s*===\s*(?:Scene\s+(\d+)|scene_0*(\d+)\.py)\s*===\s*$", re.IGNORECASE | re.MULTILINE)
    matches = list(header_re.finditer(text))
    parsed: dict[int, str] = {}
    if matches:
        for i, m in enumerate(matches):
            idx_str = m.group(1) or m.group(2)
            start = m.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            body = text[start:end].strip()
            if idx_str and body:
                parsed[int(idx_str)] = body
        return parsed

    cls_match = re.search(r"class\s+Scene(\d+)\s*\(", text)
    if cls_match:
        return {int(cls_match.group(1)): text}
    return {}


def _render_unfinished_projects_html(projects: list[dict[str, Any]]) -> str:
    if not projects:
        return (
            '<div class="inv-box" style="margin-top:6px;">'
            '<div style="color:#94A3B8;font-size:12.5px;">'
            "No unfinished or paused projects in Kaggle temp space — all started projects have completed cleanly."
            "</div></div>"
        )
    rows: list[str] = []
    for p in projects:
        st = str(p.get("status") or "incomplete").lower()
        if st == "running":
            badge = '<span class="badge-gen">Running Live</span>'
        elif st in {"stopped", "interrupted"}:
            badge = f'<span class="badge-pend">{html.escape(st.title())} &middot; Resumable</span>'
        elif st == "error":
            badge = '<span class="badge-pend" style="border-color:#EF4444;color:#FECACA;">Error &middot; Editable/Resumable</span>'
        else:
            badge = f'<span class="badge-pend">{html.escape(st.title())}</span>'

        total = int(p.get("total_scenes", 0))
        verified = len(p.get("verified_scenes") or [])
        rendered = len(p.get("rendered_scenes") or [])
        sb_txt = "Storyboard &check;" if p.get("has_storyboard") else "Planning"
        ckpt_line = f"{sb_txt} &middot; {verified}/{total or '?'} scenes verified &middot; {rendered}/{total or '?'} rendered"
        err_snip = str(p.get("error") or "")[:90]
        rows.append(
            f"""
            <tr>
              <td>
                <div style="font-weight:600;color:#F8FAFC;">{html.escape(str(p.get("title") or p["id"]))}</div>
                <div style="font-size:11.5px;color:#94A3B8;margin-top:2px;">{html.escape(str(p.get("prompt") or "")[:90])}</div>
                <code style="font-size:10.5px;color:#64748B;">{html.escape(p["id"])}</code>
              </td>
              <td>{badge}</td>
              <td>
                <div><strong>{html.escape(str(p.get("stage") or ""))}</strong> ({int(float(p.get("progress", 0.0)) * 100)}%)</div>
                <div style="font-size:11px;color:#94A3B8;margin-top:3px;">{ckpt_line}</div>
                {f'<div style="font-size:11px;color:#FCA5A5;margin-top:2px;">{html.escape(err_snip)}</div>' if err_snip else ''}
              </td>
              <td>{html.escape(str(p.get("size_human") or "0 B"))}</td>
              <td style="font-size:11.5px;color:#94A3B8;">{html.escape(str(p.get("updated_at") or ""))}</td>
            </tr>
            """
        )
    return f"""
    <div class="inv-box" style="margin-top:6px;">
      <table class="inv-table">
        <thead>
          <tr>
            <th>Unfinished Project / Prompt</th>
            <th>Status</th>
            <th>Saved Checkpoints</th>
            <th>Disk</th>
            <th>Updated</th>
          </tr>
        </thead>
        <tbody>{''.join(rows)}</tbody>
      </table>
    </div>
    """


def _pending_state_raw(
    config: AppConfig,
    active_job_id: str = "",
    preferred_id: str | None = None,
) -> tuple[list[tuple[str, str]], str | None, str, str, list[dict[str, Any]]]:
    pending = list_unfinished_projects(config.paths, active_job_id=active_job_id)
    choices: list[tuple[str, str]] = []
    for p in pending:
        total = int(p.get("total_scenes", 0))
        verified = len(p.get("verified_scenes") or [])
        label = (
            f"[{str(p.get('status', 'pending')).upper()} · {p.get('stage', '')} · {verified}/{total or '?'} scenes] "
            f"{p['title']} ({p['size_human']}) — {p['id']}"
        )
        choices.append((label, p["id"]))
    valid_ids = {cid for _, cid in choices}
    selected = preferred_id if (preferred_id and preferred_id in valid_ids) else (choices[0][1] if choices else None)
    summary = (
        f"**{len(pending)}** unfinished / paused project(s) with saved checkpoints in `{config.paths.videos}`"
        if pending
        else f"**0** unfinished projects in `{config.paths.videos}`"
    )
    html_tbl = _render_unfinished_projects_html(pending)
    return choices, selected, summary, html_tbl, pending


def create_ui(
    config: AppConfig,
    llm_manager: LLMManager,
    orchestrator: ExplainerOrchestrator,
    public_url_holder: dict[str, str] | None = None,
    startup_state: dict[str, Any] | None = None,
) -> tuple[gr.Blocks, dict[str, Any]]:
    """Build the dark-themed Gradio studio UI with refresh/reconnect persistence."""
    public_url_holder = public_url_holder or {"url": ""}
    startup_state = startup_state if startup_state is not None else {"ready": True, "phase": "Ready", "error": ""}
    dark_theme = _build_dark_theme()

    blocks_params = inspect.signature(gr.Blocks.__init__).parameters
    launch_params = inspect.signature(gr.Blocks.launch).parameters

    blocks_kwargs: dict[str, Any] = {"title": config.app_name}
    style_kwargs: dict[str, Any] = {}
    if "theme" in blocks_params:
        blocks_kwargs["theme"] = dark_theme
    elif "theme" in launch_params:
        style_kwargs["theme"] = dark_theme

    if "css" in blocks_params:
        blocks_kwargs["css"] = CUSTOM_CSS
    elif "css" in launch_params:
        style_kwargs["css"] = CUSTOM_CSS

    if "head" in blocks_params:
        blocks_kwargs["head"] = HEAD_RESILIENCE_SCRIPT
    elif "head" in launch_params:
        style_kwargs["head"] = HEAD_RESILIENCE_SCRIPT

    voices = list(config.tts.get("available_voices", ["af_heart", "am_adam"]))
    default_voice = str(config.tts.get("default_voice", voices[0]))

    telemetry_lock = threading.Lock()
    telemetry_cache: dict[str, Any] = {
        "ts": 0.0,
        "header_html": "",
        "scan_md": "",
        "res_md": "",
        "sig": "",
        "report": None,
    }

    def _get_telemetry(force: bool = False, probe_llm: bool = False) -> tuple[str, str, str, str, Any]:
        now = time.monotonic()
        with telemetry_lock:
            url_now = public_url_holder.get("url", "")
            st_sig = f"{startup_state.get('ready')}|{startup_state.get('phase')}|{startup_state.get('error')}|{url_now}"
            if (
                not force
                and not probe_llm
                and telemetry_cache["header_html"]
                and telemetry_cache["report"] is not None
                and (now - telemetry_cache["ts"]) < 5.0
                and st_sig == telemetry_cache.get("st_sig")
            ):
                return (
                    telemetry_cache["header_html"],
                    telemetry_cache["scan_md"],
                    telemetry_cache["res_md"],
                    telemetry_cache["sig"],
                    telemetry_cache["report"],
                )

            gpus = detect_gpus()
            report = scan_temp_space(config.paths)
            hdr = _render_header_from_telemetry(
                config,
                llm_manager,
                gpus,
                report,
                public_url=url_now,
                startup_state=startup_state,
            )
            scan_md = format_temp_space_markdown(report)
            if probe_llm or not telemetry_cache["res_md"] or not startup_state.get("resources_md"):
                res_dict = scan_runtime_resources(
                    config.paths,
                    llm_port=config.llm_port,
                    mock_llm=config.mock_llm,
                    active_job_id=orchestrator.get_snapshot().job_id if orchestrator.is_running else "",
                )
                res_md = format_resource_scan_markdown(res_dict)
            else:
                res_md = str(startup_state.get("resources_md") or telemetry_cache["res_md"])
            sig = (
                f"{st_sig}|{report.videos_count}|{report.downloaded_videos_count}|{report.in_progress_videos_count}|"
                f"{len(report.zip_exports)}|{len(report.models_detected)}|{len(report.downloaded_tools)}|"
                f"{report.disk_free_bytes}|{int(now)}"
            )
            telemetry_cache.update(
                {
                    "ts": now,
                    "st_sig": st_sig,
                    "header_html": hdr,
                    "scan_md": scan_md,
                    "res_md": res_md,
                    "sig": sig,
                    "report": report,
                }
            )
            return hdr, scan_md, res_md, sig, report

    init_hdr, init_scan_md, init_res_md, _, init_report = _get_telemetry(force=True, probe_llm=False)
    init_snap = orchestrator.get_snapshot()

    with gr.Blocks(**blocks_kwargs) as demo:
        client_state = gr.State(value=None)
        loaded_project_id = gr.State(value=init_snap.job_id or "")
        header_html = gr.HTML(init_hdr)

        with gr.Row(equal_height=False):
            # LEFT SIDE: Clean Single-Column Prompt & Controls
            with gr.Column(scale=4, elem_classes=["side-card"]):
                gr.HTML('<div class="section-kicker">Prompt &amp; Controls</div>')
                prompt_box = gr.Textbox(
                    label="Topic or Question",
                    show_label=False,
                    placeholder="Ask anything to turn into a narrated 3Blue1Brown-style animated video...",
                    lines=5,
                )
                with gr.Row():
                    generate_btn = gr.Button(
                        "Generate Video",
                        variant="primary",
                        scale=3,
                        interactive=(init_snap.status != "running"),
                    )
                    stop_btn = gr.Button("Stop", variant="stop", scale=1)
                    reconnect_btn = gr.Button(
                        "Sync",
                        variant="secondary",
                        scale=1,
                        elem_id="studio-sync-btn",
                    )

                gr.HTML('<div class="section-kicker" style="margin-top:12px;">Quick Topics</div>')
                ex_btns: list[gr.Button] = []
                for short_lbl, _ in EXAMPLE_PROMPTS:
                    ex_btns.append(gr.Button(short_lbl, size="sm", elem_classes=["topic-btn"]))

                with gr.Accordion("Video Settings", open=False):
                    with gr.Row():
                        target_len_dd = gr.Dropdown(
                            label="Target Length",
                            choices=list(LENGTH_OPTIONS.keys()),
                            value="1 minute (standard)",
                        )
                        quality_dd = gr.Dropdown(
                            label="Quality",
                            choices=["480p15", "720p30", "1080p30"],
                            value=str(config.pipeline.get("default_quality", "720p30")),
                        )
                    with gr.Row():
                        narration_chk = gr.Checkbox(
                            label="Voice Narration",
                            value=bool(config.tts.get("enabled_by_default", True)),
                        )
                        subtitles_chk = gr.Checkbox(
                            label="Burn Subtitles",
                            value=bool(config.pipeline.get("subtitles_burn_in", True)),
                        )
                    voice_dd = gr.Dropdown(label="Narrator Voice", choices=voices, value=default_voice)
                    with gr.Row():
                        audience_dd = gr.Dropdown(
                            label="Audience",
                            choices=["beginner", "intermediate", "expert"],
                            value=str(config.pipeline.get("default_audience", "intermediate")),
                        )
                        style_dd = gr.Dropdown(
                            label="Visual Style",
                            choices=["Midnight", "Chalkboard", "Light"],
                            value=str(config.pipeline.get("default_style", "Midnight")),
                        )
                    max_fix_slider = gr.Slider(
                        label="Max Fix Retries per Scene",
                        minimum=1,
                        maximum=6,
                        step=1,
                        value=int(config.pipeline.get("default_max_fix_attempts", 4)),
                    )

            # RIGHT SIDE: Clean Hero Video Player + Stage Strip + Tabs
            with gr.Column(scale=8, elem_classes=["main-card"]):
                gr.HTML('<div class="section-kicker">Explainer Video Preview</div>')
                video_player = gr.Video(
                    label="Generated Video",
                    show_label=False,
                    interactive=False,
                    height=430,
                    elem_classes=["video-hero"],
                )
                with gr.Row():
                    selected_info_md = gr.Markdown("Ready — enter a prompt on the left and click **Generate Video**.")
                    download_video_btn = gr.DownloadButton("Download MP4", variant="secondary")

                init_msg = (
                    f"Warming up model backend: {startup_state.get('phase', 'Loading...')}"
                    if not startup_state.get("ready", True)
                    else init_snap.message
                )
                stage_html = gr.HTML(
                    _render_stage_html(
                        init_snap.stage,
                        init_snap.progress,
                        init_msg,
                        is_running=(init_snap.status == "running"),
                    )
                )

                with gr.Tabs():
                    with gr.Tab("Live Console"):
                        live_log_box = gr.Textbox(
                            label="Pipeline Progress & Streamed Tokens",
                            show_label=False,
                            lines=10,
                            max_lines=16,
                            interactive=False,
                            value=_format_console_text(init_snap),
                        )
                    with gr.Tab("Storyboard"):
                        storyboard_view = gr.Code(
                            label="Planned Storyboard JSON (Editable)",
                            language="json",
                            interactive=True,
                            value=init_snap.storyboard_json or "{}",
                        )
                    with gr.Tab("Scene Code"):
                        code_view = gr.Code(
                            label="Generated ManimCE Scenes (Editable)",
                            language="python",
                            interactive=True,
                            value=_format_scene_codes(init_snap.scene_codes),
                        )
                    with gr.Tab("Temp Storage & Resources"):
                        scan_btn = gr.Button("Scan Resources, Models & Projects Now", size="sm")
                        resource_scanner_md = gr.Markdown(init_res_md)
                        temp_scanner_md = gr.Markdown(init_scan_md)

                with gr.Row():
                    edit_target_md = gr.Markdown(
                        f"Loaded Project: `{init_snap.job_id}`" if init_snap.job_id else "Editor Mode: New Project"
                    )
                    rerender_scope_dd = gr.Dropdown(
                        label="Continue / Edit Scope",
                        choices=[
                            "Auto (Resume checkpoint & apply edits)",
                            "Re-render Final Video from Edited Code",
                            "Regenerate All Scenes from Storyboard",
                        ],
                        value="Auto (Resume checkpoint & apply edits)",
                        scale=2,
                    )
                    apply_edits_btn = gr.Button(
                        "Continue / Apply Edits & Render",
                        variant="secondary",
                        scale=1,
                        interactive=(init_snap.status != "running"),
                    )

        # BOTTOM: Unfinished Projects (Resume / Edit) + Session Video Library & Downloads Card
        with gr.Column(elem_classes=["library-card"]):
            with gr.Row():
                gr.HTML('<div class="section-kicker" style="margin-top:6px;">Unfinished / Pending Projects &amp; Session Video Library</div>')
                refresh_lib_btn = gr.Button("Refresh Library & Downloads", size="sm")
                download_all_btn = gr.DownloadButton("Download All (.zip)", size="sm")
                clear_all_btn = gr.Button("Clear All", variant="stop", size="sm")

            init_p_choices, init_p_default, init_p_sum, init_p_html, _ = _pending_state_raw(
                config, active_job_id=init_snap.job_id if init_snap.status == "running" else ""
            )
            unfinished_summary_md = gr.Markdown(init_p_sum)
            unfinished_inventory_html = gr.HTML(init_p_html)
            with gr.Row():
                pending_select = gr.Dropdown(
                    label="Select Unfinished / Pending Project to Continue or Edit",
                    choices=init_p_choices,
                    value=init_p_default,
                    scale=4,
                )
                resume_pending_btn = gr.Button(
                    "Continue Project",
                    variant="primary",
                    scale=1,
                    interactive=(init_snap.status != "running"),
                )
                load_pending_btn = gr.Button("Load into Editor", variant="secondary", scale=1)
                delete_pending_btn = gr.Button("Delete Pending", variant="secondary", scale=1)

            gr.HTML('<div class="section-kicker" style="margin-top:14px;">Completed Videos &amp; Downloads Inventory</div>')
            init_gallery, init_choices, init_default, init_sum, init_inv_html = _library_state_raw(
                config, report=init_report
            )
            library_summary_md = gr.Markdown(init_sum)

            library_gallery = gr.Gallery(
                label="Generated Videos",
                show_label=False,
                value=init_gallery,
                columns=4,
                height=210,
                allow_preview=False,
                object_fit="cover",
            )
            with gr.Row():
                library_select = gr.Dropdown(
                    label="Select Completed Video",
                    choices=init_choices,
                    value=init_default,
                    scale=4,
                )
                load_selected_btn = gr.Button("Play Selected", variant="secondary", scale=1)
                load_completed_btn = gr.Button("Edit Video", variant="secondary", scale=1)
                delete_selected_btn = gr.Button("Delete", variant="secondary", scale=1)

            library_inventory_html = gr.HTML(init_inv_html)

        poll_timer = gr.Timer(value=1.2, active=True) if hasattr(gr, "Timer") else None

        sync_outputs: list[Any] = [
            client_state,
            loaded_project_id,
            generate_btn,
            resume_pending_btn,
            apply_edits_btn,
            prompt_box,
            target_len_dd,
            quality_dd,
            narration_chk,
            subtitles_chk,
            voice_dd,
            audience_dd,
            style_dd,
            max_fix_slider,
            stage_html,
            live_log_box,
            video_player,
            download_video_btn,
            storyboard_view,
            code_view,
            edit_target_md,
            selected_info_md,
            pending_select,
            unfinished_summary_md,
            unfinished_inventory_html,
            library_gallery,
            library_select,
            library_summary_md,
            library_inventory_html,
            header_html,
            resource_scanner_md,
            temp_scanner_md,
        ]
        if poll_timer is not None:
            sync_outputs.append(poll_timer)
        _out_idx = {id(comp): i for i, comp in enumerate(sync_outputs)}

        def _compute_stage_for_snap(snap: JobSnapshot) -> tuple[str, str]:
            """Return (stage_html, friendly_error_or_empty) matching startup + job state."""
            if startup_state.get("error") and snap.status != "running":
                err = str(startup_state["error"])
                return _render_stage_html("Done", 1.0, "Backend startup failed.", error_text=err), err
            if not startup_state.get("ready", True) and snap.status == "idle":
                msg = f"Warming up model backend: {startup_state.get('phase', 'Loading...')}"
                return _render_stage_html("Planning", 0.0, msg), ""
            if snap.status == "running":
                return _render_stage_html(snap.stage, snap.progress, snap.message, is_running=True), ""
            if snap.status == "done":
                return _render_stage_html("Done", 1.0, snap.message or "Explainer video ready!"), ""
            if snap.status in {"error", "cancelled", "interrupted"}:
                err_msg = _friendly_error(snap.error or "Generation stopped.")
                return _render_stage_html("Done", 1.0, snap.message or "Stopped.", error_text=err_msg), err_msg
            ready_msg = (
                f"Model ready ({llm_manager.status.active_backend}, {llm_manager.status.tokens_per_second:.1f} tok/s) — ready to generate."
                if startup_state.get("ready", True)
                else snap.message
            )
            return _render_stage_html("Planning", 0.0, ready_msg), ""

        def _sync_ui_snapshot(
            prev_state: dict[str, Any] | None,
            *,
            force_full: bool = False,
            force_telemetry: bool = False,
        ) -> tuple[Any, ...]:
            snap = orchestrator.get_snapshot()
            is_fresh_client = prev_state is None
            prev = prev_state or {}

            is_active_or_warming = (snap.status == "running") or (not startup_state.get("ready", True))
            desired_timer_val = 1.2 if is_active_or_warming else 4.0

            hdr, scan_md, res_md, telem_sig, rep = _get_telemetry(force=(force_telemetry or is_fresh_client))
            bundles = list_video_bundles(config.paths)
            active_id = snap.job_id if snap.status == "running" else ""
            p_choices, p_default, p_sum, p_html, pending_list = _pending_state_raw(config, active_job_id=active_id)
            lib_sig = (
                "|".join(f"{b['id']}:{int(bool(b.get('downloaded')))}:{int(b.get('download_count', 0))}" for b in bundles)
                + f"||zips:{len(rep.zip_exports)}||models:{len(rep.models_detected)}||tools:{len(rep.downloaded_tools)}"
            )
            pending_sig = "|".join(
                f"{p['id']}:{p['status']}:{p['stage']}:{len(p['verified_scenes'])}:{len(p['rendered_scenes'])}"
                for p in pending_list
            )
            startup_sig = f"{startup_state.get('ready')}|{startup_state.get('phase')}|{startup_state.get('error')}"

            nothing_changed = (
                not is_fresh_client
                and not force_full
                and prev.get("job_seq") == snap.seq
                and prev.get("startup_sig") == startup_sig
                and prev.get("lib_sig") == lib_sig
                and prev.get("pending_sig") == pending_sig
                and prev.get("telem_sig") == telem_sig
                and prev.get("timer_val") == desired_timer_val
            )
            if nothing_changed:
                no_ops = [gr.update() for _ in range(len(sync_outputs))]
                return tuple(no_ops)

            new_state = {
                "job_seq": snap.seq,
                "job_id": snap.job_id,
                "sb_seq": snap.sb_seq,
                "code_seq": snap.code_seq,
                "video_seq": snap.video_seq,
                "status": snap.status,
                "startup_sig": startup_sig,
                "lib_sig": lib_sig,
                "pending_sig": pending_sig,
                "telem_sig": telem_sig,
                "timer_val": desired_timer_val,
            }

            hydrate_form = is_fresh_client or (
                force_full
                and snap.status == "running"
                and prev.get("job_id") != snap.job_id
            )
            req_cfg = snap.request or {}
            prompt_upd = snap.prompt if (hydrate_form and snap.prompt) else gr.update()
            len_upd = (
                _length_label_for_seconds(req_cfg.get("target_length_seconds", 60))
                if (hydrate_form and req_cfg)
                else gr.update()
            )
            qual_upd = (
                str(req_cfg.get("quality", config.pipeline.get("default_quality", "720p30")))
                if (hydrate_form and req_cfg)
                else gr.update()
            )
            narr_upd = (
                bool(req_cfg.get("narration_enabled", True))
                if (hydrate_form and "narration_enabled" in req_cfg)
                else gr.update()
            )
            subs_upd = (
                bool(req_cfg.get("burn_subtitles", True))
                if (hydrate_form and "burn_subtitles" in req_cfg)
                else gr.update()
            )
            voice_upd = (
                str(req_cfg.get("voice", default_voice))
                if (hydrate_form and req_cfg.get("voice") in voices)
                else gr.update()
            )
            aud_upd = (
                str(req_cfg.get("audience_level", "intermediate"))
                if (hydrate_form and req_cfg.get("audience_level"))
                else gr.update()
            )
            style_upd = (
                str(req_cfg.get("style", "Midnight"))
                if (hydrate_form and req_cfg.get("style"))
                else gr.update()
            )
            fix_upd = (
                int(req_cfg.get("max_fix_attempts", 4))
                if (hydrate_form and "max_fix_attempts" in req_cfg)
                else gr.update()
            )

            not_running = snap.status != "running"
            gen_btn_upd = gr.update(interactive=not_running)
            res_btn_upd = gr.update(interactive=not_running)
            edit_btn_upd = gr.update(interactive=not_running)
            loaded_id_upd = snap.job_id if (hydrate_form and snap.job_id) else gr.update()
            edit_target_upd = (
                f"Loaded Project: `{snap.job_id}` ({snap.status})"
                if (hydrate_form and snap.job_id)
                else gr.update()
            )

            stage_changed = (
                is_fresh_client
                or force_full
                or prev.get("job_seq") != snap.seq
                or prev.get("startup_sig") != startup_sig
            )
            if stage_changed:
                stg_html, _ = _compute_stage_for_snap(snap)
                log_upd = _format_console_text(snap)
            else:
                stg_html = gr.update()
                log_upd = gr.update()

            sb_upd = (
                snap.storyboard_json or "{}"
                if (is_fresh_client or force_full or prev.get("sb_seq") != snap.sb_seq)
                else gr.update()
            )
            code_upd = (
                _format_scene_codes(snap.scene_codes)
                if (is_fresh_client or force_full or prev.get("code_seq") != snap.code_seq)
                else gr.update()
            )

            video_changed = is_fresh_client or force_full or (prev.get("video_seq") != snap.video_seq)
            vid_upd: Any = gr.update()
            dl_upd: Any = gr.update()
            info_upd: Any = gr.update()

            if video_changed:
                vid_file = Path(snap.final_video_path) if snap.final_video_path else None
                if vid_file and vid_file.exists():
                    vid_str = str(vid_file)
                    vid_upd = vid_str
                    dl_upd = vid_str
                    info_upd = (
                        f"**{snap.manifest.get('title', 'Explainer Video')}**  \n"
                        f"Saved in temp space: `{vid_str}` ({snap.manifest.get('duration_seconds', 0)}s)"
                    )
                elif snap.status == "running":
                    vid_upd = None
                    dl_upd = None
                    info_upd = f"Generating video in background: **{snap.stage}** ({int(snap.progress * 100)}%)..."
                elif snap.status in {"error", "cancelled", "interrupted"}:
                    info_upd = _friendly_error(snap.error or "Generation stopped.")
                elif is_fresh_client:
                    info_upd = "Ready — enter a prompt on the left and click **Generate Video**."
            elif snap.status == "running" and stage_changed:
                info_upd = f"Generating video in background: **{snap.stage}** ({int(snap.progress * 100)}%)..."

            pend_changed = is_fresh_client or force_full or (prev.get("pending_sig") != pending_sig)
            if pend_changed:
                p_dd_upd: Any = gr.update(choices=p_choices, value=p_default)
            else:
                p_dd_upd = gr.update()
                p_sum = gr.update()
                p_html = gr.update()

            lib_changed = is_fresh_client or force_full or (prev.get("lib_sig") != lib_sig)
            if lib_changed:
                gal_items, choices, default_id, sum_upd, inv_upd = _library_state_raw(config, report=rep)
                dd_upd: Any = gr.update(choices=choices, value=default_id)
                gal_upd: Any = gal_items
            else:
                gal_upd = gr.update()
                dd_upd = gr.update()
                sum_upd = gr.update()
                inv_upd = gr.update()

            telem_changed = is_fresh_client or force_telemetry or (prev.get("telem_sig") != telem_sig)
            hdr_upd = hdr if telem_changed else gr.update()
            res_md_upd = res_md if telem_changed else gr.update()
            scan_upd = scan_md if telem_changed else gr.update()

            result: list[Any] = [
                new_state,
                loaded_id_upd,
                gen_btn_upd,
                res_btn_upd,
                edit_btn_upd,
                prompt_upd,
                len_upd,
                qual_upd,
                narr_upd,
                subs_upd,
                voice_upd,
                aud_upd,
                style_upd,
                fix_upd,
                stg_html,
                log_upd,
                vid_upd,
                dl_upd,
                sb_upd,
                code_upd,
                edit_target_upd,
                info_upd,
                p_dd_upd,
                p_sum,
                p_html,
                gal_upd,
                dd_upd,
                sum_upd,
                inv_upd,
                hdr_upd,
                res_md_upd,
                scan_upd,
            ]
            if poll_timer is not None:
                timer_upd = (
                    gr.update(value=desired_timer_val, active=True)
                    if (is_fresh_client or prev.get("timer_val") != desired_timer_val)
                    else gr.update()
                )
                result.append(timer_upd)
            return tuple(result)

        # --- Event Handlers ---
        for btn, (_, full_prompt) in zip(ex_btns, EXAMPLE_PROMPTS):
            btn.click(fn=lambda t=full_prompt: t, inputs=None, outputs=prompt_box, queue=False)

        def _refresh_all_panels(selected_completed: str | None = None, selected_pending: str | None = None, probe_llm: bool = False):
            hdr, scan_md, res_md, _, rep = _get_telemetry(force=True, probe_llm=probe_llm)
            snap_now = orchestrator.get_snapshot()
            active_id = snap_now.job_id if snap_now.status == "running" else ""
            p_choices, p_default, p_sum, p_html, _ = _pending_state_raw(
                config, active_job_id=active_id, preferred_id=selected_pending
            )
            gal, dd, summ, inv_html = _library_state(config, report=rep, preferred_id=selected_completed)
            return (
                gr.update(choices=p_choices, value=p_default),
                p_sum,
                p_html,
                gal,
                dd,
                summ,
                inv_html,
                hdr,
                res_md,
                scan_md,
            )

        panel_refresh_outputs = [
            pending_select,
            unfinished_summary_md,
            unfinished_inventory_html,
            library_gallery,
            library_select,
            library_summary_md,
            library_inventory_html,
            header_html,
            resource_scanner_md,
            temp_scanner_md,
        ]

        scan_btn.click(
            fn=lambda: _refresh_all_panels(probe_llm=True),
            inputs=None,
            outputs=panel_refresh_outputs,
            queue=False,
        )

        refresh_lib_btn.click(
            fn=lambda sel_c, sel_p: _refresh_all_panels(sel_c, sel_p, probe_llm=True),
            inputs=[library_select, pending_select],
            outputs=panel_refresh_outputs,
            queue=False,
        )

        def _on_track_mp4_download(video_val: Any, selected_id: str | None, pending_id: str | None):
            vid_path_str = _extract_video_path(video_val)
            target_id = (
                resolve_video_bundle_id(config.paths, vid_path_str)
                or resolve_video_bundle_id(config.paths, selected_id)
                or resolve_video_bundle_id(config.paths, orchestrator.get_snapshot().job_id)
            )
            if target_id:
                record_video_download(config.paths, target_id, via="direct_mp4")
            return _refresh_all_panels(target_id or selected_id, pending_id, probe_llm=False)

        download_video_btn.click(
            fn=_on_track_mp4_download,
            inputs=[video_player, library_select, pending_select],
            outputs=panel_refresh_outputs,
            queue=False,
        )

        demo.load(
            fn=lambda st: _sync_ui_snapshot(st, force_full=True, force_telemetry=True),
            inputs=[client_state],
            outputs=sync_outputs,
            queue=False,
            show_progress="hidden",
        )

        reconnect_btn.click(
            fn=lambda st: _sync_ui_snapshot(st, force_full=True, force_telemetry=True),
            inputs=[client_state],
            outputs=sync_outputs,
            queue=False,
            show_progress="hidden",
        )

        if poll_timer is not None:
            poll_timer.tick(
                fn=lambda st: _sync_ui_snapshot(st, force_full=False, force_telemetry=False),
                inputs=[client_state],
                outputs=sync_outputs,
                queue=False,
                show_progress="hidden",
                trigger_mode="always_last",
            )

        def _on_select_bundle(vid_id: str | None):
            vpath, dl_path, sb_txt, code_txt, info = _load_bundle_details(config, vid_id)
            target_lbl = f"Loaded Completed Video: `{vid_id}`" if vid_id else "Editor Mode: New Project"
            return vid_id or "", vpath, dl_path, sb_txt, code_txt, target_lbl, info

        load_selected_btn.click(
            fn=_on_select_bundle,
            inputs=[library_select],
            outputs=[
                loaded_project_id,
                video_player,
                download_video_btn,
                storyboard_view,
                code_view,
                edit_target_md,
                selected_info_md,
            ],
            queue=False,
        )

        def _on_gallery_select(evt: gr.SelectData):
            bundles = list_video_bundles(config.paths)
            if 0 <= evt.index < len(bundles):
                vid_id = bundles[evt.index]["id"]
                vpath, dl_path, sb_txt, code_txt, info = _load_bundle_details(config, vid_id)
                return vid_id, vid_id, vpath, dl_path, sb_txt, code_txt, f"Loaded Completed Video: `{vid_id}`", info
            return "", None, None, None, "{}", "# None", "Editor Mode: New Project", "No video selected."

        library_gallery.select(
            fn=_on_gallery_select,
            inputs=None,
            outputs=[
                loaded_project_id,
                library_select,
                video_player,
                download_video_btn,
                storyboard_view,
                code_view,
                edit_target_md,
                selected_info_md,
            ],
            queue=False,
        )

        def _load_project_into_editor(proj_id: str | None):
            if not proj_id:
                return tuple([gr.update()] * 18)
            proj = load_project_bundle(config.paths, proj_id)
            if not proj:
                res = [gr.update()] * 18
                res[17] = f"Project `{proj_id}` could not be loaded from temp storage."
                return tuple(res)

            rcfg = proj.get("request") or {}
            vpath = proj.get("video_path")
            ckpt = proj.get("checkpoint") or {}
            status_lbl = "Completed" if proj.get("completed") else str(ckpt.get("status") or "unfinished")
            stage_lbl = str(ckpt.get("stage") or ("Done" if proj.get("completed") else "Planning"))
            prog_val = float(ckpt.get("progress") or (1.0 if proj.get("completed") else 0.0))
            info = (
                f"**Loaded Project `{proj['id']}` ({status_lbl})**  \n"
                f"Prompt: _{proj['prompt']}_  \n"
                f"Edit the Prompt, Settings, Storyboard JSON, or Scene Code, then click **Continue / Apply Edits & Render**."
            )
            voice_val = str(rcfg.get("voice", default_voice))
            if voice_val not in voices:
                voice_val = default_voice
            return (
                proj["id"],
                proj["prompt"] or gr.update(),
                _length_label_for_seconds(rcfg.get("target_length_seconds", 60)),
                str(rcfg.get("quality", config.pipeline.get("default_quality", "720p30"))),
                bool(rcfg.get("narration_enabled", True)),
                bool(rcfg.get("burn_subtitles", True)),
                voice_val,
                str(rcfg.get("audience_level", "intermediate")),
                str(rcfg.get("style", "Midnight")),
                int(rcfg.get("max_fix_attempts", 4)),
                _render_stage_html(stage_lbl, prog_val, f"Loaded {proj['id']} ({status_lbl}) — ready to continue or edit."),
                proj.get("log_text") or "",
                vpath,
                vpath,
                proj.get("storyboard_json") or "{}",
                proj.get("code_text") or "# No scene files recorded yet.",
                f"Loaded Project: `{proj['id']}` ({status_lbl})",
                info,
            )

        editor_load_outputs = [
            loaded_project_id,
            prompt_box,
            target_len_dd,
            quality_dd,
            narration_chk,
            subtitles_chk,
            voice_dd,
            audience_dd,
            style_dd,
            max_fix_slider,
            stage_html,
            live_log_box,
            video_player,
            download_video_btn,
            storyboard_view,
            code_view,
            edit_target_md,
            selected_info_md,
        ]

        load_pending_btn.click(
            fn=_load_project_into_editor,
            inputs=[pending_select],
            outputs=editor_load_outputs,
            queue=False,
        )

        load_completed_btn.click(
            fn=_load_project_into_editor,
            inputs=[library_select],
            outputs=editor_load_outputs,
            queue=False,
        )

        def _on_delete_pending(pend_id: str | None, sel_c: str | None):
            if pend_id:
                delete_video_bundle(config.paths, pend_id)
                orchestrator.clear_deleted_video(pend_id)
            return _refresh_all_panels(sel_c, None, probe_llm=False)

        delete_pending_btn.click(
            fn=_on_delete_pending,
            inputs=[pending_select, library_select],
            outputs=panel_refresh_outputs,
            queue=False,
        )

        def _on_delete_selected(vid_id: str | None, pend_id: str | None):
            if vid_id:
                delete_video_bundle(config.paths, vid_id)
                orchestrator.clear_deleted_video(vid_id)
            return _refresh_all_panels(None, pend_id, probe_llm=False)

        delete_selected_btn.click(
            fn=_on_delete_selected,
            inputs=[library_select, pending_select],
            outputs=panel_refresh_outputs,
            queue=False,
        )

        def _on_clear_all():
            clear_all_videos(config.paths)
            orchestrator.clear_deleted_video(None)
            panels = _refresh_all_panels(None, None, probe_llm=False)
            return (
                "",
                *panels,
                None,
                None,
                "{}",
                "# Cleared.",
                "Editor Mode: New Project",
                "Library cleared.",
            )

        clear_all_btn.click(
            fn=_on_clear_all,
            inputs=None,
            outputs=[
                loaded_project_id,
                *panel_refresh_outputs,
                video_player,
                download_video_btn,
                storyboard_view,
                code_view,
                edit_target_md,
                selected_info_md,
            ],
            queue=False,
        )

        def _prepare_zip(sel_c: str | None, sel_p: str | None):
            zp = create_library_zip(config.paths)
            panels = _refresh_all_panels(sel_c, sel_p, probe_llm=False)
            return (str(zp) if zp else None, *panels)

        download_all_btn.click(
            fn=_prepare_zip,
            inputs=[library_select, pending_select],
            outputs=[download_all_btn, *panel_refresh_outputs],
            queue=False,
        )

        def _on_stop():
            orchestrator.cancel_current()
            return "Stopping cleanly — partial progress is preserved so you can continue anytime..."

        stop_btn.click(fn=_on_stop, inputs=None, outputs=[selected_info_md], queue=False)

        def _startup_not_ready_result(prev_state: dict[str, Any] | None) -> tuple[Any, ...]:
            err = str(startup_state.get("error") or "")
            msg = (
                f"Model startup failed: {err}"
                if err
                else f"Model backend is still initializing ({startup_state.get('phase', 'loading...')}). Wait until the Engine badge turns green."
            )
            res = list(_sync_ui_snapshot(prev_state, force_full=False, force_telemetry=True))
            res[_out_idx[id(generate_btn)]] = gr.update(interactive=True)
            res[_out_idx[id(resume_pending_btn)]] = gr.update(interactive=True)
            res[_out_idx[id(apply_edits_btn)]] = gr.update(interactive=True)
            res[_out_idx[id(stage_html)]] = _render_stage_html("Planning", 0.0, "Waiting for model server.", msg)
            res[_out_idx[id(selected_info_md)]] = msg
            return tuple(res)

        def _on_resume_selected(prev_state: dict[str, Any] | None, pend_id: str | None) -> tuple[Any, ...]:
            if not startup_state.get("ready", True):
                return _startup_not_ready_result(prev_state)
            if not pend_id:
                res = list(_sync_ui_snapshot(prev_state, force_full=False, force_telemetry=False))
                res[_out_idx[id(selected_info_md)]] = "Select an unfinished project first."
                return tuple(res)
            bundle = load_project_bundle(config.paths, pend_id)
            if not bundle:
                res = list(_sync_ui_snapshot(prev_state, force_full=True, force_telemetry=True))
                res[_out_idx[id(selected_info_md)]] = f"Unfinished project `{pend_id}` not found."
                return tuple(res)
            rcfg = bundle.get("request") or {}
            req = JobRequest(
                prompt=bundle["prompt"] or "Explainer Video",
                target_length_seconds=int(rcfg.get("target_length_seconds", 60)),
                quality=str(rcfg.get("quality", config.pipeline.get("default_quality", "720p30"))),
                narration_enabled=bool(rcfg.get("narration_enabled", True)),
                voice=str(rcfg.get("voice", default_voice)),
                burn_subtitles=bool(rcfg.get("burn_subtitles", True)),
                audience_level=str(rcfg.get("audience_level", "intermediate")),
                style=str(rcfg.get("style", "Midnight")),
                max_fix_attempts=int(rcfg.get("max_fix_attempts", 4)),
                resume_job_id=bundle["id"],
            )
            started, _ = orchestrator.submit_job(req)
            res = list(_sync_ui_snapshot(prev_state, force_full=True, force_telemetry=True))
            if not started:
                res[_out_idx[id(selected_info_md)]] = "A generation job is already running — wait or Stop first."
            return tuple(res)

        resume_pending_btn.click(
            fn=_on_resume_selected,
            inputs=[client_state, pending_select],
            outputs=sync_outputs,
            queue=False,
        )

        def _on_apply_edits_and_render(
            prev_state: dict[str, Any] | None,
            proj_id_loaded: str,
            pend_id: str | None,
            prompt: str,
            length_label: str,
            quality: str,
            narration: bool,
            voice: str,
            burn_subs: bool,
            audience: str,
            style: str,
            max_fix: float,
            sb_text: str,
            code_text: str,
            scope_label: str,
        ) -> tuple[Any, ...]:
            if not startup_state.get("ready", True):
                return _startup_not_ready_result(prev_state)
            target_id = proj_id_loaded or pend_id or ""
            existing = load_project_bundle(config.paths, target_id) if target_id else None
            clean_prompt = (prompt or (existing["prompt"] if existing else "") or "").strip()
            if not clean_prompt:
                res = list(_sync_ui_snapshot(prev_state, force_full=False, force_telemetry=False))
                res[_out_idx[id(selected_info_md)]] = "Load a project or enter a prompt first."
                return tuple(res)

            force_stage = ""
            if "Re-render Final Video" in (scope_label or ""):
                force_stage = "render"
            elif "Regenerate All Scenes" in (scope_label or ""):
                force_stage = "scenes"

            edited_sb = ""
            if sb_text and sb_text.strip() not in {"", "{}"}:
                orig_sb = (existing.get("storyboard_json") or "").strip() if existing else ""
                if sb_text.strip() != orig_sb:
                    edited_sb = sb_text

            parsed_codes = _parse_edited_scene_codes(code_text)
            edited_codes: dict[int, str] = {}
            if parsed_codes:
                orig_codes = existing.get("scene_codes") or {} if existing else {}
                for k, v in parsed_codes.items():
                    if k not in orig_codes or v.strip() != orig_codes[k].strip():
                        edited_codes[k] = v

            req = JobRequest(
                prompt=clean_prompt,
                target_length_seconds=LENGTH_OPTIONS.get(length_label, 60),
                quality=quality,
                narration_enabled=bool(narration),
                voice=voice,
                burn_subtitles=bool(burn_subs),
                audience_level=audience,
                style=style,
                max_fix_attempts=int(max_fix),
                resume_job_id=existing["id"] if existing else "",
                edited_storyboard_json=edited_sb,
                edited_scene_codes=edited_codes,
                force_from_stage=force_stage,
            )
            started, _ = orchestrator.submit_job(req)
            res = list(_sync_ui_snapshot(prev_state, force_full=True, force_telemetry=True))
            if not started:
                res[_out_idx[id(selected_info_md)]] = "A generation job is already running — wait or Stop first."
            return tuple(res)

        apply_edits_btn.click(
            fn=_on_apply_edits_and_render,
            inputs=[
                client_state,
                loaded_project_id,
                pending_select,
                prompt_box,
                target_len_dd,
                quality_dd,
                narration_chk,
                voice_dd,
                subtitles_chk,
                audience_dd,
                style_dd,
                max_fix_slider,
                storyboard_view,
                code_view,
                rerender_scope_dd,
            ],
            outputs=sync_outputs,
            queue=False,
        )

        def _on_generate(
            prev_state: dict[str, Any] | None,
            prompt: str,
            length_label: str,
            quality: str,
            narration: bool,
            voice: str,
            burn_subs: bool,
            audience: str,
            style: str,
            max_fix: float,
        ) -> tuple[Any, ...]:
            if not startup_state.get("ready", True):
                return _startup_not_ready_result(prev_state)

            clean_prompt = (prompt or "").strip()
            if not clean_prompt:
                res = list(_sync_ui_snapshot(prev_state, force_full=False, force_telemetry=False))
                res[_out_idx[id(generate_btn)]] = gr.update(interactive=True)
                res[_out_idx[id(stage_html)]] = _render_stage_html("Planning", 0.0, "Waiting for topic.", "Please enter a topic or question first.")
                return tuple(res)

            req = JobRequest(
                prompt=clean_prompt,
                target_length_seconds=LENGTH_OPTIONS.get(length_label, 60),
                quality=quality,
                narration_enabled=bool(narration),
                voice=voice,
                burn_subtitles=bool(burn_subs),
                audience_level=audience,
                style=style,
                max_fix_attempts=int(max_fix),
            )
            started, _ = orchestrator.submit_job(req)
            res = list(_sync_ui_snapshot(prev_state, force_full=True, force_telemetry=True))
            if not started:
                res[_out_idx[id(selected_info_md)]] = "A generation job is already running in the background — reattached live view below."
            return tuple(res)

        generate_btn.click(
            fn=_on_generate,
            inputs=[
                client_state,
                prompt_box,
                target_len_dd,
                quality_dd,
                narration_chk,
                voice_dd,
                subtitles_chk,
                audience_dd,
                style_dd,
                max_fix_slider,
            ],
            outputs=sync_outputs,
            queue=False,
        )

    return demo, style_kwargs
