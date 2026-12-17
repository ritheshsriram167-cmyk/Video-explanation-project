"""Gradio Blocks studio frontend with unified dark theme, clean prompt/video layout, and temp-space scanner."""

from __future__ import annotations

import html
import inspect
import threading
import time
from pathlib import Path
from typing import Any, Generator

import gradio as gr

from app.config import AppConfig
from app.llm.backends.base import detect_gpus
from app.llm.manager import LLMManager
from app.pipeline.events import PipelineEvent
from app.pipeline.orchestrator import ExplainerOrchestrator, JobOutcome, JobRequest
from app.storage import (
    clear_all_videos,
    create_library_zip,
    delete_video_bundle,
    format_temp_space_markdown,
    human_bytes,
    list_video_bundles,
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


def _build_header_html(
    config: AppConfig,
    llm_manager: LLMManager,
    public_url: str = "",
    startup_state: dict[str, Any] | None = None,
) -> str:
    status = llm_manager.status
    st = startup_state or {"ready": True, "phase": "Ready", "error": ""}
    gpus = detect_gpus()
    if gpus:
        vram_text = " · ".join(
            f"GPU{g.index} {g.memory_used_mb}/{g.memory_total_mb} MB" for g in gpus
        )
    else:
        vram_text = "CPU / Mock"

    report = scan_temp_space(config.paths)
    temp_label = "/kaggle/temp" if report.is_kaggle_temp else report.temp_root

    if st.get("error"):
        dot_cls = "dot-err"
        engine_text = f"Error: {str(st['error']).splitlines()[0][:70]}"
    elif not st.get("ready", True):
        dot_cls = "dot-warn"
        engine_text = f"Warming up: {st.get('phase', 'Loading model...')}"
    else:
        dot_cls = "dot-ok"
        engine_text = f"{status.active_backend} · {status.served_model_id or config.model_id} · {status.tokens_per_second:.1f} tok/s"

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


def _render_stage_html(current_stage: str, progress: float, message: str, error_text: str = "") -> str:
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
    err_block = (
        f'<div class="friendly-error"><strong>Issue:</strong> {html.escape(error_text)}</div>'
        if error_text
        else ""
    )
    return f"""
    <div class="stage-card">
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
    if "latex" in low or "dvisvgm" in low or "mathtex" in low:
        return "A math formula failed LaTeX compilation even after automatic retries. Try rephrasing or inspect Live Console."
    if "out of memory" in low or "oom" in low:
        return "Memory limit reached. Try 480p15/720p30 quality or a shorter target length."
    if "connection" in low or "refused" in low:
        return "Local LLM server on port 8000 is not reachable yet. Check the Engine badge or Live Console."
    first_line = raw_error.strip().splitlines()[0] if raw_error.strip() else "Unexpected error."
    return f"Generation stopped: {first_line[:220]}"


def _library_state_raw(config: AppConfig) -> tuple[list[tuple[str, str]], list[str], str | None, str]:
    bundles = list_video_bundles(config.paths)
    gallery_items: list[tuple[str, str]] = []
    choices: list[str] = []
    for b in bundles:
        caption = f"{b['title']} ({b['duration_seconds']}s · {b['size_human']})"
        thumb = b["thumbnail_path"] or ""
        if thumb:
            gallery_items.append((thumb, caption))
        choices.append(b["id"])
    default_id = choices[0] if choices else None
    summary = f"**{len(bundles)}** video(s) saved in `{config.paths.videos}`"
    return gallery_items, choices, default_id, summary


def _library_state(config: AppConfig) -> tuple[list[tuple[str, str]], Any, str]:
    gallery_items, choices, default_id, summary = _library_state_raw(config)
    return gallery_items, gr.update(choices=choices, value=default_id), summary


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
    info = (
        f"**{b['title']}**  \n"
        f"Prompt: _{b['prompt']}_  \n"
        f"Saved in temp space: `{b['video_path']}` ({b['size_human']}, {b['duration_seconds']}s)"
    )
    return b["video_path"], b["video_path"], sb_text, code_text, info


def create_ui(
    config: AppConfig,
    llm_manager: LLMManager,
    orchestrator: ExplainerOrchestrator,
    public_url_holder: dict[str, str] | None = None,
    startup_state: dict[str, Any] | None = None,
) -> tuple[gr.Blocks, dict[str, Any]]:
    """Build the redesigned dark-themed Gradio studio UI and return (demo, launch_style_kwargs)."""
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

    voices = list(config.tts.get("available_voices", ["af_heart", "am_adam"]))
    default_voice = str(config.tts.get("default_voice", voices[0]))

    with gr.Blocks(**blocks_kwargs) as demo:
        header_html = gr.HTML(_build_header_html(config, llm_manager, public_url_holder.get("url", ""), startup_state))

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
                    generate_btn = gr.Button("Generate Video", variant="primary", scale=3)
                    stop_btn = gr.Button("Stop", variant="stop", scale=1)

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
                    else "Idle — ready to generate."
                )
                stage_html = gr.HTML(_render_stage_html("Planning", 0.0, init_msg))

                with gr.Tabs():
                    with gr.Tab("Live Console"):
                        live_log_box = gr.Textbox(
                            label="Pipeline Progress & Streamed Tokens",
                            show_label=False,
                            lines=10,
                            max_lines=16,
                            interactive=False,
                        )
                    with gr.Tab("Storyboard"):
                        storyboard_view = gr.Code(label="Planned Storyboard JSON", language="json", value="{}")
                    with gr.Tab("Scene Code"):
                        code_view = gr.Code(
                            label="Generated ManimCE Scenes",
                            language="python",
                            value="# Generated ManimCE scenes appear here.",
                        )
                    with gr.Tab("Temp Storage"):
                        scan_btn = gr.Button("Scan Kaggle Temp Space Now", size="sm")
                        temp_scanner_md = gr.Markdown(format_temp_space_markdown(scan_temp_space(config.paths)))

        # BOTTOM: Session Video Library Card
        with gr.Column(elem_classes=["library-card"]):
            with gr.Row():
                gr.HTML('<div class="section-kicker" style="margin-top:6px;">Session Video Library (Kaggle Temp Space)</div>')
                download_all_btn = gr.DownloadButton("Download All (.zip)", size="sm")
                clear_all_btn = gr.Button("Clear All", variant="stop", size="sm")

            init_gallery, init_choices, init_default, init_sum = _library_state_raw(config)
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
                    label="Select Video",
                    choices=init_choices,
                    value=init_default,
                    scale=4,
                )
                load_selected_btn = gr.Button("Play Selected", variant="secondary", scale=1)
                delete_selected_btn = gr.Button("Delete", variant="secondary", scale=1)

        # --- Event Handlers ---
        for btn, (_, full_prompt) in zip(ex_btns, EXAMPLE_PROMPTS):
            btn.click(fn=lambda t=full_prompt: t, inputs=None, outputs=prompt_box)

        def _refresh_status_and_scanner():
            hdr = _build_header_html(config, llm_manager, public_url_holder.get("url", ""), startup_state)
            rep = scan_temp_space(config.paths)
            return hdr, format_temp_space_markdown(rep)

        scan_btn.click(fn=_refresh_status_and_scanner, inputs=None, outputs=[header_html, temp_scanner_md])

        if hasattr(gr, "Timer"):
            startup_timer = gr.Timer(value=4.0, active=not startup_state.get("ready", True))

            def _on_startup_tick():
                hdr, scan_md = _refresh_status_and_scanner()
                if startup_state.get("error"):
                    stg = _render_stage_html(
                        "Done",
                        1.0,
                        "Backend startup failed.",
                        error_text=str(startup_state["error"]),
                    )
                    return hdr, stg, scan_md, gr.update(active=False)
                if startup_state.get("ready"):
                    stg = (
                        _render_stage_html(
                            "Planning",
                            0.0,
                            f"Model ready ({llm_manager.status.active_backend}, {llm_manager.status.tokens_per_second:.1f} tok/s) — ready to generate.",
                        )
                        if not orchestrator.is_running
                        else gr.update()
                    )
                    return hdr, stg, scan_md, gr.update(active=False)
                stg = (
                    _render_stage_html(
                        "Planning",
                        0.0,
                        f"Warming up model backend: {startup_state.get('phase', 'Loading...')}",
                    )
                    if not orchestrator.is_running
                    else gr.update()
                )
                return hdr, stg, scan_md, gr.update(active=True)

            startup_timer.tick(
                fn=_on_startup_tick,
                inputs=None,
                outputs=[header_html, stage_html, temp_scanner_md, startup_timer],
            )

        def _on_select_bundle(vid_id: str | None):
            return _load_bundle_details(config, vid_id)

        load_selected_btn.click(
            fn=_on_select_bundle,
            inputs=[library_select],
            outputs=[video_player, download_video_btn, storyboard_view, code_view, selected_info_md],
        )

        def _on_gallery_select(evt: gr.SelectData):
            bundles = list_video_bundles(config.paths)
            if 0 <= evt.index < len(bundles):
                vid_id = bundles[evt.index]["id"]
                vpath, dl_path, sb_txt, code_txt, info = _load_bundle_details(config, vid_id)
                return vid_id, vpath, dl_path, sb_txt, code_txt, info
            return None, None, None, "{}", "# None", "No video selected."

        library_gallery.select(
            fn=_on_gallery_select,
            inputs=None,
            outputs=[library_select, video_player, download_video_btn, storyboard_view, code_view, selected_info_md],
        )

        def _on_delete_selected(vid_id: str | None):
            if vid_id:
                delete_video_bundle(config.paths, vid_id)
            gal, dd, summ = _library_state(config)
            hdr, scan_md = _refresh_status_and_scanner()
            return gal, dd, summ, hdr, scan_md

        delete_selected_btn.click(
            fn=_on_delete_selected,
            inputs=[library_select],
            outputs=[library_gallery, library_select, library_summary_md, header_html, temp_scanner_md],
        )

        def _on_clear_all():
            clear_all_videos(config.paths)
            gal, dd, summ = _library_state(config)
            hdr, scan_md = _refresh_status_and_scanner()
            return gal, dd, summ, None, None, "{}", "# Cleared.", "Library cleared.", hdr, scan_md

        clear_all_btn.click(
            fn=_on_clear_all,
            inputs=None,
            outputs=[
                library_gallery,
                library_select,
                library_summary_md,
                video_player,
                download_video_btn,
                storyboard_view,
                code_view,
                selected_info_md,
                header_html,
                temp_scanner_md,
            ],
        )

        def _prepare_zip():
            zp = create_library_zip(config.paths)
            return str(zp) if zp else None

        download_all_btn.click(fn=_prepare_zip, inputs=None, outputs=download_all_btn)

        def _on_stop():
            orchestrator.cancel_current()
            return "Cancellation requested — stopping active step..."

        stop_btn.click(fn=_on_stop, inputs=None, outputs=[selected_info_md])

        def _on_generate(
            prompt: str,
            length_label: str,
            quality: str,
            narration: bool,
            voice: str,
            burn_subs: bool,
            audience: str,
            style: str,
            max_fix: float,
        ) -> Generator[tuple[Any, ...], None, None]:
            if not startup_state.get("ready", True):
                err = str(startup_state.get("error") or "")
                msg = (
                    f"Model startup failed: {err}"
                    if err
                    else f"Model backend is still initializing ({startup_state.get('phase', 'loading...')}). Wait until the Engine badge turns green."
                )
                yield (
                    gr.update(interactive=True),
                    _render_stage_html("Planning", 0.0, "Waiting for model server.", msg),
                    "",
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    msg,
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    _build_header_html(config, llm_manager, public_url_holder.get("url", ""), startup_state),
                    gr.update(),
                )
                return

            clean_prompt = (prompt or "").strip()
            if not clean_prompt:
                yield (
                    gr.update(interactive=True),
                    _render_stage_html("Planning", 0.0, "Waiting for topic.", "Please enter a topic or question first."),
                    "",
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                )
                return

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

            log_lines: list[str] = []
            token_buf: list[str] = []
            latest_state = {"stage": "Planning", "progress": 0.02, "message": "Queued job..."}
            outcome_box: dict[str, JobOutcome] = {}
            lock = threading.Lock()

            def _cb(ev: PipelineEvent) -> None:
                with lock:
                    latest_state["stage"] = ev.stage
                    latest_state["progress"] = ev.progress
                    if ev.message:
                        latest_state["message"] = ev.message
                        log_lines.append(f"[{ev.timestamp}] [{ev.stage}] {ev.message}")
                    if ev.token_chunk:
                        token_buf.append(ev.token_chunk)
                        if len(token_buf) > 400:
                            del token_buf[: len(token_buf) - 400]

            worker = threading.Thread(
                target=lambda: outcome_box.setdefault("res", orchestrator.run_job(req, on_event=_cb)),
                daemon=True,
            )
            worker.start()

            while worker.is_alive():
                with lock:
                    st = dict(latest_state)
                    logs_txt = "\n".join(log_lines[-80:])
                    tok_txt = "".join(token_buf)
                combined_log = logs_txt + ("\n\n--- Live Token Stream ---\n" + tok_txt if tok_txt else "")
                yield (
                    gr.update(interactive=False),
                    _render_stage_html(st["stage"], st["progress"], st["message"]),
                    combined_log,
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                )
                time.sleep(0.45)

            worker.join()
            outcome = outcome_box.get("res")
            with lock:
                logs_txt = "\n".join(log_lines[-120:])

            gal, dd, summ = _library_state(config)
            hdr, scan_md = _refresh_status_and_scanner()

            if outcome and outcome.ok and outcome.final_video_path:
                sb_json = outcome.storyboard.model_dump_json(indent=2) if outcome.storyboard else "{}"
                code_txt = "\n\n".join(
                    f"# === Scene {k} ===\n{v}" for k, v in sorted(outcome.scene_codes.items())
                )
                vid_str = str(outcome.final_video_path)
                info = (
                    f"**{outcome.manifest.get('title', 'Explainer Video')}**  \n"
                    f"Saved in temp space: `{vid_str}` ({outcome.manifest.get('duration_seconds', 0)}s)"
                )
                yield (
                    gr.update(interactive=True),
                    _render_stage_html("Done", 1.0, "Explainer video ready in Kaggle temporary space!"),
                    logs_txt,
                    vid_str,
                    vid_str,
                    sb_json,
                    code_txt,
                    info,
                    gal,
                    dd,
                    summ,
                    hdr,
                    scan_md,
                )
            else:
                err_msg = _friendly_error(outcome.error if outcome else "Unknown failure.")
                yield (
                    gr.update(interactive=True),
                    _render_stage_html("Done", 1.0, "Stopped.", error_text=err_msg),
                    logs_txt + (f"\n\n[ERROR]\n{outcome.error}" if outcome and outcome.error else ""),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    err_msg,
                    gal,
                    dd,
                    summ,
                    hdr,
                    scan_md,
                )

        generate_btn.click(
            fn=_on_generate,
            inputs=[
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
            outputs=[
                generate_btn,
                stage_html,
                live_log_box,
                video_player,
                download_video_btn,
                storyboard_view,
                code_view,
                selected_info_md,
                library_gallery,
                library_select,
                library_summary_md,
                header_html,
                temp_scanner_md,
            ],
        )

    return demo, style_kwargs
