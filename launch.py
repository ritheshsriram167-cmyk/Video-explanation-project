"""Single idempotent entry point for Kaggle 2x T4 and local mock execution."""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent
CLOUDFLARED_URL = (
    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
)


def _setup_logging(log_file: Path) -> logging.Logger:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file, encoding="utf-8"),
        ],
    )
    return logging.getLogger("explainer.launch")


def _read_ram_gb() -> tuple[float, float]:
    """Read total and available RAM without requiring third-party packages."""
    try:
        import psutil

        vm = psutil.virtual_memory()
        return vm.total / (1024**3), vm.available / (1024**3)
    except Exception:
        meminfo = Path("/proc/meminfo")
        if meminfo.exists():
            data = {}
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) >= 2:
                    data[parts[0].rstrip(":")] = int(parts[1]) * 1024
            tot = data.get("MemTotal", 0) / (1024**3)
            avail = data.get("MemAvailable", data.get("MemFree", 0)) / (1024**3)
            return tot, avail
    return 0.0, 0.0


def _detect_temp_root_early() -> Path:
    """Resolve temp root using stdlib only before PyYAML/app.config is bootstrapped."""
    env_temp = os.environ.get("TEMP_ROOT", "").strip()
    if env_temp:
        p = Path(env_temp)
        p.mkdir(parents=True, exist_ok=True)
        return p
    if Path("/kaggle").exists():
        p = Path("/kaggle/temp")
        try:
            p.mkdir(parents=True, exist_ok=True)
            return p
        except OSError:
            pass
    if os.name != "nt" and Path("/tmp").exists():
        return Path("/tmp")
    local = REPO_ROOT / "temp_workspace"
    local.mkdir(parents=True, exist_ok=True)
    return local


def run_preflight_early(mock_llm: bool, logger: logging.Logger) -> Path:
    """Step 1: Preflight check GPUs, VRAM, RAM, disk, and internet using stdlib only."""
    logger.info("=== Step 1: Preflight Environment Check ===")
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.free,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        lines = [ln.strip() for ln in proc.stdout.strip().splitlines() if ln.strip()] if proc.returncode == 0 else []
    except Exception:
        lines = []

    if lines:
        for ln in lines:
            parts = [p.strip() for p in ln.split(",")]
            if len(parts) >= 5:
                logger.info(
                    "GPU %s: %s | VRAM: %s MB total (%s MB free) | SM %s",
                    parts[0],
                    parts[1],
                    parts[2],
                    parts[3],
                    parts[4],
                )
    elif mock_llm:
        logger.info("No NVIDIA GPU detected (running in Mock-LLM mode).")
    else:
        logger.warning(
            "No NVIDIA GPU detected! In Kaggle, enable Settings -> Accelerator -> GPU T4 x2 "
            "(or pass --mock-llm for CPU testing)."
        )

    tot_ram, avail_ram = _read_ram_gb()
    logger.info(
        "System RAM: %.1f GB total (%.1f GB available) | CPU cores: %d",
        tot_ram,
        avail_ram,
        os.cpu_count() or 1,
    )

    temp_root = _detect_temp_root_early()
    ns_root = temp_root / "explainer"
    ns_root.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(temp_root)
    free_gb = usage.free / (1024**3)
    tot_gb = usage.total / (1024**3)
    logger.info(
        "Temp Space Root: %s | Free: %.2f GB / %.2f GB",
        ns_root,
        free_gb,
        tot_gb,
    )
    if Path("/kaggle/working").exists():
        w_usage = shutil.disk_usage("/kaggle/working")
        logger.info(
            "Working Dir (/kaggle/working): %.2f GB free (all models/videos/caches go to %s)",
            w_usage.free / (1024**3),
            ns_root,
        )
    if free_gb < 25.0 and not mock_llm:
        logger.warning(
            "Less than 25 GB free on temp disk (%s). Attach a Kaggle Dataset via MODEL_LOCAL_PATH if needed.",
            temp_root,
        )

    try:
        req = urllib.request.Request("https://huggingface.co", method="HEAD")
        with urllib.request.urlopen(req, timeout=8) as resp:
            logger.info("Internet / Hugging Face reachable (HTTP %s).", resp.status)
    except Exception as exc:
        logger.warning(
            "Hugging Face check failed (%s). In Kaggle, enable Settings -> Internet On (unless using MODEL_LOCAL_PATH).",
            exc,
        )
    return ns_root


def bootstrap_download_deps(ns_root: Path, logger: logging.Logger) -> None:
    """Ensure PyYAML, huggingface_hub, and hf_transfer are available before background download."""
    needed = []
    for mod, pkg in (("yaml", "PyYAML"), ("huggingface_hub", "huggingface_hub"), ("hf_transfer", "hf_transfer")):
        try:
            __import__(mod)
        except ImportError:
            needed.append(pkg)
    if not needed:
        return
    env = os.environ.copy()
    env["PIP_CACHE_DIR"] = str(ns_root / "pip_cache")
    logger.info("Bootstrapping download packages: %s", ", ".join(needed))
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *needed], env=env, check=True)


def install_dependencies(ns_root: Path, logger: logging.Logger, skip_install: bool) -> None:
    """Step 2: Idempotent apt-get system tools & uv/pip Python packages."""
    if skip_install:
        logger.info("=== Step 2: Skipping system & pip installs (--skip-install) ===")
        return

    logger.info("=== Step 2: Installing System & Python Dependencies ===")
    if sys.platform.startswith("linux"):
        sys_marker = ns_root / ".sys_deps_ok"
        if sys_marker.exists() and shutil.which("ffmpeg") and shutil.which("dvisvgm"):
            logger.info("System packages already installed (%s); skipping apt-get.", sys_marker)
        else:
            script = REPO_ROOT / "scripts" / "install_system.sh"
            subprocess.run(["bash", str(script)], check=True)
            sys_marker.write_text("ok\n", encoding="utf-8")

    req_path = REPO_ROOT / "requirements.txt"
    req_hash = hashlib.sha256(req_path.read_bytes()).hexdigest()[:16]
    py_marker = ns_root / f".py_deps_{req_hash}.ok"
    if py_marker.exists():
        logger.info("Python requirements already synced (%s); skipping install.", req_hash)
        return

    env = os.environ.copy()
    env["UV_CACHE_DIR"] = str(ns_root / "uv_cache")
    env["PIP_CACHE_DIR"] = str(ns_root / "pip_cache")
    env["TMPDIR"] = str(ns_root / "scratch")
    (ns_root / "uv_cache").mkdir(parents=True, exist_ok=True)
    (ns_root / "pip_cache").mkdir(parents=True, exist_ok=True)
    (ns_root / "scratch").mkdir(parents=True, exist_ok=True)

    uv_bin = shutil.which("uv")
    if not uv_bin:
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], env=env, check=True)
            uv_bin = shutil.which("uv")
        except Exception:
            uv_bin = None

    if uv_bin:
        logger.info("Installing requirements.txt with uv (cache: %s)...", env["UV_CACHE_DIR"])
        try:
            subprocess.run(
                [uv_bin, "pip", "install", "--system", "-r", str(req_path)],
                env=env,
                check=True,
            )
            py_marker.write_text("ok\n", encoding="utf-8")
            return
        except Exception as exc:
            logger.warning("uv pip install failed (%s); falling back to pip.", exc)

    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", str(req_path)],
        env=env,
        check=True,
    )
    py_marker.write_text("ok\n", encoding="utf-8")


def _external_cloudflared_running() -> bool:
    """Return True if an external supervisor (e.g. Kaggle watcher) already runs cloudflared."""
    if not sys.platform.startswith("linux"):
        return False
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            cmd = (entry / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", "ignore").lower()
            if "cloudflared" in cmd and "tunnel" in cmd:
                return True
        except OSError:
            continue
    return False


def _start_cloudflared_fallback(port: int, tools_dir: Path, logger: logging.Logger) -> tuple[subprocess.Popen[Any] | None, str]:
    if not sys.platform.startswith("linux"):
        return None, ""
    import httpx

    cf_bin = tools_dir / "cloudflared"
    if not cf_bin.exists():
        logger.info("Downloading cloudflared fallback binary into %s...", cf_bin)
        with httpx.Client(timeout=60.0, follow_redirects=True) as client:
            with client.stream("GET", CLOUDFLARED_URL) as resp:
                resp.raise_for_status()
                with cf_bin.open("wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 512):
                        fh.write(chunk)
        cf_bin.chmod(0o755)

    proc = subprocess.Popen(
        [str(cf_bin), "tunnel", "--no-autoupdate", "--protocol", "http2", "--url", f"http://127.0.0.1:{port}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    url = ""
    deadline = time.monotonic() + 25.0
    while time.monotonic() < deadline and proc.poll() is None:
        line = proc.stdout.readline() if proc.stdout else ""
        if not line:
            time.sleep(0.2)
            continue
        m = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", line)
        if m:
            url = m.group(0)
            break
    return proc, url


def _print_url_banner(local_url: str, public_url: str, config: Any, llm_phase: str = "") -> None:
    border = "=" * 74
    print("\n" + border)
    print(f"  {config.app_name} IS LIVE")
    print(f"  Local URL: {local_url}")
    print(f"  UI Bind  : http://{config.host}:{config.ui_port}")
    print(f"  LLM API  : http://127.0.0.1:{config.llm_port}/v1 ({llm_phase or 'initializing'})")
    print(f"  Public URL  : {public_url or '(Share disabled / external tunnel)'}")
    print(f"  Temp Storage: {config.paths.namespace_root}")
    print(f"  Videos Dir  : {config.paths.videos}")
    print(border + "\n", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Qwen3.8 Explainer Video Generator")
    parser.add_argument("--mock-llm", action="store_true", help="Run without GPU/model download using mock LLM")
    parser.add_argument("--skip-install", action="store_true", help="Skip apt-get and pip installs")
    parser.add_argument("--skip-download", action="store_true", help="Skip Hugging Face / Kokoro background download")
    parser.add_argument("--skip-selftest", action="store_true", help="Skip Manim startup self-test render")
    parser.add_argument("--no-share", action="store_true", help="Disable Gradio share / cloudflared public tunnel")
    parser.add_argument("--wait-for-llm", action="store_true", help="Wait for LLM health check before opening Gradio port")
    parser.add_argument("--port", type=int, default=0, help="Override UI port")
    args = parser.parse_args()

    if args.mock_llm:
        os.environ["MOCK_LLM"] = "1"
    if args.no_share:
        os.environ["SHARE_GRADIO"] = "0"
    if args.port > 0:
        os.environ["UI_PORT"] = str(args.port)

    mock_flag = os.environ.get("MOCK_LLM", "").strip().lower() in {"1", "true", "yes", "on"}
    logger = _setup_logging(REPO_ROOT / "logs" / "launch.log")

    # Step 1: Preflight check using stdlib only
    ns_root = run_preflight_early(mock_flag, logger)

    # Step 3 (background): Kick off model download immediately while apt & pip run in parallel
    dl_errors: list[str] = []
    dl_thread: threading.Thread | None = None
    if not args.skip_download and not mock_flag:
        if not args.skip_install:
            bootstrap_download_deps(ns_root, logger)
        from app.config import load_config
        from scripts.download_model import download_all_assets

        pre_cfg = load_config()
        logger.info("=== Step 3: Starting Background Model & TTS Download into %s ===", pre_cfg.paths.hf_cache)

        def _bg_download() -> None:
            try:
                download_all_assets(pre_cfg)
            except Exception as exc:
                dl_errors.append(str(exc))
                logger.warning("Background download issue: %s", exc)

        dl_thread = threading.Thread(target=_bg_download, daemon=True)
        dl_thread.start()

    # Step 2: Install system packages and Python requirements in parallel with download
    install_dependencies(ns_root, logger, skip_install=args.skip_install)

    # Now all packages (gradio, pydantic, httpx, manim, etc.) are guaranteed installed
    from app.config import load_config
    from app.llm.manager import LLMManager
    from app.pipeline.orchestrator import ExplainerOrchestrator
    from app.storage import format_resource_scan_markdown, scan_runtime_resources
    from app.ui import create_ui

    config = load_config()
    llm_manager = LLMManager(config)
    orchestrator = ExplainerOrchestrator(config, llm_manager)
    public_url_holder = {"url": ""}

    initial_scan = scan_runtime_resources(
        config.paths,
        llm_port=config.llm_port,
        mock_llm=mock_flag,
        active_job_id=orchestrator.get_snapshot().job_id if orchestrator.is_running else "",
    )
    logger.info("=== Startup Resource & Project Scan ===\n%s", format_resource_scan_markdown(initial_scan))
    if initial_scan.get("unfinished_count", 0) > 0:
        for proj in initial_scan["unfinished_projects"]:
            logger.info(
                "Unfinished project ready to continue: %s | status=%s | stage=%s (%d%%) | scenes=%d/%d",
                proj["id"],
                proj["status"],
                proj["stage"],
                int(proj["progress"] * 100),
                len(proj["verified_scenes"]),
                proj["total_scenes"],
            )

    startup_state: dict[str, Any] = {
        "ready": False,
        "phase": "Checking running model & resources...",
        "error": "",
        "resources_md": format_resource_scan_markdown(initial_scan),
    }

    def _finish_backend_and_selftest() -> None:
        try:
            if dl_thread is not None and not initial_scan.get("llm_running", False):
                startup_state["phase"] = "Waiting for model download to finish..."
                logger.info("Waiting for background model download to finish...")
                dl_thread.join()
                if dl_errors:
                    logger.warning("Background download notice: %s (serving backend will retry/fallback).", dl_errors[0])

            startup_state["phase"] = "Verifying/starting LLM server & health check..."
            logger.info("=== Step 4 & 5: Starting LLM Backend & Health Check ===")
            status = llm_manager.start()
            logger.info(
                "LLM Active: backend=%s | model=%s | %.2f tok/s",
                status.active_backend,
                status.served_model_id,
                status.tokens_per_second,
            )

            selftest_marker = config.paths.namespace_root / ".selftest_ok"
            tools_ok = bool(shutil.which("ffmpeg")) and (sys.platform != "linux" or bool(shutil.which("dvisvgm")))
            if not args.skip_selftest:
                if selftest_marker.exists() and tools_ok:
                    logger.info("=== Step 6: Self-test already verified (%s) & tools ready; skipping re-render ===", selftest_marker)
                else:
                    startup_state["phase"] = "Running Manim self-test render..."
                    logger.info("=== Step 6: Running Standalone Manim Self-Test Render ===")
                    from tests.selftest_render import run_selftest

                    out_mp4 = run_selftest(config.paths.scratch)
                    selftest_marker.write_text("ok\n", encoding="utf-8")
                    logger.info("Manim self-test passed: %s", out_mp4)

            refreshed_scan = scan_runtime_resources(
                config.paths,
                llm_port=config.llm_port,
                mock_llm=mock_flag,
                active_job_id=orchestrator.get_snapshot().job_id if orchestrator.is_running else "",
            )
            startup_state["resources_md"] = format_resource_scan_markdown(refreshed_scan)
            startup_state["phase"] = f"Ready ({status.active_backend}, {status.tokens_per_second:.1f} tok/s)"
            startup_state["ready"] = True
            logger.info("=== All Systems Ready (%s) | UI Port=%s | LLM Port=%s ===", startup_state["phase"], config.ui_port, config.llm_port)
            _print_url_banner(f"http://127.0.0.1:{config.ui_port}", public_url_holder.get("url", ""), config, llm_phase=startup_state["phase"])
        except Exception as exc:
            startup_state["error"] = str(exc)
            logger.exception("Startup initialization failed.")

    if args.wait_for_llm:
        _finish_backend_and_selftest()
    else:
        threading.Thread(target=_finish_backend_and_selftest, daemon=True).start()

    # Step 7 & 8: Launch Gradio UI immediately so port 7860 & Cloudflare tunnels connect without delay
    demo, style_kwargs = create_ui(
        config,
        llm_manager,
        orchestrator,
        public_url_holder,
        startup_state=startup_state,
    )

    cf_proc: subprocess.Popen[Any] | None = None
    shutdown_event = threading.Event()

    def _handle_signal(signum: int, _frame: Any) -> None:
        logger.info("Received signal %s; shutting down LLM & UI cleanly...", signum)
        shutdown_event.set()

    for sig_name in ("SIGTERM", "SIGINT"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            signal.signal(sig, _handle_signal)

    try:
        local_url = f"http://127.0.0.1:{config.ui_port}"
        share_url = ""
        logger.info("Binding Gradio UI on %s:%s (LLM API port: %s)...", config.host, config.ui_port, config.llm_port)
        launch_common = dict(
            server_name=config.host,
            server_port=config.ui_port,
            prevent_thread_lock=True,
            allowed_paths=[str(config.paths.namespace_root), str(config.paths.temp_root)],
            **style_kwargs,
        )

        if config.share_gradio:
            try:
                launch_res = demo.launch(share=True, **launch_common)
                if isinstance(launch_res, tuple) and len(launch_res) >= 3:
                    local_url = str(launch_res[1] or local_url)
                    share_url = str(launch_res[2] or "")
                elif getattr(demo, "share_url", None):
                    share_url = str(demo.share_url)
            except Exception as exc:
                logger.warning("Gradio share=True failed (%s); launching locally.", exc)
                demo.launch(share=False, **launch_common)
        else:
            demo.launch(share=False, **launch_common)

        if config.share_gradio and not share_url and config.cloudflared_fallback and not _external_cloudflared_running():
            logger.warning("Gradio share link unavailable; starting cloudflared tunnel fallback...")
            cf_proc, share_url = _start_cloudflared_fallback(config.ui_port, config.paths.tools, logger)

        public_url_holder["url"] = share_url or local_url
        _print_url_banner(local_url, share_url, config, llm_phase=startup_state["phase"])

        while not shutdown_event.wait(2.0):
            pass
    except KeyboardInterrupt:
        logger.info("Shutting down cleanly...")
    finally:
        if cf_proc is not None and cf_proc.poll() is None:
            cf_proc.terminate()
        try:
            demo.close()
        except Exception:
            pass
        llm_manager.stop()


if __name__ == "__main__":
    main()
