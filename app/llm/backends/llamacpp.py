"""llama.cpp server backend (GGUF Q4_K_M split across 2x T4 with progressive CPU offload)."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tarfile
from pathlib import Path
from typing import Any

import httpx

from app.config import AppConfig
from app.llm.backends.base import (
    BackendStartupError,
    LLMBackend,
    detect_gpus,
    wait_for_server_ready,
)

logger = logging.getLogger("explainer.llm.llamacpp")


def _find_llama_server(tools_dir: Path) -> Path | None:
    which_bin = shutil.which("llama-server")
    if which_bin:
        return Path(which_bin)
    candidates = [
        tools_dir / "llama.cpp" / "bin" / "llama-server",
        tools_dir / "llama.cpp" / "llama-server",
        tools_dir / "llama.cpp-src" / "build" / "bin" / "llama-server",
    ]
    for c in candidates:
        if c.exists() and os.access(c, os.X_OK):
            return c
    for found in (tools_dir / "llama.cpp").rglob("llama-server"):
        if found.is_file() and os.access(found, os.X_OK):
            return found
    return None


def _find_cuda_driver_lib() -> str | None:
    candidates = [
        "/usr/local/cuda/lib64/stubs/libcuda.so",
        "/usr/local/cuda-13.0/lib64/stubs/libcuda.so",
        "/usr/local/cuda-12/lib64/stubs/libcuda.so",
        "/usr/lib/x86_64-linux-gnu/libcuda.so",
        "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
        "/usr/lib64/libcuda.so",
        "/usr/lib64/libcuda.so.1",
    ]
    for path in candidates:
        if Path(path).exists():
            return path
    for hit in Path("/usr/local").glob("cuda*/lib64/stubs/libcuda.so"):
        if hit.exists():
            return str(hit)
    return None


def _ensure_llama_server(tools_dir: Path) -> Path:
    """Locate, download prebuilt CUDA tarball, or compile llama-server in temp tools/."""
    existing = _find_llama_server(tools_dir)
    if existing:
        return existing

    llama_dir = tools_dir / "llama.cpp"
    llama_dir.mkdir(parents=True, exist_ok=True)

    # 1. Try downloading official ggml-org/llama.cpp Ubuntu CUDA tarball (skip cudart-only archives)
    try:
        with httpx.Client(timeout=20.0, follow_redirects=True) as client:
            rel = client.get("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=8")
            if rel.status_code == 200:
                releases = rel.json()
                if isinstance(releases, dict):
                    releases = [releases]
                cuda_asset = None
                cudart_asset = None
                for release in releases:
                    assets = release.get("assets", [])
                    for a in assets:
                        name = str(a.get("name", "")).lower()
                        if (
                            ("ubuntu" in name or "linux" in name)
                            and "cuda" in name
                            and ("x64" in name or "x86_64" in name)
                            and (name.endswith(".tar.gz") or name.endswith(".tgz"))
                        ):
                            if name.startswith("cudart-"):
                                if cudart_asset is None:
                                    cudart_asset = a.get("browser_download_url")
                            elif cuda_asset is None:
                                cuda_asset = a.get("browser_download_url")
                    if cuda_asset:
                        break
                for url_idx, dl_url in enumerate([u for u in (cuda_asset, cudart_asset) if u]):
                    tar_path = tools_dir / f"llama-cuda-{url_idx}.tar.gz"
                    logger.info("Downloading prebuilt llama.cpp CUDA release: %s", dl_url)
                    with client.stream("GET", dl_url, timeout=180.0) as dl:
                        dl.raise_for_status()
                        with tar_path.open("wb") as out_fh:
                            for chunk in dl.iter_bytes(chunk_size=1024 * 1024):
                                out_fh.write(chunk)
                    with tarfile.open(tar_path, "r:gz") as tf:
                        tf.extractall(llama_dir)
                    tar_path.unlink(missing_ok=True)
                for exe in llama_dir.rglob("llama-*"):
                    if exe.is_file():
                        os.chmod(exe, 0o755)
                found = _find_llama_server(tools_dir)
                if found:
                    return found
    except Exception as exc:
        logger.warning("Prebuilt llama.cpp CUDA download failed (%s); trying source build.", exc)

    # 2. Fallback: compile llama.cpp with CUDA SM 7.5 inside temp tools/ (passing CUDA driver stub)
    src_dir = tools_dir / "llama.cpp-src"
    if not src_dir.exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(src_dir)],
            check=True,
            timeout=300,
        )
    build_dir = src_dir / "build"
    cmake_env = os.environ.copy()
    stubs_dirs = [str(p) for p in Path("/usr/local").glob("cuda*/lib64/stubs") if p.is_dir()]
    if stubs_dirs:
        cmake_env["LIBRARY_PATH"] = ":".join(stubs_dirs + [cmake_env.get("LIBRARY_PATH", "")]).rstrip(":")

    cmake_cmd = [
        "cmake",
        "-S",
        str(src_dir),
        "-B",
        str(build_dir),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DGGML_CUDA=ON",
        "-DCMAKE_CUDA_ARCHITECTURES=75",
        "-DLLAMA_CURL=OFF",
    ]
    driver_lib = _find_cuda_driver_lib()
    if driver_lib:
        cmake_cmd.append(f"-DCUDA_cuda_driver_LIBRARY={driver_lib}")
    if stubs_dirs:
        flag_str = " ".join(f"-L{d}" for d in stubs_dirs)
        cmake_cmd.extend(
            [
                f"-DCMAKE_EXE_LINKER_FLAGS={flag_str}",
                f"-DCMAKE_SHARED_LINKER_FLAGS={flag_str}",
            ]
        )

    subprocess.run(cmake_cmd, env=cmake_env, check=True, timeout=300)
    jobs = str(min(os.cpu_count() or 4, 4))
    subprocess.run(
        ["cmake", "--build", str(build_dir), "--target", "llama-server", "-j", jobs],
        env=cmake_env,
        check=True,
        timeout=900,
    )
    built = _find_llama_server(tools_dir)
    if not built:
        raise BackendStartupError("Failed to locate llama-server after download/build.")
    return built


def _find_gguf_in_dir(root: Path, preferred_filename: str | None = None) -> tuple[Path | None, Path | None]:
    if not root.exists():
        return None, None
    ggufs = [p for p in root.rglob("*.gguf") if p.is_file() and "mmproj" not in p.name.lower()]
    mmprojs = [p for p in root.rglob("*.gguf") if p.is_file() and "mmproj" in p.name.lower()]
    chosen: Path | None = None
    if preferred_filename:
        for g in ggufs:
            if g.name == preferred_filename:
                chosen = g
                break
    if chosen is None and ggufs:
        for g in ggufs:
            if "q4_k_m" in g.name.lower():
                chosen = g
                break
        if chosen is None:
            chosen = sorted(ggufs, key=lambda p: p.stat().st_size, reverse=True)[0]
    mmproj: Path | None = None
    for m in mmprojs:
        if "f16" in m.name.lower():
            mmproj = m
            break
    if mmproj is None and mmprojs:
        mmproj = mmprojs[0]
    return chosen, mmproj


class LlamaCppBackend(LLMBackend):
    """Serve GGUF Q4_K_M across 2x T4 via llama-server with progressive CPU offload."""

    name = "llamacpp"

    def __init__(self, config: AppConfig) -> None:
        super().__init__()
        self.config = config
        self.proc: subprocess.Popen[Any] | None = None
        self.log_path = config.paths.logs / "llamacpp_server.log"

    def _resolve_gguf_files(self) -> tuple[Path, Path | None]:
        # 1. Check MODEL_LOCAL_PATH first
        if self.config.model_local_path:
            local_p = Path(self.config.model_local_path)
            if local_p.is_file() and local_p.suffix == ".gguf":
                return local_p, None
            if local_p.is_dir():
                g, m = _find_gguf_in_dir(local_p, self.config.gguf_file)
                if g:
                    return g, m

        # 2. Check cached GGUF in temp hf_cache
        g, m = _find_gguf_in_dir(self.config.paths.hf_cache, self.config.gguf_file)
        if g:
            return g, m

        # 3. Download GGUF Q4_K_M into temp hf_cache
        from huggingface_hub import hf_hub_download, list_repo_files

        candidates = [
            (self.config.gguf_id, self.config.gguf_file),
            (self.config.gguf_fallback_id, self.config.gguf_fallback_file),
        ]
        # If MODEL_ID was explicitly pointed to a GGUF repo, try it first
        if "gguf" in self.config.model_id.lower():
            candidates.insert(0, (self.config.model_id, self.config.gguf_file))

        lcfg = self.config.serving.get("llamacpp", {})
        want_mmproj = bool(self.config.pipeline.get("enable_vision_review", False)) and bool(
            lcfg.get("download_mmproj", True)
        )

        last_err: Exception | None = None
        for repo_id, fname in candidates:
            try:
                repo_files = list_repo_files(repo_id=repo_id)
                gguf_files = [f for f in repo_files if f.lower().endswith(".gguf") and "mmproj" not in f.lower()]
                if fname not in repo_files and gguf_files:
                    q4 = [f for f in gguf_files if "q4_k_m" in f.lower()]
                    fname = q4[0] if q4 else gguf_files[0]

                logger.info("Downloading GGUF %s / %s into %s...", repo_id, fname, self.config.paths.hf_cache)
                model_path = Path(
                    hf_hub_download(
                        repo_id=repo_id,
                        filename=fname,
                        cache_dir=str(self.config.paths.hf_cache / "hub"),
                    )
                )
                mmproj_path: Path | None = None
                if want_mmproj:
                    mmproj_candidates = [f for f in repo_files if "mmproj" in f.lower() and f.lower().endswith(".gguf")]
                    mm_name = self.config.gguf_mmproj_file
                    if mm_name not in repo_files and mmproj_candidates:
                        f16 = [f for f in mmproj_candidates if "f16" in f.lower()]
                        mm_name = f16[0] if f16 else mmproj_candidates[0]
                    if mm_name in repo_files:
                        try:
                            mmproj_path = Path(
                                hf_hub_download(
                                    repo_id=repo_id,
                                    filename=mm_name,
                                    cache_dir=str(self.config.paths.hf_cache / "hub"),
                                )
                            )
                        except Exception as exc:
                            logger.warning("Optional mmproj download skipped: %s", exc)
                return model_path, mmproj_path
            except Exception as exc:
                last_err = exc
                logger.warning("Failed downloading GGUF %s/%s: %s", repo_id, fname, exc)

        raise BackendStartupError(f"Could not download any GGUF Q4_K_M build: {last_err}")

    def start(self) -> None:
        try:
            server_bin = _ensure_llama_server(self.config.paths.tools)
        except Exception as exc:
            raise BackendStartupError(f"llama-server setup failed: {exc}") from exc

        model_path, mmproj_path = self._resolve_gguf_files()
        gpus = detect_gpus()
        lcfg = self.config.serving.get("llamacpp", {})
        ctx_size = int(lcfg.get("ctx_size", self.config.context_length))
        tensor_split = str(lcfg.get("tensor_split", "1,1"))
        split_mode = str(lcfg.get("split_mode", "row"))
        parallel = int(lcfg.get("parallel", 1))
        ngl_schedule = [int(x) for x in lcfg.get("n_gpu_layers_schedule", [99, 52, 36, 20])]
        if not gpus:
            ngl_schedule = [0]

        threads = str(min(os.cpu_count() or 2, 4))
        errors: list[str] = []
        cuda_checked = False
        for ngl in ngl_schedule:
            cmd = [
                str(server_bin),
                "-m",
                str(model_path),
                "--host",
                "127.0.0.1",
                "--port",
                str(self.config.llm_port),
                "-c",
                str(ctx_size),
                "-t",
                threads,
                "-ngl",
                str(ngl),
                "-fa",
                str(lcfg.get("flash_attn", "auto")),
                "-np",
                str(parallel),
                "--jinja",
                "--reasoning-format",
                "auto",
                "--alias",
                self.config.model_id,
            ]
            if len(gpus) >= 2 and ngl > 0:
                cmd.extend(["--tensor-split", tensor_split, "-sm", split_mode])
            if mmproj_path and mmproj_path.exists():
                cmd.extend(["--mmproj", str(mmproj_path)])
                if not lcfg.get("offload_mmproj", False):
                    cmd.append("--no-mmproj-offload")

            env = os.environ.copy()
            env.update(self.config.extra_env)
            cuda_cache = self.config.paths.tools / "cuda_cache"
            cuda_cache.mkdir(parents=True, exist_ok=True)
            env["CUDA_CACHE_PATH"] = str(cuda_cache)
            env["CUDA_CACHE_MAXSIZE"] = "2147483648"
            # Ensure shared libs extracted anywhere under llama.cpp are discoverable
            lib_dirs = {str(server_bin.parent)}
            llama_root = self.config.paths.tools / "llama.cpp"
            if llama_root.exists():
                for so in llama_root.rglob("*.so*"):
                    lib_dirs.add(str(so.parent))
            env["LD_LIBRARY_PATH"] = ":".join(sorted(lib_dirs) + [env.get("LD_LIBRARY_PATH", "")]).rstrip(":")

            if gpus and ngl > 0 and not cuda_checked:
                cuda_checked = True
                try:
                    dev_res = subprocess.run(
                        [str(server_bin), "--list-devices"],
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=15,
                        check=False,
                    )
                    dev_out = (dev_res.stdout + "\n" + dev_res.stderr).strip()
                    if dev_res.returncode == 0:
                        logger.info("llama-server devices: %s", " | ".join(ln.strip() for ln in dev_out.splitlines() if ln.strip()))
                        if "cuda" not in dev_out.lower():
                            raise BackendStartupError(
                                f"llama-server --list-devices found no CUDA devices ({dev_out}); skipping CPU-only run."
                            )
                except BackendStartupError:
                    raise
                except Exception as exc:
                    logger.debug("llama-server --list-devices check skipped: %s", exc)

            logger.info("Starting llama-server (ngl=%s, split=%s, model=%s)...", ngl, tensor_split, model_path.name)
            with self.log_path.open("w", encoding="utf-8") as log_fh:
                self.proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, env=env)

            ready = wait_for_server_ready(
                self.config.llm_base_url,
                timeout_seconds=int(self.config.serving.get("health_timeout_seconds", 240)),
                proc=self.proc,
                log_path=self.log_path,
                log_prefix="[llama.cpp]",
            )
            if ready:
                self.served_model_id = self.config.model_id
                self.supports_vision = mmproj_path is not None and mmproj_path.exists()
                self.details = f"llama.cpp | {model_path.name} | ngl={ngl} | split={tensor_split}"
                logger.info("llama-server ready: %s", self.details)
                return

            tail = "\n".join(
                self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]
            )
            self.stop()
            errors.append(f"ngl={ngl} failed:\n{tail}")
            logger.warning("llama-server failed with ngl=%s; trying lower GPU offload.", ngl)

        raise BackendStartupError("llama-server failed across all offload levels:\n" + "\n".join(errors[-1:]))

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None

    def is_alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None
