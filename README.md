# Qwen3.8 Explainer Video Studio (Kaggle 2x T4)

An open-source, text-to-explainer-video application that runs locally on **Kaggle GPU T4 x2** and produces narrated, 3Blue1Brown-style animated explanations using **Manim Community Edition**, **Qwen3.8-27B**, **Kokoro ONNX TTS**, and **Gradio**.

Everything heavy—Hugging Face model weights, `llama.cpp`, Kokoro TTS models, `uv`/`pip` caches, Manim scratch media, user prompts, storyboards, scene code, and generated `.mp4` videos—is stored strictly inside **Kaggle temporary space** (`/kaggle/temp/explainer/`), keeping `/kaggle/working` clean.

---

## One-Cell Kaggle Launch

Create a Kaggle Notebook with **Accelerator: GPU T4 x2** and **Internet: On** (optionally add `HF_TOKEN` in Kaggle Secrets), replace `YOUR_GITHUB_USER` and `REPO_NAME` with your GitHub username and repository name, and run this single cell:

```python
!git clone --depth 1 https://github.com/YOUR_GITHUB_USER/REPO_NAME.git && cd REPO_NAME && python launch.py
```

### What `launch.py` Does Automatically
1. **Preflight checks:** Inspects GPUs, compute capability (`7.5` on T4), VRAM, system RAM, `/kaggle/temp` vs `/kaggle/working` disk space, and Hugging Face connectivity.
2. **Parallel background download + installs:** Starts downloading 4-bit model weights & Kokoro ONNX assets into `/kaggle/temp/explainer/` immediately while `scripts/install_system.sh` (`ffmpeg`, minimal LaTeX + `dvisvgm`, `cairo`, `pango`, `espeak-ng`) and `uv pip install` run concurrently.
3. **Auto-selecting LLM backend (`localhost:8000`):** Tries `vllm` -> `llamacpp` -> `transformers_bnb`, logs exact fallback reasons, runs a health check, and prints measured `tokens/sec`.
4. **Manim self-test:** Renders a quick no-LLM test scene in temp scratch before opening the web UI.
5. **Gradio Dark Frontend + Public URL:** Starts the Gradio interface and prints a large public URL banner (`gradio` share link with automatic `cloudflared` fallback).
6. **Idempotent restarts:** Second launches skip completed system installs, Python dependencies, and cached weights. Logs are saved to `logs/launch.log`.

---

## Architecture

```text
User Prompt (Gradio UI)
   │
   ▼
[1. Planner]  ──(thinking=true)──► Pydantic Storyboard (4–8 scenes)
   │
   ▼
[2. Writer]   ──(thinking=false)─► ManimCE Scene1..SceneN (.py)
   │
   ▼
[3. AST Safety Checker] ──────────► Strict import/call allow-list
   │
   ▼
[4. Draft Render (480p15, CPU)] + [6. Layout Lint + Optional 3-Frame VLM Review]
   │
   ├──(errors/warnings)──► [5. Fixer] (max 4 attempts; simplifies scene after 2 failures)
   │
   ▼
[7. CPU Narration (Kokoro ONNX)] ─► Measures WAV duration & adjusts self.wait()
   │
   ▼
[8. Parallel Final Render (CPU)] ─► 480p15 / 720p30 / 1080p30
   │
   ▼
[9. Assemble (FFmpeg)] ───────────► Title card + concat + 0.9x–1.1x atempo sync + SRT subtitles + thumbnail
   │
   ▼
[10. Save to Kaggle Temp Space] ──► /kaggle/temp/explainer/videos/<timestamp>_<slug>/
```

---

## Memory & Offloading Plan (2x NVIDIA T4, 30 GB Total VRAM)

Tesla T4 uses Turing (**Compute Capability 7.5**): **no `bfloat16`, no FlashAttention-2, no FP8, and no SM 8.0+ Marlin kernels**. All backends enforce `float16` compute and 4-bit weights:

| Priority | Backend | Weights / Quant | Split & Offload Strategy | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **1** | **vLLM** (`>=0.17.0`) | 4-bit AWQ/GPTQ (`cyankiwi/Qwen3.8-27B-AWQ-INT4` or `MODEL_ID`) | `tensor_parallel_size=2`, `dtype=float16`, `max_model_len=8192`, `gpu_memory_utilization=0.88`, prefix caching on | Retries with `--cpu-offload-gb 8` on OOM; falls back cleanly if SM 7.5 lacks kernel support for `compressed-tensors`/Marlin. |
| **2** | **llama.cpp** (`llama-server`) | GGUF `Q4_K_M` (`unsloth/Qwen3.8-27B-GGUF` `Qwen3.8-27B-UD-Q4_K_M.gguf`, ~16.5 GB) | `--tensor-split 1,1`, `-sm row`, `-c 8192`, progressive `-ngl` schedule `[99, 52, 36, 20]` | ~8.3 GB/GPU in pure GPU mode; drops `-ngl` automatically on OOM to spill remaining layers into 30 GB CPU RAM. |
| **3** | **transformers + bitsandbytes** | NF4 4-bit (`unsloth/Qwen3.8-27B-unsloth-bnb-4bit` or `MODEL_ID`) | `device_map="auto"`, `max_memory={0: "13GiB", 1: "13GiB", "cpu": "24GiB"}`, `bnb_4bit_compute_dtype=float16` | Spill folder mapped to `/kaggle/temp/explainer/offload`. |

- **KV Cache Control:** Context capped at `8192` tokens (`serving.context_length` in `config.yaml`) so hybrid Gated DeltaNet states + full-attention KV cache stay well inside remaining T4 headroom.
- **CPU Isolation:** All Manim rendering (`CUDA_VISIBLE_DEVICES=""`) and Kokoro ONNX TTS run exclusively on the CPU cores so both T4 GPUs remain dedicated to the warm LLM server.

---

## Kaggle Temporary Space Layout & Scanner

All large assets and generated artifacts live under `/kaggle/temp/explainer/` (configurable via `TEMP_ROOT`):

```text
/kaggle/temp/explainer/
├── hf/         # Hugging Face model snapshots & tokenizers (HF_HOME / HF_HUB_CACHE)
├── tools/      # Kokoro ONNX + voices-v1.0.bin, llama-server CUDA binary, cloudflared
├── scratch/    # Transient Manim draft/partial renders (deleted after each job)
├── videos/     # Timestamped outputs: final.mp4, thumbnail.jpg, prompt.txt, storyboard.json, scenes/*.py, audio/*.wav, manifest.json
├── exports/    # Download-all ZIP bundles
├── offload/    # CPU offload scratch for transformers_bnb
├── pip_cache/  # pip wheel cache
└── uv_cache/   # uv cache
```

The Gradio frontend includes a live **Temp Space Scanner** tab and header badges so you can inspect disk usage across `/kaggle/temp` vs `/kaggle/working`, browse all saved prompts and videos, preview them in the player, and download individual MP4s or a full ZIP archive before your Kaggle session ends.

---

## Speed Tips & Local Dataset Trick

- **Skip future downloads:** Once weights finish downloading into `/kaggle/temp/explainer/hf`, you can package them into a private Kaggle Dataset and attach it to future notebooks with:
  ```python
  import os
  os.environ["MODEL_LOCAL_PATH"] = "/kaggle/input/your-qwen38-dataset"
  ```
- **Override Model ID:** Swap to any Qwen-family checkpoint (e.g. a newer MoE checkpoint) via `MODEL_ID` without changing code:
  ```python
  %env MODEL_ID=Qwen/Qwen3.8-27B
  ```

---

## Local Testing (No GPU Required)

Run unit tests and start the UI in Mock-LLM mode on any CPU machine:

```bash
pip install -r requirements.txt
pytest -v
python launch.py --mock-llm --skip-install --skip-download --no-share
```

---

## Troubleshooting

- **Out of Memory (OOM) during serving:** Lower `serving.context_length` in `config.yaml` (e.g. `8192` -> `4096`), or let `launch.py` auto-fallback to `llama-server` with progressive CPU layer offloading.
- **Slow Hugging Face download:** Ensure `HF_HUB_ENABLE_HF_TRANSFER=1` (enabled by default in `app/config.py`) and Kaggle **Internet: On** is checked. Add `HF_TOKEN` in Kaggle Secrets for higher hub rate limits.
- **LaTeX / `MathTex` render errors:** `scripts/install_system.sh` installs `dvisvgm`, `texlive-latex-base`, `texlive-fonts-recommended`, `texlive-latex-extra`, `texlive-science`, and `tipa`. If a generated formula still fails LaTeX compilation, the fixer loop simplifies the equation or falls back to `Text(...)` automatically.
- **No Public URL printed:** Gradio `share=True` occasionally hits rate limits; `launch.py` automatically downloads `cloudflared` into `/kaggle/temp/explainer/tools/` and exposes a `*.trycloudflare.com` tunnel.
