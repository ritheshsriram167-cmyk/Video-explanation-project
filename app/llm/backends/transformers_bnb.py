"""transformers + bitsandbytes NF4 fallback server with device_map=auto across 2x T4 + CPU RAM."""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from app.config import AppConfig
from app.llm.backends.base import BackendStartupError, LLMBackend, wait_for_server_ready

logger = logging.getLogger("explainer.llm.bnb")


class TransformersBnbBackend(LLMBackend):
    """Spawn FastAPI + Uvicorn serving 4-bit NF4 quantized model via transformers."""

    name = "transformers_bnb"

    def __init__(self, config: AppConfig) -> None:
        super().__init__()
        self.config = config
        self.proc: subprocess.Popen[Any] | None = None
        self.log_path = config.paths.logs / "transformers_bnb_server.log"

    def _pick_model_ref(self) -> str:
        if self.config.model_local_path and Path(self.config.model_local_path).exists():
            return self.config.model_local_path
        if self.config.model_id == "Qwen/Qwen3.8-27B":
            # Prefer prequantized BnB 4-bit if disk is tighter than full BF16 weights (~55 GB)
            return self.config.bnb_id
        return self.config.model_id

    def start(self) -> None:
        model_ref = self._pick_model_ref()
        tcfg = self.config.serving.get("transformers_bnb", {})
        max_gpu = str(tcfg.get("max_memory_per_gpu", "13GiB"))
        max_cpu = str(tcfg.get("max_memory_cpu", "24GiB"))

        cmd = [
            sys.executable,
            "-m",
            "app.llm.backends.transformers_bnb",
            "--serve",
            "--model",
            model_ref,
            "--fallback-model",
            self.config.model_id,
            "--port",
            str(self.config.llm_port),
            "--max-gpu-mem",
            max_gpu,
            "--max-cpu-mem",
            max_cpu,
            "--offload-dir",
            str(self.config.paths.offload),
        ]

        env = os.environ.copy()
        env.update(self.config.extra_env)
        env["PYTHONUNBUFFERED"] = "1"
        logger.info("Starting transformers+bitsandbytes NF4 server for %s...", model_ref)

        with self.log_path.open("w", encoding="utf-8") as log_fh:
            self.proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, env=env)

        # Allow extra time if BnB fallback needs to download weights from Hugging Face
        bnb_timeout = max(600, int(self.config.serving.get("health_timeout_seconds", 240)))
        ready = wait_for_server_ready(
            self.config.llm_base_url,
            timeout_seconds=bnb_timeout,
            proc=self.proc,
            log_path=self.log_path,
            log_prefix="[bnb]",
        )
        if not ready:
            tail = "\n".join(
                self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-35:]
            )
            self.stop()
            raise BackendStartupError(f"transformers_bnb server failed to start:\n{tail}")

        self.served_model_id = model_ref
        self.details = f"transformers + bitsandbytes NF4 (fp16 compute) | {model_ref} | max_mem={max_gpu}/GPU"
        logger.info("transformers_bnb server ready: %s", self.details)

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


def _run_server_cli() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--model", required=True)
    parser.add_argument("--fallback-model", default="Qwen/Qwen3.8-27B")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-gpu-mem", default="13GiB")
    parser.add_argument("--max-cpu-mem", default="24GiB")
    parser.add_argument("--offload-dir", required=True)
    args = parser.parse_args()

    import torch
    import uvicorn
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse, StreamingResponse
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        TextIteratorStreamer,
    )

    try:
        from transformers import AutoModelForImageTextToText
    except ImportError:
        AutoModelForImageTextToText = None

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    n_gpus = torch.cuda.device_count()
    max_memory: dict[int | str, str] = {i: args.max_gpu_mem for i in range(n_gpus)}
    max_memory["cpu"] = args.max_cpu_mem

    def _load(repo_id: str):
        import os as _os
        from huggingface_hub import snapshot_download
        from transformers import AutoConfig

        _os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
        print(f"[bnb] Downloading/verifying snapshot for {repo_id} (hf_transfer=1)...", flush=True)
        local_dir = snapshot_download(
            repo_id=repo_id,
            allow_patterns=["*.json", "*.safetensors", "*.py", "*.model", "*.txt", "*.tiktoken", "tokenizer*"],
        )
        cfg = AutoConfig.from_pretrained(local_dir, trust_remote_code=True)
        has_quant = getattr(cfg, "quantization_config", None) is not None
        if has_quant and isinstance(cfg.quantization_config, dict) and not torch.cuda.is_bf16_supported():
            cfg.quantization_config["bnb_4bit_compute_dtype"] = "float16"

        print(f"[bnb] Loading tokenizer and 4-bit NF4 weights from {local_dir}...", flush=True)
        tok = AutoTokenizer.from_pretrained(local_dir, trust_remote_code=True)
        load_kwargs: dict[str, Any] = dict(
            config=cfg,
            device_map="auto",
            max_memory=max_memory if n_gpus > 0 else None,
            offload_folder=args.offload_dir,
            dtype=torch.float16,
            attn_implementation="sdpa",
            trust_remote_code=True,
        )
        if not has_quant:
            load_kwargs["quantization_config"] = bnb_config

        archs = [str(a) for a in (getattr(cfg, "architectures", None) or [])]
        prefer_vlm = any("ConditionalGeneration" in a or "VL" in a for a in archs)
        if prefer_vlm and AutoModelForImageTextToText is not None:
            mdl = AutoModelForImageTextToText.from_pretrained(local_dir, **load_kwargs)
        else:
            try:
                mdl = AutoModelForCausalLM.from_pretrained(local_dir, **load_kwargs)
            except Exception:
                if AutoModelForImageTextToText is not None:
                    mdl = AutoModelForImageTextToText.from_pretrained(local_dir, **load_kwargs)
                else:
                    raise
        print(f"[bnb] Loaded {repo_id} successfully; starting HTTP server on :{args.port}.", flush=True)
        return tok, mdl

    active_model_id = args.model
    try:
        tokenizer, model = _load(active_model_id)
    except Exception:
        if args.fallback_model and args.fallback_model != active_model_id:
            active_model_id = args.fallback_model
            tokenizer, model = _load(active_model_id)
        else:
            raise
    model.eval()

    app = FastAPI(title="Transformers BnB NF4 Server")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "model": active_model_id}

    @app.get("/v1/models")
    def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [{"id": active_model_id, "object": "model", "owned_by": "local"}],
        }

    def _normalize_messages(msgs: list[dict[str, Any]]) -> list[dict[str, str]]:
        out: list[dict[str, str]] = []
        for m in msgs:
            c = m.get("content", "")
            if isinstance(c, list):
                text_parts = [p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text"]
                c = "\n".join(text_parts)
            out.append({"role": str(m.get("role", "user")), "content": str(c)})
        return out

    @app.post("/v1/chat/completions")
    def chat_completions(body: dict[str, Any]):
        msgs = _normalize_messages(body.get("messages", []))
        max_tokens = int(body.get("max_tokens", 2048))
        temperature = float(body.get("temperature", 0.2))
        stream = bool(body.get("stream", False))
        tmpl_kwargs = body.get("chat_template_kwargs") or {}
        enable_thinking = tmpl_kwargs.get("enable_thinking", False)

        try:
            prompt_text = tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            prompt_text = tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
            )

        inputs = tokenizer(prompt_text, return_tensors="pt")
        try:
            target_dev = model.get_input_embeddings().weight.device
        except Exception:
            target_dev = model.device if hasattr(model, "device") else ("cuda:0" if n_gpus > 0 else "cpu")
        if str(target_dev) == "meta":
            target_dev = "cuda:0" if n_gpus > 0 else "cpu"
        inputs = {k: v.to(target_dev) for k, v in inputs.items()}

        do_sample = temperature > 0.01
        gen_kwargs: dict[str, Any] = {
            **inputs,
            "max_new_tokens": max_tokens,
            "do_sample": do_sample,
            "pad_token_id": tokenizer.eos_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = temperature

        if not stream:
            with torch.inference_mode():
                out_ids = model.generate(**gen_kwargs)
            new_ids = out_ids[0][inputs["input_ids"].shape[1] :]
            text = tokenizer.decode(new_ids, skip_special_tokens=True)
            return JSONResponse(
                {
                    "id": f"chatcmpl-{uuid.uuid4().hex[:8]}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": active_model_id,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": text},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"completion_tokens": int(len(new_ids))},
                }
            )

        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        gen_kwargs["streamer"] = streamer
        thread = threading.Thread(target=lambda: model.generate(**gen_kwargs), daemon=True)
        thread.start()

        def event_stream():
            cid = f"chatcmpl-{uuid.uuid4().hex[:8]}"
            for tok in streamer:
                chunk = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": active_model_id,
                    "choices": [{"index": 0, "delta": {"content": tok}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(chunk)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    _run_server_cli()
