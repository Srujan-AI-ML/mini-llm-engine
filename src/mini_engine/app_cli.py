# Cell 4: Unified v1.0 CLI (`mini-engine serve | chat | loadtest | benchmark | models`)
import argparse
import asyncio
import json
from pathlib import Path
import sys
from typing import Optional

import torch
from transformers import AutoTokenizer
import uvicorn

from mini_engine.benchmark import benchmark_mini_engine, environment_summary, print_markdown_table
from mini_engine.cli import ChatSession, TextGenerator
from mini_engine.config import ModelConfig
from mini_engine.engine import LLMEngine
from mini_engine.load_test import run_agent_load_test
from mini_engine.sampler import SamplingParams
from mini_engine.server import create_app
from mini_engine.settings import (
    SUPPORTED_QWEN_MODELS,
    AppSettings,
    build_engine_config,
    ensure_model_downloaded,
)
from mini_engine.weights import load_qwen2_model


def _load_settings(config_path: Optional[str]) -> AppSettings:
    if config_path:
        return AppSettings.from_toml(config_path)
    default_toml = Path("settings.toml")
    if default_toml.exists():
        return AppSettings.from_toml(default_toml)
    return AppSettings()


def _cmd_models() -> None:
    if torch.cuda.is_available():
        free_gb, total_gb = [b / (1024**3) for b in torch.cuda.mem_get_info(0)]
        gpu_name = torch.cuda.get_device_name(0)
        print(f"Detected GPU 0: {gpu_name} ({free_gb:.2f} GB free / {total_gb:.2f} GB total)\n")
    else:
        total_gb = 0.0
        print("No CUDA GPU detected (CPU mode).\n")

    header = f"{'Model ID':<30} | {'FP16 GB':<8} | {'Fits GPU0':<10} | {'License':<22} | Notes"
    print(header)
    print("-" * len(header))
    for spec in SUPPORTED_QWEN_MODELS.values():
        fits = "YES" if (total_gb == 0.0 or (spec.approx_fp16_gb + 1.0) <= total_gb * 0.90) else "NO (>VRAM)"
        print(
            f"{spec.model_id:<30} | {spec.approx_fp16_gb:<8.2f} | {fits:<10} | "
            f"{spec.license_name:<22} | {spec.notes}"
        )


def _cmd_serve(args: argparse.Namespace) -> None:
    settings = _load_settings(args.config)
    if args.model:
        settings.model_id = args.model
    if args.device:
        settings.device = args.device
    if args.host:
        settings.host = args.host
    if args.port:
        settings.port = args.port
    if args.eviction_policy:
        settings.eviction_policy = args.eviction_policy
    if args.num_kv_blocks is not None:
        settings.num_kv_blocks = args.num_kv_blocks
    if args.api_key is not None:
        settings.api_key = args.api_key.strip() or None

    model_dir = ensure_model_downloaded(settings)
    model_cfg = ModelConfig.from_json(model_dir / "config.json")
    engine_cfg = build_engine_config(settings, model_cfg)

    print(
        f"Starting mini-engine v1.0 | model={settings.model_id} | device={settings.device} | "
        f"kv_blocks={engine_cfg.num_kv_blocks}x{engine_cfg.block_size} | "
        f"eviction={engine_cfg.eviction_policy} | chunked_prefill={engine_cfg.chunked_prefill_size} | "
        f"auth={'ON' if settings.api_key else 'OFF'}"
    )
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = load_qwen2_model(model_dir, device=settings.device, dtype=settings.torch_dtype())
    engine = LLMEngine(model, tokenizer, config=engine_cfg, device=settings.device)
    app = create_app(
        engine,
        model_name=settings.model_id,
        cors_origins=settings.cors_origins,
        api_key=settings.api_key,
    )

    print(f"Interactive Chat UI : http://{settings.host}:{settings.port}/chat")
    print(f"Live Dashboard      : http://{settings.host}:{settings.port}/dashboard")
    print(f"OpenAI API endpoint : http://{settings.host}:{settings.port}/v1/chat/completions")
    uvicorn.run(app, host=settings.host, port=settings.port)


def _cmd_chat(args: argparse.Namespace) -> None:
    settings = _load_settings(args.config)
    if args.model:
        settings.model_id = args.model
    if args.device:
        settings.device = args.device

    model_dir = ensure_model_downloaded(settings)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = load_qwen2_model(model_dir, device=settings.device, dtype=settings.torch_dtype())
    generator = TextGenerator(model, tokenizer, device=settings.device)
    session = ChatSession(generator, max_seq_len=settings.max_prompt_tokens)
    params = SamplingParams(
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=0.9,
        do_sample=args.temperature > 0.0,
    )

    print(f"CLI Chat ready ({settings.model_id}). Commands: /reset, /stats, /quit\n")
    while True:
        try:
            user_text = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if not user_text:
            continue
        if user_text == "/quit":
            break
        if user_text == "/reset":
            session.reset()
            print("[Chat & KV cache cleared]\n")
            continue
        if user_text == "/stats":
            print(generator.last_stats, "\n")
            continue

        print("Assistant> ", end="", flush=True)
        for chunk in session.stream_reply(user_text, params=params):
            print(chunk, end="", flush=True)
        print("\n")


def _cmd_loadtest(args: argparse.Namespace) -> None:
    report = asyncio.run(
        run_agent_load_test(
            base_url=args.url,
            num_agents=args.agents,
            turns_per_agent=args.turns,
            noise_requests=args.noise,
            max_tokens=args.max_tokens,
        )
    )
    print(json.dumps(report.__dict__, indent=2))


def _cmd_benchmark(args: argparse.Namespace) -> None:
    env = environment_summary(args.device)
    print("Environment:", json.dumps(env))
    rows = []
    for model_id in args.models:
        rows.extend(
            benchmark_mini_engine(
                model_id=model_id,
                device=args.device,
                policies=args.policies,
                num_kv_blocks=args.kv_blocks,
                num_agents=args.agents,
                turns_per_agent=args.turns,
                noise_requests=args.noise,
                max_tokens=args.max_tokens,
            )
        )
    print()
    print_markdown_table(rows)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"environment": env, "results": rows}, indent=2))
        print(f"\nSaved benchmark report to {out_path}")


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        prog="mini-engine",
        description="mini-engine v1.0 — PyTorch LLM Inference Engine for Qwen2.5",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("models", help="List supported Qwen2.5 models and GPU VRAM compatibility")

    p_serve = sub.add_parser("serve", help="Start OpenAI API server, /chat UI, and /dashboard")
    p_serve.add_argument("--config", type=str, default=None, help="Path to settings.toml")
    p_serve.add_argument("--model", type=str, default=None, help="Override Hugging Face model ID")
    p_serve.add_argument("--device", type=str, default=None)
    p_serve.add_argument("--host", type=str, default=None)
    p_serve.add_argument("--port", type=int, default=None)
    p_serve.add_argument("--eviction-policy", type=str, choices=["lru", "lfu"], default=None)
    p_serve.add_argument("--num-kv-blocks", type=int, default=None)
    p_serve.add_argument("--api-key", type=str, default=None)

    p_chat = sub.add_parser("chat", help="Start terminal interactive chat")
    p_chat.add_argument("--config", type=str, default=None)
    p_chat.add_argument("--model", type=str, default=None)
    p_chat.add_argument("--device", type=str, default=None)
    p_chat.add_argument("--max-new-tokens", type=int, default=256)
    p_chat.add_argument("--temperature", type=float, default=0.7)

    p_lt = sub.add_parser("loadtest", help="Run multi-user AI agent load test against a running server")
    p_lt.add_argument("--url", type=str, default="http://127.0.0.1:8000")
    p_lt.add_argument("--agents", type=int, default=6)
    p_lt.add_argument("--turns", type=int, default=3)
    p_lt.add_argument("--noise", type=int, default=4)
    p_lt.add_argument("--max-tokens", type=int, default=24)

    p_bm = sub.add_parser("benchmark", help="Run reproducible mini-engine benchmark")
    p_bm.add_argument("--models", nargs="+", default=["Qwen/Qwen2.5-3B-Instruct"])
    p_bm.add_argument("--policies", nargs="+", default=["lru", "lfu"])
    p_bm.add_argument("--device", type=str, default="cuda:0")
    p_bm.add_argument("--kv-blocks", type=int, default=96)
    p_bm.add_argument("--agents", type=int, default=4)
    p_bm.add_argument("--turns", type=int, default=3)
    p_bm.add_argument("--noise", type=int, default=4)
    p_bm.add_argument("--max-tokens", type=int, default=20)
    p_bm.add_argument("--out", type=str, default="benchmarks/v1_0_results.json")

    args = parser.parse_args(argv)
    if args.command == "models":
        _cmd_models()
    elif args.command == "serve":
        _cmd_serve(args)
    elif args.command == "chat":
        _cmd_chat(args)
    elif args.command == "loadtest":
        _cmd_loadtest(args)
    elif args.command == "benchmark":
        _cmd_benchmark(args)


if __name__ == "__main__":
    main(sys.argv[1:])
