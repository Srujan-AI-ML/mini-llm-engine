# Cell 3: Reproducible v1.0 benchmark runner with optional vLLM HTTP comparison
import argparse
import asyncio
import gc
import importlib.util
import json
from pathlib import Path
import platform
import socket
import sys
import threading
import time
from typing import Any, Dict, List, Optional

import httpx
import torch
from transformers import AutoTokenizer
import uvicorn

from mini_engine.config import ModelConfig
from mini_engine.engine import EngineConfig, LLMEngine
from mini_engine.load_test import LoadTestReport, run_agent_load_test
from mini_engine.server import create_app
from mini_engine.settings import AppSettings, ensure_model_downloaded
from mini_engine.weights import load_qwen2_model


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def environment_summary(device: str = "cuda:0") -> Dict[str, Any]:
    gpu_name = "CPU"
    vram_gb = 0.0
    if torch.cuda.is_available() and device.startswith("cuda"):
        idx = int(device.split(":")[1]) if ":" in device else 0
        gpu_name = torch.cuda.get_device_name(idx)
        vram_gb = round(torch.cuda.get_device_properties(idx).total_memory / (1024**3), 2)
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "gpu": gpu_name,
        "vram_gb": vram_gb,
        "vllm_installed": importlib.util.find_spec("vllm") is not None,
    }


def benchmark_mini_engine(
    model_id: str,
    device: str = "cuda:0",
    policies: List[str] = ["lru", "lfu"],
    num_kv_blocks: int = 128,
    num_agents: int = 4,
    turns_per_agent: int = 3,
    noise_requests: int = 4,
    max_tokens: int = 24,
) -> List[Dict[str, Any]]:
    settings = AppSettings(model_id=model_id, device=device)
    model_dir = ensure_model_downloaded(settings)
    _ = ModelConfig.from_json(model_dir / "config.json")

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = load_qwen2_model(model_dir, device=device, dtype=torch.float16)

    results: List[Dict[str, Any]] = []
    try:
        for policy in policies:
            engine = LLMEngine(
                model,
                tokenizer,
                config=EngineConfig(
                    max_active_requests=max(4, num_agents),
                    max_waiting_requests=64,
                    block_size=16,
                    num_kv_blocks=num_kv_blocks,
                    enable_prefix_caching=True,
                    eviction_policy=policy,  # type: ignore[arg-type]
                    chunked_prefill_size=64,
                ),
                device=device,
            )
            app = create_app(engine, model_name=model_id)
            port = _free_port()
            base_url = f"http://127.0.0.1:{port}"
            uv_cfg = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
            srv = uvicorn.Server(uv_cfg)
            th = threading.Thread(target=srv.run, daemon=True)
            th.start()

            try:
                for _ in range(50):
                    try:
                        if httpx.get(f"{base_url}/health", timeout=1.0).status_code == 200:
                            break
                    except Exception:
                        time.sleep(0.1)

                report: LoadTestReport = asyncio.run(
                    run_agent_load_test(
                        base_url=base_url,
                        num_agents=num_agents,
                        turns_per_agent=turns_per_agent,
                        noise_requests=noise_requests,
                        max_tokens=max_tokens,
                        stagger_s=0.04,
                    )
                )
                row = {"engine": f"mini-engine ({policy.upper()})", "model": model_id, **report.__dict__}
                results.append(row)
            finally:
                srv.should_exit = True
                th.join(timeout=5)
                del srv, uv_cfg, th, app, engine
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return results


def benchmark_external_server(
    label: str,
    base_url: str,
    model_id: str,
    num_agents: int,
    turns_per_agent: int,
    noise_requests: int,
    max_tokens: int,
) -> Dict[str, Any]:
    report = asyncio.run(
        run_agent_load_test(
            base_url=base_url,
            num_agents=num_agents,
            turns_per_agent=turns_per_agent,
            noise_requests=noise_requests,
            max_tokens=max_tokens,
            stagger_s=0.04,
        )
    )
    return {"engine": label, "model": model_id, **report.__dict__}


def print_markdown_table(rows: List[Dict[str, Any]]) -> None:
    print(
        "| Engine | Model | OK/Tot | Wall (s) | Hit % | Evicts | Tok/s | Avg TTFT (s) | P95 TTFT (s) | TPOT (ms) |"
    )
    print(
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    for r in rows:
        short_model = str(r["model"]).split("/")[-1]
        print(
            f"| {r['engine']} | {short_model} | {r['succeeded']}/{r['total_requests']} | "
            f"{r['wall_time_s']:.2f} | {r['prefix_hit_rate_pct']:.1f}% | {r['server_evictions']} | "
            f"{r['agg_decode_tok_per_s']:.1f} | {r['avg_ttft_s']:.3f} | {r['p95_ttft_s']:.3f} | "
            f"{r['avg_tpot_ms']:.1f} |"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="mini-engine v1.0 Benchmark Runner")
    parser.add_argument("--models", nargs="+", default=["Qwen/Qwen2.5-3B-Instruct"])
    parser.add_argument("--policies", nargs="+", default=["lru", "lfu"])
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--kv-blocks", type=int, default=96)
    parser.add_argument("--agents", type=int, default=4)
    parser.add_argument("--turns", type=int, default=3)
    parser.add_argument("--noise", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=20)
    parser.add_argument(
        "--vllm-url",
        type=str,
        default=None,
        help="Optional running vLLM OpenAI server URL (e.g. http://127.0.0.1:8001) for apples-to-apples comparison",
    )
    parser.add_argument("--out", type=str, default="benchmarks/v1_0_results.json")
    args = parser.parse_args()

    env = environment_summary(args.device)
    print("Environment:", json.dumps(env))

    all_rows: List[Dict[str, Any]] = []
    for model_id in args.models:
        all_rows.extend(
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

    if args.vllm_url:
        all_rows.append(
            benchmark_external_server(
                label="vLLM (external)",
                base_url=args.vllm_url,
                model_id=args.models[0],
                num_agents=args.agents,
                turns_per_agent=args.turns,
                noise_requests=args.noise,
                max_tokens=args.max_tokens,
            )
        )
    elif not env["vllm_installed"]:
        print(
            "\nNote: vLLM is not installed in this environment "
            f"(Python {env['python']}, PyTorch {env['torch']}). "
            "On a Linux GPU host with vLLM installed, start vLLM on port 8001 and pass --vllm-url http://127.0.0.1:8001."
        )

    print("\n### Benchmark Results\n")
    print_markdown_table(all_rows)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"environment": env, "results": all_rows}, indent=2))
    print(f"\nSaved benchmark report to {out_path}")


if __name__ == "__main__":
    main()
