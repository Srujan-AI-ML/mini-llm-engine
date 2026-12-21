# Cell 3: Multi-user AI agent load test over streaming HTTP/SSE
import argparse
import asyncio
from dataclasses import dataclass
import json
import time
from typing import Dict, List, Optional

import httpx


SHARED_AGENT_SYSTEM = (
    "You are an autonomous coding agent operating on a Python repository. "
    "Available tools: read_file(path), write_file(path, text), run_pytest(path), git_status(). "
    "Repository layout: src/mini_engine/{config.py, model.py, weights.py, paged_cache.py, engine.py, server.py}. "
    "Always reply concisely in one direct sentence stating the next action or answer."
)

AGENT_TURN_PROMPTS = [
    "Identify which module manages fixed-size GPU KV cache blocks.",
    "Explain in one short line how prefix caching speeds up repeated agent turns.",
    "State what happens when GPU KV blocks fill up under eviction.",
    "Summarize the agent workflow status in 10 words.",
]


@dataclass
class RequestMetric:
    agent_id: str
    turn: int
    ok: bool
    ttft_s: float
    total_latency_s: float
    prompt_tokens: int
    completion_tokens: int
    cached_prefix_tokens: int
    error: Optional[str] = None


@dataclass
class LoadTestReport:
    num_agents: int
    turns_per_agent: int
    noise_requests: int
    total_requests: int
    succeeded: int
    failed: int
    wall_time_s: float
    total_prompt_tokens: int
    total_cached_prefix_tokens: int
    total_completion_tokens: int
    prefix_hit_rate_pct: float
    agg_decode_tok_per_s: float
    avg_ttft_s: float
    p95_ttft_s: float
    avg_latency_s: float
    p95_latency_s: float
    avg_tpot_ms: float
    server_evictions: int
    eviction_policy: str


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round((pct / 100.0) * (len(ordered) - 1))))
    return ordered[idx]


async def _send_streaming_chat(
    client: httpx.AsyncClient,
    base_url: str,
    messages: List[Dict[str, str]],
    max_tokens: int,
    agent_id: str,
    turn: int,
) -> tuple[RequestMetric, str]:
    t0 = time.perf_counter()
    ttft: Optional[float] = None
    chunks: List[str] = []
    prompt_tokens = 0
    completion_tokens = 0
    cached_prefix_tokens = 0

    try:
        async with client.stream(
            "POST",
            f"{base_url.rstrip('/')}/v1/chat/completions",
            json={
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": True,
            },
        ) as resp:
            if resp.status_code != 200:
                body = (await resp.aread()).decode("utf-8", errors="replace")
                return (
                    RequestMetric(
                        agent_id=agent_id,
                        turn=turn,
                        ok=False,
                        ttft_s=0.0,
                        total_latency_s=time.perf_counter() - t0,
                        prompt_tokens=0,
                        completion_tokens=0,
                        cached_prefix_tokens=0,
                        error=f"HTTP {resp.status_code}: {body[:160]}",
                    ),
                    "",
                )

            async for line in resp.aiter_lines():
                if not line or not line.startswith("data: "):
                    continue
                payload = line[len("data: ") :].strip()
                if payload == "[DONE]":
                    break
                data = json.loads(payload)
                if "error" in data:
                    return (
                        RequestMetric(
                            agent_id=agent_id,
                            turn=turn,
                            ok=False,
                            ttft_s=ttft or 0.0,
                            total_latency_s=time.perf_counter() - t0,
                            prompt_tokens=prompt_tokens,
                            completion_tokens=completion_tokens,
                            cached_prefix_tokens=cached_prefix_tokens,
                            error=data["error"].get("message", "stream error"),
                        ),
                        "",
                    )

                delta = data["choices"][0].get("delta", {})
                content = delta.get("content")
                if content:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    chunks.append(content)

                if "usage" in data and data["usage"]:
                    u = data["usage"]
                    prompt_tokens = int(u.get("prompt_tokens", 0))
                    completion_tokens = int(u.get("completion_tokens", 0))
                    cached_prefix_tokens = int(u.get("cached_prefix_tokens", 0))

        total_dt = time.perf_counter() - t0
        reply = "".join(chunks)
        return (
            RequestMetric(
                agent_id=agent_id,
                turn=turn,
                ok=True,
                ttft_s=ttft if ttft is not None else total_dt,
                total_latency_s=total_dt,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cached_prefix_tokens=cached_prefix_tokens,
            ),
            reply,
        )
    except Exception as exc:
        return (
            RequestMetric(
                agent_id=agent_id,
                turn=turn,
                ok=False,
                ttft_s=0.0,
                total_latency_s=time.perf_counter() - t0,
                prompt_tokens=0,
                completion_tokens=0,
                cached_prefix_tokens=0,
                error=str(exc),
            ),
            "",
        )


async def _run_one_agent(
    client: httpx.AsyncClient,
    base_url: str,
    agent_idx: int,
    turns: int,
    max_tokens: int,
    stagger_s: float,
) -> List[RequestMetric]:
    if stagger_s > 0:
        await asyncio.sleep(agent_idx * stagger_s)

    messages: List[Dict[str, str]] = [{"role": "system", "content": SHARED_AGENT_SYSTEM}]
    metrics: List[RequestMetric] = []

    for turn in range(turns):
        base_q = AGENT_TURN_PROMPTS[turn % len(AGENT_TURN_PROMPTS)]
        user_msg = f"[Agent #{agent_idx} Turn {turn + 1}] {base_q}"
        messages.append({"role": "user", "content": user_msg})

        metric, reply = await _send_streaming_chat(
            client=client,
            base_url=base_url,
            messages=messages,
            max_tokens=max_tokens,
            agent_id=f"agent-{agent_idx}",
            turn=turn + 1,
        )
        metrics.append(metric)
        if not metric.ok:
            break
        messages.append({"role": "assistant", "content": reply.strip() or "OK."})
    return metrics


async def _run_one_noise_request(
    client: httpx.AsyncClient,
    base_url: str,
    noise_idx: int,
    max_tokens: int,
    delay_s: float,
) -> RequestMetric:
    if delay_s > 0:
        await asyncio.sleep(delay_s)
    unique_prefix = (
        f"One-off audit task #{noise_idx} with unique ticket ID TX-{noise_idx * 9973}: "
        f"Analyze batch report {noise_idx} across zones {noise_idx + 1}, {noise_idx + 2}, {noise_idx + 3}. "
        "Reply with one short confirmation."
    )
    metric, _ = await _send_streaming_chat(
        client=client,
        base_url=base_url,
        messages=[{"role": "user", "content": unique_prefix}],
        max_tokens=max_tokens,
        agent_id=f"noise-{noise_idx}",
        turn=1,
    )
    return metric


async def run_agent_load_test(
    base_url: str = "http://127.0.0.1:8000",
    num_agents: int = 6,
    turns_per_agent: int = 3,
    noise_requests: int = 0,
    max_tokens: int = 24,
    stagger_s: float = 0.05,
) -> LoadTestReport:
    limits = httpx.Limits(max_connections=max(32, num_agents + noise_requests + 4))
    timeout = httpx.Timeout(120.0)

    async with httpx.AsyncClient(limits=limits, timeout=timeout) as client:
        pre_metrics = (await client.get(f"{base_url.rstrip('/')}/metrics")).json()
        evictions_before = int(pre_metrics.get("kv_evictions", 0))

        t0 = time.perf_counter()
        agent_tasks = [
            _run_one_agent(client, base_url, i, turns_per_agent, max_tokens, stagger_s)
            for i in range(num_agents)
        ]
        noise_tasks = [
            _run_one_noise_request(client, base_url, j, max_tokens, delay_s=0.15 + j * 0.1)
            for j in range(noise_requests)
        ]

        agent_results = await asyncio.gather(*agent_tasks)
        noise_results = await asyncio.gather(*noise_tasks) if noise_tasks else []
        wall_time = time.perf_counter() - t0

        post_metrics = (await client.get(f"{base_url.rstrip('/')}/metrics")).json()

    all_metrics: List[RequestMetric] = [m for sub in agent_results for m in sub] + list(noise_results)
    ok_metrics = [m for m in all_metrics if m.ok]
    failed = len(all_metrics) - len(ok_metrics)

    total_prompt = sum(m.prompt_tokens for m in ok_metrics)
    total_cached = sum(m.cached_prefix_tokens for m in ok_metrics)
    total_comp = sum(m.completion_tokens for m in ok_metrics)

    ttfts = [m.ttft_s for m in ok_metrics]
    lats = [m.total_latency_s for m in ok_metrics]

    tpot_samples_ms = [
        1000.0 * (m.total_latency_s - m.ttft_s) / (m.completion_tokens - 1)
        for m in ok_metrics
        if m.completion_tokens > 1
    ]

    return LoadTestReport(
        num_agents=num_agents,
        turns_per_agent=turns_per_agent,
        noise_requests=noise_requests,
        total_requests=len(all_metrics),
        succeeded=len(ok_metrics),
        failed=failed,
        wall_time_s=round(wall_time, 2),
        total_prompt_tokens=total_prompt,
        total_cached_prefix_tokens=total_cached,
        total_completion_tokens=total_comp,
        prefix_hit_rate_pct=round(100.0 * total_cached / total_prompt, 1) if total_prompt > 0 else 0.0,
        agg_decode_tok_per_s=round(total_comp / wall_time, 1) if wall_time > 0 else 0.0,
        avg_ttft_s=round(sum(ttfts) / len(ttfts), 3) if ttfts else 0.0,
        p95_ttft_s=round(_percentile(ttfts, 95), 3),
        avg_latency_s=round(sum(lats) / len(lats), 3) if lats else 0.0,
        p95_latency_s=round(_percentile(lats, 95), 3),
        avg_tpot_ms=round(sum(tpot_samples_ms) / len(tpot_samples_ms), 1) if tpot_samples_ms else 0.0,
        server_evictions=int(post_metrics.get("kv_evictions", 0)) - evictions_before,
        eviction_policy=str(post_metrics.get("eviction_policy", "unknown")),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="mini-engine v0.3 Multi-User Agent Load Test")
    parser.add_argument("--url", type=str, default="http://127.0.0.1:8000")
    parser.add_argument("--agents", type=int, default=6)
    parser.add_argument("--turns", type=int, default=3)
    parser.add_argument("--noise", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=24)
    args = parser.parse_args()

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


if __name__ == "__main__":
    main()
