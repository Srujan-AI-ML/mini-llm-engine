# mini-engine (v1.0)

A small, from-scratch PyTorch LLM inference engine built around **Qwen2.5** models to serve chat apps and multi-turn AI agents.

## Features
- **Custom Qwen2 PyTorch Model:** RMSNorm (FP32 variance), RoPE, Grouped-Query Attention (GQA), SwiGLU MLP, tied embeddings, and zero-spike `meta`-device sharded `.safetensors` loading. Verified token-for-token against Hugging Face `transformers`.
- **Paged KV Cache & Continuous Batching:** Fixed-size 16-token physical KV blocks, packed multi-user prefill/decode steps, request limits, mid-flight cancellation, and clear HTTP `503` OOM errors.
- **Prefix Caching, Eviction & Chunked Prefill:** Rolling-hash block-level prefix sharing for growing agent histories, switchable **`lru`** / **`lfu`** eviction policies, and bounded chunked prefill.
- **OpenAI-Compatible Streaming Server + UI:** `/v1/chat/completions` (SSE & JSON), `/v1/models`, `/health`, `/metrics`, live `/dashboard`, built-in `/chat` UI, CORS support, and optional Bearer API-key protection for external web frontends.
- **Multi-Qwen Support with VRAM Guard:** Supports `Qwen2.5-0.5B-Instruct`, `1.5B-Instruct`, `3B-Instruct`, and `7B-Instruct` (automatically checking GPU VRAM before loading).

## Quickstart

```bash
pip install -e .
mini-engine models
mini-engine serve --config settings.toml
```

Open:
- Interactive Chat UI: `[http://127.0.0.1:8000/chat](http://127.0.0.1:8000/chat)`
- Live Metrics Dashboard: `[http://127.0.0.1:8000/dashboard](http://127.0.0.1:8000/dashboard)`
- OpenAI API endpoint: `[http://127.0.0.1:8000/v1/chat/completions](http://127.0.0.1:8000/v1/chat/completions)`

## Connect an External Frontend (e.g., Antigravity Website)
1. Generate your own secret API key and start the server:
   ```bash
   MINI_ENGINE_API_KEY="your-secret-key" mini-engine serve --config settings.toml
   ```
2. Expose over HTTPS via `deploy/Caddyfile` (dedicated server) or `ngrok` (on-demand Kaggle/Colab session).
3. From your frontend, poll `GET /health` for Online/Offline status and call `POST /v1/chat/completions` with `Authorization: Bearer your-secret-key` and `"stream": true`.

## CLI Commands
```bash
mini-engine models                              # Check supported Qwen2.5 sizes vs GPU VRAM
mini-engine serve --config settings.toml        # Start API server, /chat, and /dashboard
mini-engine chat --model Qwen/Qwen2.5-3B-Instruct
mini-engine loadtest --url [http://127.0.0.1:8000](http://127.0.0.1:8000) --agents 6 --turns 3
mini-engine benchmark --models Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-3B-Instruct
pytest -v tests                                 # Run full unit & GPU parity test suite
```

## Model Weights & Licensing
This repository distributes **engine code only** (never model weights). Weights are downloaded directly from Hugging Face under their respective licenses (`Qwen2.5-0.5B/1.5B/7B-Instruct`: Apache-2.0; `Qwen2.5-3B-Instruct`: Qwen Research License for non-commercial research/evaluation).
