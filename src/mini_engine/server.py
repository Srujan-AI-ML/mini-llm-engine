# Cell 2: Frontend-ready OpenAI-compatible FastAPI server v1.0 (CORS + optional API key auth)
import argparse
import asyncio
from collections import deque
from contextlib import asynccontextmanager
import hmac
import json
import threading
import time
from typing import Any, AsyncIterator, Deque, Dict, List, Optional
import uuid

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse
from pydantic import BaseModel, Field
import torch
from transformers import AutoTokenizer
import uvicorn

from mini_engine.chat_ui import CHAT_UI_HTML
from mini_engine.config import DEFAULT_MODEL_DIR, DEFAULT_MODEL_ID
from mini_engine.dashboard import DASHBOARD_HTML
from mini_engine.engine import EngineConfig, LLMEngine, RequestLimitError, StepOutput
from mini_engine.paged_cache import OutOfKVCacheMemoryError
from mini_engine.sampler import SamplingParams
from mini_engine.weights import load_qwen2_model


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: Optional[str] = None
    messages: List[ChatMessage]
    max_tokens: Optional[int] = Field(default=None, ge=1)
    max_completion_tokens: Optional[int] = Field(default=None, ge=1)
    temperature: float = Field(default=0.7, ge=0.0)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    stream: bool = False
    seed: Optional[int] = None


def _openai_error(status_code: int, message: str, err_type: str, code: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "message": message,
                "type": err_type,
                "code": code,
            }
        },
    )


def _gpu_memory_stats(device: torch.device) -> Dict[str, float]:
    if device.type != "cuda" or not torch.cuda.is_available():
        return {"gpu_allocated_mb": 0.0, "gpu_reserved_mb": 0.0, "gpu_total_mb": 0.0}
    idx = device.index if device.index is not None else 0
    allocated = torch.cuda.memory_allocated(idx) / (1024**2)
    reserved = torch.cuda.memory_reserved(idx) / (1024**2)
    total = torch.cuda.get_device_properties(idx).total_memory / (1024**2)
    return {
        "gpu_allocated_mb": round(allocated, 1),
        "gpu_reserved_mb": round(reserved, 1),
        "gpu_total_mb": round(total, 1),
    }


class AsyncEngineDriver:
    """Runs LLMEngine.step() in a background thread and routes StepOutputs to per-request asyncio queues."""

    def __init__(self, engine: LLMEngine):
        self.engine = engine
        self._lock = threading.Lock()
        self._queues: Dict[str, asyncio.Queue[StepOutput]] = {}
        self._wakeup: Optional[asyncio.Event] = None
        self._task: Optional[asyncio.Task] = None
        self._running = False
        self._started_at = time.perf_counter()
        self._history: Deque[Dict[str, Any]] = deque(maxlen=60)
        self._last_sample_ts: float = 0.0

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._started_at = time.perf_counter()
        self._wakeup = asyncio.Event()
        self._task = asyncio.create_task(self._worker_loop())

    async def stop(self) -> None:
        self._running = False
        if self._wakeup is not None:
            self._wakeup.set()
        if self._task is not None:
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    def submit(
        self,
        prompt_ids: List[int],
        params: SamplingParams,
        request_id: Optional[str] = None,
    ) -> tuple[str, asyncio.Queue[StepOutput]]:
        with self._lock:
            req_id = self.engine.add_request(
                prompt_ids=prompt_ids,
                params=params,
                request_id=request_id,
            )
            q: asyncio.Queue[StepOutput] = asyncio.Queue()
            self._queues[req_id] = q
        if self._wakeup is not None:
            self._wakeup.set()
        return req_id, q

    def cancel(self, request_id: str) -> bool:
        with self._lock:
            cancelled = self.engine.cancel_request(request_id)
            self._queues.pop(request_id, None)
        return cancelled

    def release_queue(self, request_id: str) -> None:
        with self._lock:
            self._queues.pop(request_id, None)

    def _record_history_locked(self, snap: Dict[str, Any], force: bool = False) -> None:
        now = time.perf_counter()
        if force or (now - self._last_sample_ts) >= 0.5:
            self._last_sample_ts = now
            self._history.append(
                {
                    "t": round(now - self._started_at, 1),
                    "active_requests": snap["active_requests"],
                    "decode_tok_per_s": snap["decode_tok_per_s"],
                    "prefix_cache_hit_rate_pct": snap["prefix_cache_hit_rate_pct"],
                    "kv_cache_occupancy_pct": snap["kv_cache_occupancy_pct"],
                }
            )

    def stats(self, include_history: bool = False) -> Dict[str, Any]:
        with self._lock:
            snap = self.engine.stats()
            snap["kv_pool_mb"] = round(self.engine.kv_cache.memory_bytes() / (1024**2), 1)
            snap["uptime_s"] = round(time.perf_counter() - self._started_at, 1)
            snap.update(_gpu_memory_stats(self.engine.device))
            self._record_history_locked(snap, force=(len(self._history) == 0))
            if include_history:
                snap["history"] = list(self._history)
            return snap

    def _step_locked(self) -> List[StepOutput]:
        with self._lock:
            outs = self.engine.step()
            snap = self.engine.stats()
            self._record_history_locked(snap, force=False)
            return outs

    async def _worker_loop(self) -> None:
        assert self._wakeup is not None
        while self._running:
            self._wakeup.clear()
            with self._lock:
                has_work = self.engine.has_unfinished_requests()

            if not has_work:
                try:
                    await asyncio.wait_for(self._wakeup.wait(), timeout=0.1)
                except asyncio.TimeoutError:
                    pass
                continue

            outputs = await asyncio.to_thread(self._step_locked)
            with self._lock:
                for out in outputs:
                    q = self._queues.get(out.request_id)
                    if q is not None:
                        q.put_nowait(out)
            await asyncio.sleep(0)


def create_app(
    engine: LLMEngine,
    model_name: str = DEFAULT_MODEL_ID,
    cors_origins: Optional[List[str]] = None,
    api_key: Optional[str] = None,
) -> FastAPI:
    driver = AsyncEngineDriver(engine)
    expected_key = api_key.strip() if api_key else None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        driver.start()
        try:
            yield
        finally:
            await driver.stop()

    app = FastAPI(title="mini-engine OpenAI API", version="1.0.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins if cors_origins is not None else ["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.driver = driver
    app.state.model_name = model_name

    def _verify_auth(request: Request) -> Optional[JSONResponse]:
        if not expected_key:
            return None
        auth_header = request.headers.get("authorization", "")
        token = ""
        if auth_header.lower().startswith("bearer "):
            token = auth_header[7:].strip()
        else:
            token = request.headers.get("x-api-key", "").strip()
        if not token or not hmac.compare_digest(token, expected_key):
            return _openai_error(
                401,
                "Invalid or missing API key. Pass 'Authorization: Bearer <key>'.",
                "authentication_error",
                "invalid_api_key",
            )
        return None

    @app.get("/", include_in_schema=False)
    async def root_redirect() -> RedirectResponse:
        return RedirectResponse(url="/chat")

    @app.get("/chat", response_class=HTMLResponse)
    async def chat_ui() -> HTMLResponse:
        return HTMLResponse(content=CHAT_UI_HTML)

    @app.get("/dashboard", response_class=HTMLResponse)
    async def dashboard() -> HTMLResponse:
        return HTMLResponse(content=DASHBOARD_HTML)

    @app.get("/health")
    async def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "model": model_name,
            "auth_required": bool(expected_key),
            **driver.stats(include_history=False),
        }

    @app.get("/metrics")
    async def metrics(request: Request):
        err = _verify_auth(request)
        if err is not None:
            return err
        return {"status": "ok", "model": model_name, **driver.stats(include_history=True)}

    @app.get("/v1/models")
    async def list_models(request: Request):
        err = _verify_auth(request)
        if err is not None:
            return err
        return {
            "object": "list",
            "data": [
                {
                    "id": model_name,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "mini-engine",
                }
            ],
        }

    @app.post("/v1/requests/{request_id}/cancel")
    async def cancel_request_endpoint(request_id: str, request: Request):
        err = _verify_auth(request)
        if err is not None:
            return err
        cancelled = driver.cancel(request_id)
        return {"request_id": request_id, "cancelled": cancelled}

    @app.post("/v1/chat/completions")
    async def chat_completions(body: ChatCompletionRequest, request: Request):
        err = _verify_auth(request)
        if err is not None:
            return err

        if not body.messages:
            return _openai_error(
                400, "messages cannot be empty.", "invalid_request_error", "empty_messages"
            )

        max_new = body.max_completion_tokens or body.max_tokens or 256
        params = SamplingParams(
            max_new_tokens=max_new,
            temperature=body.temperature,
            top_p=body.top_p,
            do_sample=body.temperature > 0.0,
            seed=body.seed,
        )

        msg_dicts = [{"role": m.role, "content": m.content} for m in body.messages]
        prompt_text = engine.tokenizer.apply_chat_template(
            msg_dicts, tokenize=False, add_generation_prompt=True
        )
        prompt_ids = engine.tokenizer.encode(prompt_text, add_special_tokens=False)

        completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created_ts = int(time.time())
        resp_model = body.model or model_name

        try:
            req_id, q = driver.submit(
                prompt_ids=prompt_ids, params=params, request_id=completion_id
            )
        except OutOfKVCacheMemoryError as exc:
            return _openai_error(503, str(exc), "out_of_memory_error", "kv_cache_oom")
        except RequestLimitError as exc:
            status = 429 if "queue is full" in str(exc).lower() else 400
            code = "server_overloaded" if status == 429 else "request_limit_exceeded"
            return _openai_error(status, str(exc), "invalid_request_error", code)

        # --- Streaming SSE response ---
        if body.stream:
            async def event_stream() -> AsyncIterator[str]:
                finished = False
                try:
                    first_chunk = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created_ts,
                        "model": resp_model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"role": "assistant", "content": ""},
                                "finish_reason": None,
                            }
                        ],
                    }
                    yield f"data: {json.dumps(first_chunk)}\n\n"

                    while True:
                        if await request.is_disconnected():
                            break
                        try:
                            out = await asyncio.wait_for(q.get(), timeout=0.25)
                        except asyncio.TimeoutError:
                            continue

                        if out.finish_reason == "oom":
                            err_payload = {
                                "error": {
                                    "message": out.error or "KV cache out of memory",
                                    "type": "out_of_memory_error",
                                    "code": "kv_cache_oom",
                                }
                            }
                            yield f"data: {json.dumps(err_payload)}\n\n"
                            finished = True
                            break

                        if out.text_delta:
                            chunk = {
                                "id": completion_id,
                                "object": "chat.completion.chunk",
                                "created": created_ts,
                                "model": resp_model,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {"content": out.text_delta},
                                        "finish_reason": None,
                                    }
                                ],
                            }
                            yield f"data: {json.dumps(chunk)}\n\n"

                        if out.finished:
                            final_chunk = {
                                "id": completion_id,
                                "object": "chat.completion.chunk",
                                "created": created_ts,
                                "model": resp_model,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {},
                                        "finish_reason": out.finish_reason or "stop",
                                    }
                                ],
                                "usage": {
                                    "prompt_tokens": out.prompt_tokens,
                                    "completion_tokens": out.completion_tokens,
                                    "total_tokens": out.prompt_tokens + out.completion_tokens,
                                    "cached_prefix_tokens": out.cached_prefix_tokens,
                                },
                            }
                            yield f"data: {json.dumps(final_chunk)}\n\n"
                            finished = True
                            break

                    yield "data: [DONE]\n\n"
                finally:
                    if not finished:
                        driver.cancel(req_id)
                    else:
                        driver.release_queue(req_id)

            return StreamingResponse(event_stream(), media_type="text/event-stream")

        # --- Non-streaming JSON response ---
        chunks: List[str] = []
        finish_reason = "stop"
        prompt_tokens = len(prompt_ids)
        completion_tokens = 0
        cached_prefix_tokens = 0
        finished = False

        try:
            while True:
                if await request.is_disconnected():
                    break
                try:
                    out = await asyncio.wait_for(q.get(), timeout=0.25)
                except asyncio.TimeoutError:
                    continue

                if out.finish_reason == "oom":
                    finished = True
                    return _openai_error(
                        503,
                        out.error or "KV cache out of memory",
                        "out_of_memory_error",
                        "kv_cache_oom",
                    )

                if out.text_delta:
                    chunks.append(out.text_delta)

                if out.finished:
                    finish_reason = out.finish_reason or "stop"
                    prompt_tokens = out.prompt_tokens
                    completion_tokens = out.completion_tokens
                    cached_prefix_tokens = out.cached_prefix_tokens
                    finished = True
                    break
        finally:
            if not finished:
                driver.cancel(req_id)
            else:
                driver.release_queue(req_id)

        return {
            "id": completion_id,
            "object": "chat.completion",
            "created": created_ts,
            "model": resp_model,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "".join(chunks),
                    },
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
                "cached_prefix_tokens": cached_prefix_tokens,
            },
        }

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="mini-engine v1.0 OpenAI-compatible Server")
    parser.add_argument("--model-dir", type=str, default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--model-name", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-active-requests", type=int, default=8)
    parser.add_argument("--max-waiting-requests", type=int, default=32)
    parser.add_argument("--max-prompt-tokens", type=int, default=2048)
    parser.add_argument("--max-new-tokens-limit", type=int, default=1024)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--num-kv-blocks", type=int, default=256)
    parser.add_argument("--eviction-policy", type=str, choices=["lru", "lfu"], default="lru")
    parser.add_argument("--chunked-prefill-size", type=int, default=128)
    parser.add_argument("--disable-prefix-caching", action="store_true")
    parser.add_argument("--api-key", type=str, default=None)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = load_qwen2_model(args.model_dir, device=args.device, dtype=torch.float16)
    engine_cfg = EngineConfig(
        max_active_requests=args.max_active_requests,
        max_waiting_requests=args.max_waiting_requests,
        max_prompt_tokens=args.max_prompt_tokens,
        max_new_tokens_limit=args.max_new_tokens_limit,
        block_size=args.block_size,
        num_kv_blocks=args.num_kv_blocks,
        enable_prefix_caching=not args.disable_prefix_caching,
        eviction_policy=args.eviction_policy,
        chunked_prefill_size=args.chunked_prefill_size if args.chunked_prefill_size > 0 else None,
    )
    engine = LLMEngine(model, tokenizer, config=engine_cfg, device=args.device)
    app = create_app(engine, model_name=args.model_name, api_key=args.api_key)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
