# Cell 6: Tests for v1.0 settings.toml, GPU VRAM guardrails, /chat UI, and multi-Qwen size support
import gc
from pathlib import Path

from fastapi.testclient import TestClient
import pytest
import torch
from transformers import AutoTokenizer

from mini_engine.config import ModelConfig
from mini_engine.engine import EngineConfig, LLMEngine
from mini_engine.sampler import SamplingParams
from mini_engine.server import create_app
from mini_engine.settings import (
    AppSettings,
    InsufficientGPUMemoryError,
    ensure_model_downloaded,
    estimate_weights_bytes,
    plan_kv_blocks_for_gpu,
)
from mini_engine.weights import load_qwen2_model


def test_settings_toml_loading():
    settings_path = Path("/kaggle/working/mini-llm-engine/settings.toml")
    s = AppSettings.from_toml(settings_path)
    assert s.model_id == "Qwen/Qwen2.5-3B-Instruct"
    assert s.eviction_policy in ("lru", "lfu")
    assert s.block_size == 16
    assert s.port == 8000


def test_gpu_memory_guard_accepts_3b_and_rejects_7b_on_t4():
    t4_bytes = int(14.56 * (1024**3))

    cfg_3b = ModelConfig(
        vocab_size=151936,
        hidden_size=2048,
        intermediate_size=11008,
        num_hidden_layers=36,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=128,
        max_position_embeddings=32768,
        rms_norm_eps=1e-6,
        rope_theta=1000000.0,
        tie_word_embeddings=True,
        bos_token_id=151643,
        eos_token_id=151645,
    )
    blocks_3b = plan_kv_blocks_for_gpu(cfg_3b, available_vram_bytes=t4_bytes)
    assert blocks_3b >= 256
    assert 5.5 <= (estimate_weights_bytes(cfg_3b) / (1024**3)) <= 6.0

    # Qwen2.5-7B-Instruct dimensions (~14.2 GB weights alone in FP16 -> must fail cleanly on 14.56 GB T4)
    cfg_7b = ModelConfig(
        vocab_size=152064,
        hidden_size=3584,
        intermediate_size=18944,
        num_hidden_layers=28,
        num_attention_heads=28,
        num_key_value_heads=4,
        head_dim=128,
        max_position_embeddings=32768,
        rms_norm_eps=1e-6,
        rope_theta=1000000.0,
        tie_word_embeddings=False,
        bos_token_id=151643,
        eos_token_id=151645,
    )
    with pytest.raises(InsufficientGPUMemoryError):
        plan_kv_blocks_for_gpu(cfg_7b, available_vram_bytes=t4_bytes)


def test_chat_ui_and_root_redirect(qwen_model_bundle):
    model, tokenizer = qwen_model_bundle
    engine = LLMEngine(model, tokenizer, config=EngineConfig(num_kv_blocks=64), device="cuda:0")
    app = create_app(engine)

    with TestClient(app) as client:
        r_root = client.get("/", follow_redirects=False)
        assert r_root.status_code in (302, 307)
        assert r_root.headers["location"] == "/chat"

        r_chat = client.get("/chat")
        assert r_chat.status_code == 200
        assert "mini-engine Interactive Chat" in r_chat.text
        assert "/v1/chat/completions" in r_chat.text


@torch.no_grad()
def test_second_qwen_size_05b_runs_end_to_end():
    """Verify multi-Qwen size support by running Qwen2.5-0.5B-Instruct (Apache-2.0) on GPU."""
    settings = AppSettings(
        model_id="Qwen/Qwen2.5-0.5B-Instruct",
        device="cuda:1" if torch.cuda.device_count() > 1 else "cuda:0",
    )
    model_dir = ensure_model_downloaded(settings)
    cfg = ModelConfig.from_json(model_dir / "config.json")
    assert cfg.hidden_size == 896 and cfg.num_hidden_layers == 24

    model = None
    engine = None
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        model = load_qwen2_model(model_dir, device=settings.device, dtype=torch.float16)
        engine = LLMEngine(
            model,
            tokenizer,
            config=EngineConfig(num_kv_blocks=64, block_size=16, enable_prefix_caching=True),
            device=settings.device,
        )
        prompt_text = tokenizer.apply_chat_template(
            [{"role": "user", "content": "What is the capital of Japan? One word."}],
            tokenize=False,
            add_generation_prompt=True,
        )
        req_id = engine.add_request(
            tokenizer.encode(prompt_text, add_special_tokens=False),
            params=SamplingParams(max_new_tokens=12, do_sample=False),
        )
        reply = ""
        while engine.has_unfinished_requests():
            for out in engine.step():
                if out.request_id == req_id:
                    reply += out.text_delta

        assert "Tokyo" in reply, f"Unexpected 0.5B reply: {reply!r}"
        assert engine.kv_cache.num_used_blocks == 0
    finally:
        del engine, model
        gc.collect()
        torch.cuda.empty_cache()


def test_cors_and_bearer_api_key_auth(qwen_model_bundle):
    model, tokenizer = qwen_model_bundle
    engine = LLMEngine(model, tokenizer, config=EngineConfig(num_kv_blocks=64), device="cuda:0")
    app = create_app(
        engine,
        model_name="qwen2.5-auth-test",
        cors_origins=["*"],
        api_key="test-secret-key",
    )

    with TestClient(app) as client:
        # 1. CORS preflight for external frontend
        pre = client.options(
            "/v1/chat/completions",
            headers={
                "Origin": "https://my-antigravity-site.example",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Authorization,Content-Type",
            },
        )
        assert pre.status_code == 200
        assert pre.headers.get("access-control-allow-origin") == "*"

        # 2. /health remains open for Online/Offline frontend status badge
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["auth_required"] is True

        # 3. Protected endpoints reject missing/wrong keys with 401
        assert client.get("/v1/models").status_code == 401
        assert client.get("/metrics").status_code == 401
        assert client.get("/v1/models", headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert (
            client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 4},
            ).status_code
            == 401
        )

        # 4. Valid Bearer token succeeds
        ok_models = client.get(
            "/v1/models", headers={"Authorization": "Bearer test-secret-key"}
        )
        assert ok_models.status_code == 200
        ok_metrics = client.get(
            "/metrics", headers={"X-API-Key": "test-secret-key"}
        )
        assert ok_metrics.status_code == 200
