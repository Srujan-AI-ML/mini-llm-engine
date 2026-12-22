from dataclasses import dataclass, field
import os
from pathlib import Path
import tomllib
from typing import Dict, List, Optional

import torch

from mini_engine.config import DEFAULT_MODEL_ID, ModelConfig, download_model
from mini_engine.engine import EngineConfig
from mini_engine.paged_cache import EvictionPolicy


class InsufficientGPUMemoryError(RuntimeError):
    """Raised when the selected Qwen model cannot safely fit in available GPU VRAM."""


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    approx_fp16_gb: float
    license_name: str
    notes: str


SUPPORTED_QWEN_MODELS: Dict[str, ModelSpec] = {
    "Qwen/Qwen2.5-0.5B-Instruct": ModelSpec(
        model_id="Qwen/Qwen2.5-0.5B-Instruct",
        approx_fp16_gb=0.95,
        license_name="Apache-2.0",
        notes="Ultra-fast, tiny VRAM footprint; great for quick tests & speculative draft",
    ),
    "Qwen/Qwen2.5-1.5B-Instruct": ModelSpec(
        model_id="Qwen/Qwen2.5-1.5B-Instruct",
        approx_fp16_gb=2.90,
        license_name="Apache-2.0",
        notes="Strong small model; Apache-2.0 license for broad sharing",
    ),
    "Qwen/Qwen2.5-3B-Instruct": ModelSpec(
        model_id="Qwen/Qwen2.5-3B-Instruct",
        approx_fp16_gb=5.85,
        license_name="Qwen Research License",
        notes="Best quality on a single 16 GB T4 (research/evaluation use)",
    ),
    "Qwen/Qwen2.5-7B-Instruct": ModelSpec(
        model_id="Qwen/Qwen2.5-7B-Instruct",
        approx_fp16_gb=14.30,
        license_name="Apache-2.0",
        notes="Requires >16 GB VRAM in FP16 (e.g., 24 GB+ GPU)",
    ),
}


@dataclass
class AppSettings:
    model_id: str = DEFAULT_MODEL_ID
    models_root: str = "/kaggle/working/models"
    model_dir: Optional[str] = None
    device: str = "cuda:0"
    dtype: str = "float16"

    max_active_requests: int = 8
    max_waiting_requests: int = 32
    max_prompt_tokens: int = 2048
    max_new_tokens_limit: int = 1024
    block_size: int = 16
    num_kv_blocks: int = 0
    gpu_memory_utilization: float = 0.85
    enable_prefix_caching: bool = True
    eviction_policy: EvictionPolicy = "lru"
    chunked_prefill_size: Optional[int] = 128

    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: List[str] = field(default_factory=lambda: ["*"])
    api_key: Optional[str] = None

    @classmethod
    def from_toml(cls, path: str | Path) -> "AppSettings":
        with open(path, "rb") as f:
            raw = tomllib.load(f)

        m = raw.get("model", {})
        e = raw.get("engine", {})
        s = raw.get("server", {})

        chunk_raw = e.get("chunked_prefill_size", 128)
        chunk_size = int(chunk_raw) if (chunk_raw is not None and int(chunk_raw) > 0) else None
        eviction = str(e.get("eviction_policy", "lru")).lower()
        if eviction not in ("lru", "lfu"):
            raise ValueError(f"Invalid eviction_policy in settings: {eviction!r}")

        raw_origins = s.get("cors_origins", ["*"])
        if isinstance(raw_origins, list):
            cors_origins = [str(o) for o in raw_origins]
        else:
            cors_origins = [str(raw_origins)]

        file_key = str(s.get("api_key", "")).strip()
        env_key = os.environ.get("MINI_ENGINE_API_KEY", "").strip()
        api_key = env_key or file_key or None

        return cls(
            model_id=str(m.get("model_id", DEFAULT_MODEL_ID)),
            models_root=str(m.get("models_root", "/kaggle/working/models")),
            model_dir=m.get("model_dir"),
            device=str(m.get("device", "cuda:0")),
            dtype=str(m.get("dtype", "float16")),
            max_active_requests=int(e.get("max_active_requests", 8)),
            max_waiting_requests=int(e.get("max_waiting_requests", 32)),
            max_prompt_tokens=int(e.get("max_prompt_tokens", 2048)),
            max_new_tokens_limit=int(e.get("max_new_tokens_limit", 1024)),
            block_size=int(e.get("block_size", 16)),
            num_kv_blocks=int(e.get("num_kv_blocks", 0)),
            gpu_memory_utilization=float(e.get("gpu_memory_utilization", 0.85)),
            enable_prefix_caching=bool(e.get("enable_prefix_caching", True)),
            eviction_policy=eviction,  # type: ignore[arg-type]
            chunked_prefill_size=chunk_size,
            host=str(s.get("host", "0.0.0.0")),
            port=int(s.get("port", 8000)),
            cors_origins=cors_origins,
            api_key=api_key,
        )

    def torch_dtype(self) -> torch.dtype:
        mapping = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }
        key = self.dtype.lower()
        if key not in mapping:
            raise ValueError(f"Unsupported dtype: {self.dtype!r}")
        return mapping[key]

    def resolved_model_dir(self) -> Path:
        if self.model_dir:
            return Path(self.model_dir)
        folder_name = self.model_id.split("/")[-1]
        return Path(self.models_root) / folder_name


def estimate_weights_bytes(config: ModelConfig, dtype: torch.dtype = torch.float16) -> int:
    """Exact byte footprint of Qwen2ForCausalLM weights in the given dtype."""
    elem_bytes = torch.tensor([], dtype=dtype).element_size()
    embed_params = config.vocab_size * config.hidden_size
    q_params = (config.num_attention_heads * config.head_dim) * config.hidden_size + (
        config.num_attention_heads * config.head_dim
    )
    kv_params = 2 * (
        (config.num_key_value_heads * config.head_dim) * config.hidden_size
        + (config.num_key_value_heads * config.head_dim)
    )
    o_params = config.hidden_size * (config.num_attention_heads * config.head_dim)
    mlp_params = 3 * config.hidden_size * config.intermediate_size
    norm_params = 2 * config.hidden_size
    per_layer = q_params + kv_params + o_params + mlp_params + norm_params

    total_params = embed_params + config.num_hidden_layers * per_layer + config.hidden_size
    if not config.tie_word_embeddings:
        total_params += embed_params
    return total_params * elem_bytes


def kv_bytes_per_block(
    config: ModelConfig, block_size: int = 16, dtype: torch.dtype = torch.float16
) -> int:
    elem_bytes = torch.tensor([], dtype=dtype).element_size()
    return (
        2
        * config.num_hidden_layers
        * config.num_key_value_heads
        * block_size
        * config.head_dim
        * elem_bytes
    )


def plan_kv_blocks_for_gpu(
    config: ModelConfig,
    available_vram_bytes: int,
    block_size: int = 16,
    dtype: torch.dtype = torch.float16,
    gpu_memory_utilization: float = 0.85,
    activation_headroom_gb: float = 0.85,
    requested_blocks: int = 0,
    max_auto_blocks: int = 1024,
) -> int:
    weights_bytes = estimate_weights_bytes(config, dtype=dtype)
    headroom_bytes = int(activation_headroom_gb * (1024**3))
    usable_bytes = int(available_vram_bytes * gpu_memory_utilization)
    bytes_per_block = kv_bytes_per_block(config, block_size=block_size, dtype=dtype)

    remaining_for_kv = usable_bytes - weights_bytes - headroom_bytes
    max_fitting_blocks = remaining_for_kv // bytes_per_block

    if max_fitting_blocks < 8:
        weights_gb = weights_bytes / (1024**3)
        avail_gb = available_vram_bytes / (1024**3)
        raise InsufficientGPUMemoryError(
            f"Model weights alone need ~{weights_gb:.2f} GB (+ {activation_headroom_gb:.2f} GB headroom), "
            f"which exceeds the {gpu_memory_utilization * 100:.0f}% budget of {avail_gb:.2f} GB VRAM. "
            "Choose a smaller Qwen2.5 model (e.g., Qwen/Qwen2.5-1.5B-Instruct or Qwen/Qwen2.5-0.5B-Instruct)."
        )

    if requested_blocks > 0:
        if requested_blocks > max_fitting_blocks:
            raise InsufficientGPUMemoryError(
                f"Requested {requested_blocks} KV blocks ({requested_blocks * bytes_per_block / 1024**2:.1f} MB), "
                f"but at most {max_fitting_blocks} blocks fit safely in GPU memory."
            )
        return requested_blocks

    return int(min(max_auto_blocks, max_fitting_blocks))


def ensure_model_downloaded(settings: AppSettings) -> Path:
    model_dir = settings.resolved_model_dir()
    if (model_dir / "config.json").exists() and list(model_dir.glob("*.safetensors")):
        return model_dir
    return download_model(repo_id=settings.model_id, local_dir=model_dir)


def build_engine_config(settings: AppSettings, model_config: ModelConfig) -> EngineConfig:
    dtype = settings.torch_dtype()
    dev = torch.device(settings.device)
    if dev.type == "cuda" and torch.cuda.is_available():
        idx = dev.index if dev.index is not None else 0
        free_bytes, _ = torch.cuda.mem_get_info(idx)
        num_blocks = plan_kv_blocks_for_gpu(
            config=model_config,
            available_vram_bytes=free_bytes,
            block_size=settings.block_size,
            dtype=dtype,
            gpu_memory_utilization=settings.gpu_memory_utilization,
            requested_blocks=settings.num_kv_blocks,
        )
    else:
        num_blocks = settings.num_kv_blocks if settings.num_kv_blocks > 0 else 128

    return EngineConfig(
        max_active_requests=settings.max_active_requests,
        max_waiting_requests=settings.max_waiting_requests,
        max_prompt_tokens=settings.max_prompt_tokens,
        max_new_tokens_limit=settings.max_new_tokens_limit,
        block_size=settings.block_size,
        num_kv_blocks=num_blocks,
        enable_prefix_caching=settings.enable_prefix_caching,
        eviction_policy=settings.eviction_policy,
        chunked_prefill_size=settings.chunked_prefill_size,
    )
