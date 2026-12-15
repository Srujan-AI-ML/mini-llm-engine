from pathlib import Path
from typing import Dict

from safetensors import safe_open
import torch

from mini_engine.config import ModelConfig
from mini_engine.model import Qwen2ForCausalLM, Qwen2RotaryEmbedding


def load_qwen2_model(
    model_dir: str | Path,
    device: str = "cuda:0",
    dtype: torch.dtype = torch.float16,
) -> Qwen2ForCausalLM:
    """Instantiate Qwen2ForCausalLM on meta device (0 bytes) and load safetensors directly in target dtype."""
    model_path = Path(model_dir)
    config = ModelConfig.from_json(model_path / "config.json")

    # 1. Build module structure with 0 bytes allocated (avoids the ~13.6 GB FP32 spike)
    with torch.device("meta"):
        model = Qwen2ForCausalLM(config)

    shard_files = sorted(model_path.glob("*.safetensors"))
    if not shard_files:
        raise FileNotFoundError(f"No .safetensors files found in {model_path}")

    # 2. Stream tensors from disk and move directly to target device + dtype
    state_dict: Dict[str, torch.Tensor] = {}
    for shard in shard_files:
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for key in f.keys():
                state_dict[key] = f.get_tensor(key).to(device=device, dtype=dtype)

    # 3. Assign loaded tensors directly onto the meta skeleton
    incompatible = model.load_state_dict(state_dict, strict=False, assign=True)
    if incompatible.unexpected_keys:
        raise RuntimeError(f"Unexpected weight keys: {incompatible.unexpected_keys}")

    allowed_missing = {"lm_head.weight"} if config.tie_word_embeddings else set()
    extra_missing = set(incompatible.missing_keys) - allowed_missing
    if extra_missing:
        raise RuntimeError(f"Missing weight keys: {sorted(extra_missing)}")

    # 4. Re-tie output head and materialize non-persistent RoPE buffer on target device
    if config.tie_word_embeddings:
        model.lm_head.weight = model.model.embed_tokens.weight

    model.model.rotary_emb = Qwen2RotaryEmbedding(
        head_dim=config.head_dim, rope_theta=config.rope_theta
    ).to(device=device)

    # Safety check: ensure no parameter or buffer was accidentally left on meta device
    for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
        if tensor.device.type == "meta":
            raise RuntimeError(f"Tensor '{name}' was left uninitialized on meta device")

    model.requires_grad_(False)
    model.eval()
    return model
