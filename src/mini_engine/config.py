from dataclasses import dataclass
import json
from pathlib import Path
from typing import List, Tuple

from huggingface_hub import snapshot_download
from safetensors import safe_open

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
DEFAULT_MODEL_DIR = Path("/kaggle/working/models/Qwen2.5-3B-Instruct")


@dataclass
class ModelConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    max_position_embeddings: int
    rms_norm_eps: float
    rope_theta: float
    tie_word_embeddings: bool
    bos_token_id: int
    eos_token_id: int

    @classmethod
    def from_json(cls, config_path: str | Path) -> "ModelConfig":
        with open(config_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        hidden_size = data["hidden_size"]
        num_attention_heads = data["num_attention_heads"]
        head_dim = data.get("head_dim", hidden_size // num_attention_heads)

        eos = data.get("eos_token_id", 151645)
        if isinstance(eos, list):
            eos = eos[0]

        return cls(
            vocab_size=data["vocab_size"],
            hidden_size=hidden_size,
            intermediate_size=data["intermediate_size"],
            num_hidden_layers=data["num_hidden_layers"],
            num_attention_heads=num_attention_heads,
            num_key_value_heads=data["num_key_value_heads"],
            head_dim=head_dim,
            max_position_embeddings=data["max_position_embeddings"],
            rms_norm_eps=data["rms_norm_eps"],
            rope_theta=float(data.get("rope_theta", 1000000.0)),
            tie_word_embeddings=bool(data.get("tie_word_embeddings", True)),
            bos_token_id=int(data.get("bos_token_id", 151643)),
            eos_token_id=int(eos),
        )


def download_model(
    repo_id: str = DEFAULT_MODEL_ID,
    local_dir: str | Path = DEFAULT_MODEL_DIR,
) -> Path:
    """Download model weights, config, and tokenizer files locally."""
    local_path = Path(local_dir)
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(local_path),
    )
    return local_path


def inspect_safetensors(model_dir: str | Path) -> List[Tuple[str, Tuple[int, ...]]]:
    """Return a list of (tensor_name, shape) across all .safetensors shard files."""
    model_path = Path(model_dir)
    files = sorted(model_path.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No .safetensors files found in {model_path}")

    tensors: List[Tuple[str, Tuple[int, ...]]] = []
    for file in files:
        with safe_open(str(file), framework="pt", device="cpu") as f:
            for key in f.keys():
                shape = tuple(f.get_slice(key).get_shape())
                tensors.append((key, shape))
    return tensors
