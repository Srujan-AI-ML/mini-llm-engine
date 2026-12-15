from mini_engine.config import (
    DEFAULT_MODEL_DIR,
    ModelConfig,
    download_model,
    inspect_safetensors,
)


def test_download_and_load_config():
    path = download_model(local_dir=DEFAULT_MODEL_DIR)
    assert (path / "config.json").exists()

    cfg = ModelConfig.from_json(path / "config.json")
    assert cfg.hidden_size == 2048
    assert cfg.intermediate_size == 11008
    assert cfg.num_hidden_layers == 36
    assert cfg.num_attention_heads == 16
    assert cfg.num_key_value_heads == 2
    assert cfg.head_dim == 128
    assert cfg.vocab_size == 151936


def test_safetensors_shards_readable():
    shards = sorted(DEFAULT_MODEL_DIR.glob("*.safetensors"))
    assert len(shards) >= 1

    tensors = inspect_safetensors(DEFAULT_MODEL_DIR)
    names = {name for name, _ in tensors}
    assert "model.embed_tokens.weight" in names
    assert "model.norm.weight" in names
    assert "model.layers.35.self_attn.q_proj.weight" in names
