# Cell 1: Shared session-scoped Qwen2 model fixture so pytest loads weights once
import gc

import pytest
import torch
from transformers import AutoTokenizer

from mini_engine.config import DEFAULT_MODEL_DIR
from mini_engine.weights import load_qwen2_model


@pytest.fixture(scope="session")
def qwen_model_bundle():
    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_MODEL_DIR)
    model = load_qwen2_model(DEFAULT_MODEL_DIR, device="cuda:0", dtype=torch.float16)
    yield model, tokenizer
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@pytest.fixture(autouse=True)
def _cleanup_cuda_after_test():
    yield
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
