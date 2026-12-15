import gc
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from mini_engine.config import DEFAULT_MODEL_DIR
from mini_engine.weights import load_qwen2_model


@torch.no_grad()
def test_forward_matches_huggingface():
    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_MODEL_DIR)
    prompt = "Explain KV caching in two short sentences:"
    inputs = tokenizer(prompt, return_tensors="pt")

    # 1. Run our engine on GPU 0
    our_model = load_qwen2_model(
        DEFAULT_MODEL_DIR, device="cuda:0", dtype=torch.float16
    )
    our_logits = our_model(inputs["input_ids"].to("cuda:0")).cpu().float()

    # 2. Run Hugging Face reference model on GPU 1
    hf_device = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"
    hf_model = AutoModelForCausalLM.from_pretrained(
        DEFAULT_MODEL_DIR,
        torch_dtype=torch.float16,
        device_map=hf_device,
    ).eval()
    hf_logits = hf_model(inputs["input_ids"].to(hf_device)).logits.cpu().float()

    # 3. Verify every token position agrees on top-1 prediction and high cosine similarity
    our_top1 = our_logits.argmax(dim=-1)
    hf_top1 = hf_logits.argmax(dim=-1)
    assert torch.equal(our_top1, hf_top1), (
        f"Top-1 token mismatch!\nOurs: {our_top1}\nHF:   {hf_top1}"
    )

    cos_sim = F.cosine_similarity(
        our_logits[:, -1, :], hf_logits[:, -1, :], dim=-1
    ).item()
    assert cos_sim > 0.999, f"Last-token cosine similarity too low: {cos_sim}"

    # Free HF reference model so GPU 1 stays empty
    del hf_model, our_model
    gc.collect()
    torch.cuda.empty_cache()
