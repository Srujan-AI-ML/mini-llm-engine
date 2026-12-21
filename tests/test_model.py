import gc
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from mini_engine.config import DEFAULT_MODEL_DIR


@torch.no_grad()
def test_forward_matches_huggingface(qwen_model_bundle):
    our_model, tokenizer = qwen_model_bundle
    prompt = "Explain KV caching in two short sentences:"
    inputs = tokenizer(prompt, return_tensors="pt")

    our_logits = our_model(inputs["input_ids"].to("cuda:0")).cpu().float()

    hf_device = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"
    hf_model = AutoModelForCausalLM.from_pretrained(
        DEFAULT_MODEL_DIR,
        torch_dtype=torch.float16,
        device_map=hf_device,
    ).eval()
    hf_logits = hf_model(inputs["input_ids"].to(hf_device)).logits.cpu().float()

    our_top1 = our_logits.argmax(dim=-1)
    hf_top1 = hf_logits.argmax(dim=-1)
    assert torch.equal(our_top1, hf_top1), (
        f"Top-1 token mismatch!\nOurs: {our_top1}\nHF:   {hf_top1}"
    )

    cos_sim = F.cosine_similarity(
        our_logits[:, -1, :], hf_logits[:, -1, :], dim=-1
    ).item()
    assert cos_sim > 0.999, f"Last-token cosine similarity too low: {cos_sim}"

    del hf_model
    gc.collect()
    torch.cuda.empty_cache()
