"""Loading and generation, shared by evaluation and the dashboard's live demo."""

from __future__ import annotations

import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"


def device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def dtype(dev: str) -> torch.dtype:
    if dev == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if dev == "cpu" and torch.backends.cpu.get_cpu_capability().startswith("AVX512"):
        return torch.bfloat16
    return torch.float32


def load_tokenizer(model: str = MODEL, revision: str | None = REVISION):
    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
    tokenizer.padding_side = "left"
    return tokenizer


def load_model(model: str = MODEL, revision: str | None = REVISION, adapter: str | Path | None = None):
    dev = device()
    net = AutoModelForCausalLM.from_pretrained(model, revision=revision, dtype=dtype(dev))
    if adapter:
        from peft import PeftModel

        # merged weights cost the same to run as the base model, so latency is comparable
        net = PeftModel.from_pretrained(net, str(adapter)).merge_and_unload()
    return net.to(dev).eval()


@torch.inference_mode()
def generate(model, tokenizer, prompts: list[str], max_new_tokens: int = 256) -> list[dict]:
    """Greedy decoding. Returns text and output token count for each prompt."""
    batch = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    if model.device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    out = model.generate(
        **batch,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None,
        pad_token_id=tokenizer.pad_token_id,
    )
    if model.device.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    new = out[:, batch["input_ids"].shape[1] :]
    return [
        {
            "raw": tokenizer.decode(row, skip_special_tokens=True).strip(),
            "output_tokens": int((row != tokenizer.pad_token_id).sum()),
            "prompt_tokens": int(mask.sum()),
            "seconds": seconds,
        }
        for row, mask in zip(new, batch["attention_mask"], strict=True)
    ]
