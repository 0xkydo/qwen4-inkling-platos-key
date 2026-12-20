"""Per-model protocol settings.

The post used base models with a zero-shot cloze prompt. Two of our targets are
post-trained chat models, so we render the same cloze content inside the model's chat
template (the subject token is still the last subject token of the user turn).

prompt: "base" = raw cloze continuation, "chat" = cloze content inside a user turn.
"""
from __future__ import annotations

MODELS: dict[str, dict] = {
    # ---- the post's model era (base checkpoints) ----
    "Qwen/Qwen2.5-1.5B": {"prompt": "base", "family": "qwen2.5"},
    "Qwen/Qwen2.5-7B": {"prompt": "base", "family": "qwen2.5"},
    "Qwen/Qwen2.5-14B": {"prompt": "base", "family": "qwen2.5"},
    "ibm-granite/granite-3.1-2b-base": {"prompt": "base", "family": "granite"},
    "mistralai/Mistral-7B-v0.1": {"prompt": "base", "family": "mistral"},
    # ---- the two new models ----
    "Qwen/Qwen4-35B-A3B-FP8": {"prompt": "chat_prefill", "family": "qwen4", "tokenizer_subfolder": "tokenizer-compat", "note": "post-trained, hybrid linear attn, hyper-connections"},
    "thinkingmachines/Inkling-2-Mini": {"prompt": "chat_prefill", "family": "inkling", "note": "post-trained, looped core, block attention residual"},
    # ---- alternates ----
    "Qwen/Qwen4-35B-A3B": {"prompt": "chat_prefill", "family": "qwen4", "tokenizer_subfolder": "tokenizer-compat", "note": "bf16 base release"},
    "thinkingmachines/Inkling-2-Mini-Base": {"prompt": "base", "family": "inkling", "note": "base release (NVFP4)"},
}


def spec(model_id: str) -> dict:
    if model_id in MODELS:
        return MODELS[model_id]
    low = model_id.lower()
    chat = any(k in low for k in ("instruct", "-it", "chat", "mini", "small"))
    return {"prompt": "chat_user" if chat else "base", "family": "unknown"}
