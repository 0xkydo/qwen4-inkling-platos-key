"""Architecture-agnostic wrapper: one interface for key capture and key swapping.

The post's intervention is "replace the residual-stream state at the last subject token
at layer L". We implement it with forward pre-hooks on the decoder layers, which works
uniformly for:

  * ordinary stacks (one application per layer, e.g. Qwen2.5 / Mistral / Granite),
  * hybrid linear-attention MoE stacks with hyper-connections (Qwen4: the "residual
    stream" at a layer boundary is a 4-stream hyper-state of width hc_count * hidden),
  * looped stacks (Inkling-2: the middle 12 layers are applied 3x, so a token passes
    through 48 layer *applications* built from 24 layer *modules*).

Depth convention: depth k = the state entering the k-th layer application, i.e. the
tensor the block reads. depth 0 is the embedding output. This is the same quantity the
post calls hidden_states[L] (output of block L-1).
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Iterable

import torch

CHAT_TEMPLATE_MARKERS = ("chat_template",)


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s.lower())).strip()


def is_correct(gen: str, answers: Iterable[str]) -> bool:
    """Any alias (>=3 chars) appears as a whole word in the first line of the generation."""
    first = norm(gen.strip().split("\n")[0])
    padded = f" {first} "
    return any(len(a) >= 3 and f" {a} " in padded for a in map(norm, answers))


def text_model(model):
    """Return the module that owns .layers (works for text-only and multimodal wrappers)."""
    m = model
    for _ in range(3):
        if hasattr(m, "layers"):
            return m
        if hasattr(m, "language_model"):
            m = m.language_model
        elif hasattr(m, "model") and hasattr(m.model, "layers"):
            return m.model
        elif hasattr(m, "model"):
            m = m.model
        else:
            break
    raise AttributeError(f"cannot find .layers on {type(model)}")


@dataclass
class LM:
    model_id: str
    device: str = field(default_factory=pick_device)
    dtype: torch.dtype = torch.bfloat16
    prompt_mode: str = "auto"          # "base" | "chat"
    trust_remote_code: bool = False
    max_memory: dict | None = None

    def __post_init__(self):
        from transformers import AutoConfig, AutoTokenizer
        from .registry import spec
        sp = spec(self.model_id)
        self.family = sp.get("family", "unknown")
        tok_kwargs = dict(trust_remote_code=self.trust_remote_code)
        if sp.get("tokenizer_subfolder"):
            tok_kwargs["subfolder"] = sp["tokenizer_subfolder"]
        self.tok = AutoTokenizer.from_pretrained(self.model_id, **tok_kwargs)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token or self.tok.unk_token
        self.cfg = AutoConfig.from_pretrained(self.model_id, trust_remote_code=self.trust_remote_code)
        self.model = None
        self._start = None
        self._n_modules = None
        self._n_depths = None
        if self.prompt_mode == "auto":
            self.prompt_mode = sp["prompt"]

    # ------------------------------------------------------------------ loading
    # Both of our target checkpoints are multimodal wrappers whose top-level config has no
    # AutoModelForCausalLM mapping. The text-only LM classes take the *text* sub-config and
    # simply ignore the vision weights, which is what we want: less memory, same decoder.
    TEXT_LM_CLASS = {"inkling": "Inkling2LoopForCausalLM", "qwen4": "Qwen4MoeForCausalLM"}

    def _load_model(self, attn_implementation: str | None = None):
        import transformers
        from transformers import AutoModelForCausalLM
        kwargs = dict(dtype=self.dtype, trust_remote_code=self.trust_remote_code)
        if attn_implementation:
            kwargs["attn_implementation"] = attn_implementation
        cls_name = self.TEXT_LM_CLASS.get(self.family)
        if cls_name and hasattr(self.cfg, "text_config"):
            cls = getattr(transformers, cls_name)
            return cls.from_pretrained(self.model_id, config=self.cfg.text_config, **kwargs)
        return AutoModelForCausalLM.from_pretrained(self.model_id, **kwargs)

    def load(self, attn_implementation: str | None = None, to_device: bool = True):
        self.model = self._load_model(attn_implementation)
        if to_device:
            self.model = self.model.to(self.device)
        self.model = self.model.eval()
        self.tm = text_model(self.model)
        self.layers = self.tm.layers
        self._n_modules = len(self.layers)
        return self

    # -------------------------------------------------------------- tokenization
    @property
    def start_prefix(self) -> str:
        """A literal start token for tokenizers that add no BOS (Qwen, Granite).

        Without it, a subject at position 0 sits on the attention sink, where
        activations are orders of magnitude larger; those keys wreck the Procrustes fit.
        """
        if self._start is not None:
            return self._start
        ids = self.tok("a")["input_ids"]
        if self.tok.bos_token_id is not None and ids and ids[0] == self.tok.bos_token_id:
            self._start = ""
        else:
            self._start = self.tok.bos_token or "<|endoftext|>"
        return self._start

    # A neutral instruction used only to open an assistant turn we then prefill.
    INSTRUCTION = "Continue the sentence."

    def _assistant_prefix(self) -> str:
        """Everything up to (and including) the assistant header, so that the cloze text
        can be prefilled as the assistant's own partial turn. The last prompt token then
        is the last token of the cloze ("... is"), exactly as in the paper's base-model
        setting, instead of being separated from the answer by template tokens."""
        fam = self.family
        if fam == "qwen4":
            return ("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
                    f"<|im_start|>user\n{self.INSTRUCTION}<|im_end|>\n"
                    "<|im_start|>assistant\n")
        if fam == "inkling":
            pre = self.tok.apply_chat_template(
                [{"role": "user", "content": self.INSTRUCTION}],
                tokenize=False, add_generation_prompt=False, reasoning_effort="none")
            return pre + "<|message_model|><|content_text|>"
        # generic fallback: render the user turn then the plain assistant header
        pre = self.tok.apply_chat_template(
            [{"role": "user", "content": self.INSTRUCTION}],
            tokenize=False, add_generation_prompt=True)
        return pre

    def render(self, fact: dict) -> tuple[str, int, int]:
        """Return (prompt_text, subject_start, subject_end) in characters.

        prompt_mode:
          "base"         raw cloze continuation (paper-era base models)
          "chat_prefill" cloze prefilled as a partial assistant turn (our default for
                         post-trained models: last prompt token == last cloze token)
          "chat_user"    cloze in a user turn, template appends the assistant header
        """
        body = fact["prompt"]
        lo, hi = fact["subj_span"]
        if self.prompt_mode in ("chat_prefill", "chat"):
            pre = self._assistant_prefix() if self.prompt_mode == "chat_prefill" else None
            if pre is None:
                text = self.tok.apply_chat_template(
                    [{"role": "user", "content": body}], tokenize=False, add_generation_prompt=True)
                i = text.rfind(body)
                i = 0 if i < 0 else i
                return text, i + lo, i + hi
            return pre + body, len(pre) + lo, len(pre) + hi
        pre = self.start_prefix
        return pre + body, len(pre) + lo, len(pre) + hi

    def encode(self, facts: list[dict]) -> tuple[dict, torch.Tensor]:
        """Left-padded batch + index of the last subject token in each padded row."""
        texts, spans = [], []
        for f in facts:
            t, s, e = self.render(f)
            texts.append(t)
            spans.append((s, e))
        enc = self.tok(texts, return_tensors="pt", padding=True, return_offsets_mapping=True)
        offs = enc.pop("offset_mapping")
        # `offs` already indexes the padded rows (pad offsets are (0,0) and skipped), so the
        # resulting index is directly usable against the padded hidden states.
        pos = []
        for r, (s, e) in enumerate(spans):
            idx = [i for i, (a, b) in enumerate(offs[r].tolist()) if b > a and a < e]
            pos.append(idx[-1] if idx else 0)
        pos = torch.tensor(pos)
        return enc, pos

    # ------------------------------------------------------------------ hooks
    class _Ctx:
        """Shared state for the layer pre-hooks (sequential execution => call k is depth k)."""

        def __init__(self):
            self.count = 0
            self.capture: list[torch.Tensor | None] | None = None
            self.patch_depth: int | None = None
            self.patch_vec: torch.Tensor | None = None
            self.patch_pos: torch.Tensor | None = None
            self.patched = 0

        def pre(self, mod, args, kwargs):
            k = self.count
            self.count += 1
            hs = args[0] if args else kwargs["hidden_states"]
            if self.capture is not None and k < len(self.capture):
                self.capture[k] = hs
            if self.patch_depth is not None and k == self.patch_depth and hs.shape[1] > 1:
                rows = torch.arange(hs.shape[0], device=hs.device)
                v = self.patch_vec.to(hs.dtype)
                hs = hs.clone()
                cur = hs[rows, self.patch_pos]
                hs[rows, self.patch_pos] = torch.where(torch.isnan(v), cur, v)
                self.patched += 1
                if args:
                    args = (hs,) + tuple(args[1:])
                else:
                    kwargs = {**kwargs, "hidden_states": hs}
            return args, kwargs

    def _hooks(self, state: "LM._Ctx"):
        hs = [L.register_forward_pre_hook(state.pre, with_kwargs=True) for L in self.layers]
        return hs

    @torch.no_grad()
    def capture_keys(self, facts: list[dict], batch_size: int = 8, depths: int | None = None) -> torch.Tensor:
        """[n_facts, n_depths, d] float16 keys: state entering each layer application."""
        out = []
        for i in range(0, len(facts), batch_size):
            batch = facts[i:i + batch_size]
            enc, pos = self.encode(batch)
            enc = enc.to(self.device)
            state = LM._Ctx()
            n = depths or (self._n_depths or self._probe_depths(enc))
            state.capture = [None] * n
            hks = self._hooks(state)
            try:
                self.model(**enc)
            finally:
                for h in hks:
                    h.remove()
            rows = torch.arange(len(batch), device=self.device)
            stack = torch.stack([h[rows, pos.to(self.device)].float().cpu() for h in state.capture], 1)
            out.append(stack)
        return torch.cat(out).to(torch.float16)

    @torch.no_grad()
    def _probe_depths(self, enc) -> int:
        state = LM._Ctx()
        hks = self._hooks(state)
        try:
            self.model(**enc)
        finally:
            for h in hks:
                h.remove()
        self._n_depths = state.count
        return state.count

    @torch.no_grad()
    def generate(self, facts: list[dict], patch_vecs: torch.Tensor | None = None, depth: int | None = None,
                 batch_size: int = 16, max_new_tokens: int = 8) -> list[str]:
        """Greedy generation; optionally overwrite the state at `depth` with patch_vecs."""
        gens = []
        for i in range(0, len(facts), batch_size):
            batch = facts[i:i + batch_size]
            enc, pos = self.encode(batch)
            enc = enc.to(self.device)
            state = LM._Ctx()
            if patch_vecs is not None:
                state.patch_depth = depth
                state.patch_vec = patch_vecs[i:i + batch_size].to(self.device)
                state.patch_pos = pos.to(self.device)
            hks = self._hooks(state)
            try:
                out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                          pad_token_id=self.tok.pad_token_id)
            finally:
                for h in hks:
                    h.remove()
            gens += self.tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return gens

    @torch.no_grad()
    def recall(self, facts: list[dict], batch_size: int = 16, max_new_tokens: int = 8) -> list[bool]:
        gens = self.generate(facts, batch_size=batch_size, max_new_tokens=max_new_tokens)
        return [is_correct(g, f["answers"]) for g, f in zip(gens, facts)]

    def info(self) -> dict:
        return {"model_id": self.model_id, "prompt_mode": self.prompt_mode,
                "n_layer_modules": self._n_modules, "n_depths": self._n_depths,
                "device": self.device, "dtype": str(self.dtype)}
