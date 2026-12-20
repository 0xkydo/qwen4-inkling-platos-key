"""CLI: recall / keys / pair.

  python -m plato.run recall --model Qwen/Qwen2.5-1.5B [--limit N]
  python -m plato.run keys   --model Qwen/Qwen2.5-1.5B [--tag recalled]
  python -m plato.run pair   --donor Qwen2.5-1.5B --recipient Qwen/Qwen2.5-7B --name q15b__q7b
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from . import experiment as E
from .facts import by_id, load as load_facts
from .lm import LM, is_correct

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RUNS = ROOT / "runs"


def slug(model_id: str) -> str:
    return model_id.split("/")[-1]


def cmd_recall(a):
    facts = load_facts()
    if a.limit:
        facts = facts[:a.limit]
    lm = LM(a.model, prompt_mode=a.prompt_mode).load(attn_implementation=a.attn)
    out = E.recall_path(slug(a.model))
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if out.exists() and not a.overwrite:
        done = {json.loads(l)["id"]: json.loads(l) for l in out.open()}
    todo = [f for f in facts if f["id"] not in done]
    print(f"{slug(a.model)}: {len(done)} cached, running {len(todo)}", flush=True)
    t0, n_ok = time.time(), sum(1 for r in done.values() if r["correct"])
    with out.open("a" if done else "w") as fh:
        for i in range(0, len(todo), a.batch_size):
            batch = todo[i:i + a.batch_size]
            gens = lm.generate(batch, batch_size=a.batch_size, max_new_tokens=a.max_new_tokens)
            for fact, g in zip(batch, gens):
                ok = is_correct(g, fact["answers"])
                n_ok += ok
                fh.write(json.dumps({"id": fact["id"], "gen": g, "correct": ok}) + "\n")
            fh.flush()
            if i % (a.batch_size * 10) == 0:
                print(f"  {i+len(batch)}/{len(todo)}  {time.time()-t0:.0f}s", flush=True)
    tot = len(done) + len(todo)
    print(f"{slug(a.model)}: recalled {n_ok}/{tot} ({n_ok/max(tot,1):.1%}) in {time.time()-t0:.0f}s -> {out}")
    print(json.dumps(lm.info()))


def cmd_keys(a):
    facts = by_id()
    if a.tag == "recalled":
        ids = sorted(E.recalled_ids(slug(a.model)))
    else:
        ids = sorted(json.loads((DATA / "splits" / f"{a.tag}.json").read_text())["train"] +
                     json.loads((DATA / "splits" / f"{a.tag}.json").read_text())["val"] +
                     json.loads((DATA / "splits" / f"{a.tag}.json").read_text())["test"])
    if a.limit:
        ids = ids[:a.limit]
    lm = LM(a.model, prompt_mode=a.prompt_mode).load(attn_implementation=a.attn)
    t0 = time.time()
    keys = lm.capture_keys([facts[i] for i in ids], batch_size=a.batch_size)
    p = E.save_keys(slug(a.model), ids, keys, a.tag)
    print(f"{tuple(keys.shape)} {keys.dtype} -> {p}  ({time.time()-t0:.0f}s)")
    print(json.dumps(lm.info()))


def cmd_pair(a):
    facts = by_id()
    rec = {slug(a.donor): E.recalled_ids(slug(a.donor)), slug(a.recipient): E.recalled_ids(slug(a.recipient))}
    split = E.make_split(rec, facts, seed=a.seed)
    print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in split.items()}, indent=2))
    lm = LM(a.recipient, prompt_mode=a.prompt_mode).load(attn_implementation=a.attn)
    print(json.dumps(lm.info()))
    out = E.run_pair(slug(a.donor), lm, slug(a.recipient), facts, split, seed=a.seed,
                     grid_points=a.grid_points, max_val_pairs=a.max_val_pairs,
                     max_test_pairs=a.max_test_pairs, batch_size=a.batch_size,
                     layers=tuple(a.layers) if a.layers else None)
    RUNS.mkdir(exist_ok=True)
    p = RUNS / f"{a.name or (slug(a.donor)+'__to__'+slug(a.recipient))}.json"
    p.write_text(json.dumps(out, indent=2))
    print(json.dumps({"layers": out["layers"], "test": out["test"]}, indent=2))
    print("->", p)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (("recall", cmd_recall), ("keys", cmd_keys), ("pair", cmd_pair)):
        s = sub.add_parser(name)
        if name != "pair":
            s.add_argument("--model", required=True)
        else:
            s.add_argument("--donor", required=True)
            s.add_argument("--recipient", required=True)
            s.add_argument("--name")
            s.add_argument("--grid-points", type=int, default=8)
            s.add_argument("--max-val-pairs", type=int, default=200)
            s.add_argument("--max-test-pairs", type=int, default=None)
            s.add_argument("--layers", type=int, nargs=2)
            s.add_argument("--seed", type=int, default=0)
        s.add_argument("--prompt-mode", default="auto", choices=["auto", "base", "chat_prefill", "chat_user"])
        s.add_argument("--attn", default=None)
        s.add_argument("--batch-size", type=int, default=16)
        if name == "recall":
            s.add_argument("--limit", type=int)
            s.add_argument("--max-new-tokens", type=int, default=8)
            s.add_argument("--overwrite", action="store_true")
        if name == "keys":
            s.add_argument("--tag", default="recalled")
            s.add_argument("--limit", type=int)
        s.set_defaults(func=fn)
    a = p.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
