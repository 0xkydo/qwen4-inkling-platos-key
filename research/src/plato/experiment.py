"""Split construction and the swap experiment."""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

import torch

from .lm import LM, is_correct, norm
from .maps import apply_map, fit_rotation, random_rotation, shuffled_rotation

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"


# ------------------------------------------------------------------ splits
def make_split(recalled: dict[str, set[int]], facts: dict[int, dict], seed: int = 0,
               ratios=(0.6, 0.2, 0.2), max_train: int = 5000) -> dict:
    both = sorted(set.intersection(*recalled.values()))
    subjects = sorted({facts[i]["subject"] for i in both})
    random.Random(seed).shuffle(subjects)
    n = len(subjects)
    c1, c2 = int(ratios[0] * n), int((ratios[0] + ratios[1]) * n)
    which = {s: ("train" if k < c1 else "val" if k < c2 else "test") for k, s in enumerate(subjects)}
    split = {"train": [], "val": [], "test": []}
    for i in both:
        split[which[facts[i]["subject"]]].append(i)
    split["train"] = split["train"][:max_train]
    split["_meta"] = {"per_model_recalled": {k: len(v) for k, v in recalled.items()},
                      "both": len(both), "n_subjects": n}
    return split


def make_pairs(ids: list[int], facts: dict[int, dict], seed: int = 0) -> list[tuple[int, int]]:
    """For each fact x, a recipient prompt y of the same relation whose answers don't overlap x's."""
    rng = random.Random(seed)
    by_rel = defaultdict(list)
    for i in ids:
        by_rel[facts[i]["relation"]].append(i)
    alias = {i: {norm(a) for a in facts[i]["answers"]} for i in ids}
    pairs = []
    for x in ids:
        cands = [y for y in by_rel[facts[x]["relation"]]
                 if y != x and not (alias[x] & alias[y])]
        if cands:
            pairs.append((x, rng.choice(cands)))
    return pairs


# ------------------------------------------------------------------ key store
def keys_path(slug: str, tag: str = "recalled") -> Path:
    return DATA / "keys" / f"{slug}__{tag}.pt"


def save_keys(slug: str, ids: list[int], keys: torch.Tensor, tag: str = "recalled"):
    p = keys_path(slug, tag)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"ids": ids, "keys": keys}, p)
    return p


def load_keys(slug: str, tag: str = "recalled") -> tuple[dict[int, int], torch.Tensor]:
    d = torch.load(keys_path(slug, tag), weights_only=True)
    return {i: r for r, i in enumerate(d["ids"])}, d["keys"]


def recall_path(slug: str) -> Path:
    return DATA / "recall" / f"{slug}.jsonl"


def load_recall(slug: str) -> list[dict]:
    with recall_path(slug).open() as f:
        return [json.loads(l) for l in f]


def recalled_ids(slug: str) -> set[int]:
    return {r["id"] for r in load_recall(slug) if r["correct"]}


# ------------------------------------------------------------------ the swap
def layer_grid(n_depths: int, max_frac: float = 0.7, n_points: int = 8) -> list[int]:
    hi = max(1, int(max_frac * n_depths))
    step = max(1, hi // n_points)
    return list(range(1, hi + 1, step))


@torch.no_grad()
def transfer_hits(rec: LM, pairs, vecs, depth, facts, target="x", batch_size=16, max_new_tokens=8):
    """Patch vecs[k] into recipient prompt y_k at `depth`; does it emit x_k's answer?"""
    ys = [facts[y] for _, y in pairs]
    gens = rec.generate(ys, patch_vecs=vecs, depth=depth, batch_size=batch_size, max_new_tokens=max_new_tokens)
    return [is_correct(g, facts[x if target == "x" else y]["answers"]) for (x, y), g in zip(pairs, gens)]


def run_pair(donor_slug: str, recipient: LM, recipient_slug: str, facts: dict[int, dict],
             split: dict, seed: int = 0, grid_points: int = 8, max_val_pairs: int = 200,
             max_test_pairs: int | None = None, layers: tuple[int, int] | None = None,
             batch_size: int = 16, log=print) -> dict:
    rowA, KA = load_keys(donor_slug)
    rowB, KB = load_keys(recipient_slug)
    dA, dB = KA.shape[1], KB.shape[1]      # n_depths

    def K(keys, row, ids, depth):
        return keys[[row[i] for i in ids], depth].float()

    tr = split["train"]
    val_pairs = make_pairs(split["val"], facts, seed)
    random.Random(seed).shuffle(val_pairs)
    val_pairs = val_pairs[:max_val_pairs]
    test_pairs = make_pairs(split["test"], facts, seed + 1)
    if max_test_pairs:
        test_pairs = test_pairs[:max_test_pairs]
    log(f"[{donor_slug} -> {recipient_slug}] train={len(tr)} val_pairs={len(val_pairs)} test_pairs={len(test_pairs)}"
        f" donor_depths={dA} rec_depths={dB}")

    def fit(la, lb, perm=None):
        ZB = K(KB, rowB, tr, lb)
        return fit_rotation(K(KA, rowA, tr, la), ZB if perm is None else ZB[perm])

    def acc(pairs, la, lb, m=None, target="x"):
        m = m or fit(la, lb)
        vecs = apply_map(m, K(KA, rowA, [x for x, _ in pairs], la))
        hits = transfer_hits(recipient, pairs, vecs, lb, facts, target=target, batch_size=batch_size)
        return sum(hits) / len(hits)

    grid = {}
    if layers:
        la, lb = layers
    else:
        gA, gB = layer_grid(dA, n_points=grid_points), layer_grid(dB, n_points=grid_points)
        log(f"  layer search {len(gA)}x{len(gB)} on {len(val_pairs)} val pairs")
        for la in gA:
            row = []
            for lb in gB:
                grid[(la, lb)] = acc(val_pairs, la, lb)
                row.append(f"{grid[(la, lb)]:.2f}")
            log(f"   la={la:3d} " + " ".join(row))
        best = max(grid, key=grid.get)
        for la in range(best[0] - 1, best[0] + 2):
            for lb in range(best[1] - 1, best[1] + 2):
                if 1 <= la < dA and 1 <= lb < dB and (la, lb) not in grid:
                    grid[(la, lb)] = acc(val_pairs, la, lb)
        la, lb = max(grid, key=grid.get)
        log(f"  best val layers: donor {la}/{dA-1} ({la/(dA-1):.0%}) recipient {lb}/{dB-1} ({lb/(dB-1):.0%})"
            f"  val={grid[(la, lb)]:.3f}")

    xs = [x for x, _ in test_pairs]
    m = fit(la, lb)
    donor_test = K(KA, rowA, xs, la)
    rot = transfer_hits(recipient, test_pairs, apply_map(m, donor_test), lb, facts, batch_size=batch_size)
    self_sw = transfer_hits(recipient, test_pairs, K(KB, rowB, xs, lb), lb, facts, batch_size=batch_size)
    rnd = transfer_hits(recipient, test_pairs, apply_map(random_rotation(m, seed), donor_test), lb, facts,
                        batch_size=batch_size)
    perm = torch.randperm(len(tr), generator=torch.Generator().manual_seed(seed))
    shuf_m = fit(la, lb, perm)
    shuf = transfer_hits(recipient, test_pairs, apply_map(shuf_m, donor_test), lb, facts, batch_size=batch_size)

    out = {
        "donor": donor_slug, "recipient": recipient_slug, "seed": seed,
        "n_train": len(tr), "n_val_pairs": len(val_pairs), "n_test_pairs": len(test_pairs),
        "layers": {"donor": la, "donor_depth": la / (dA - 1), "recipient": lb, "recipient_depth": lb / (dB - 1)},
        "test": {
            "rotation": sum(rot) / len(rot),
            "self_swap": sum(self_sw) / len(self_sw),
            "random_rotation": sum(rnd) / len(rnd),
            "shuffled_rotation": sum(shuf) / len(shuf),
        },
        "grid": {f"{a},{b}": v for (a, b), v in sorted(grid.items())},
        "hits": {"rotation": [int(h) for h in rot], "self_swap": [int(h) for h in self_sw]},
        "pairs": test_pairs,
    }
    out["test"]["retention"] = out["test"]["rotation"] / max(out["test"]["self_swap"], 1e-9)
    return out
