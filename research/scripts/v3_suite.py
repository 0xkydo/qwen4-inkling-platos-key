"""v3 Complete Statistical & Experimental Protocol Suite (Strict Two-Model Scope).

Strictly scoped to direct bidirectional representation transfer between
`Qwen4-35B-A3B-FP8` and `Inkling-2-Mini` (`q2i` and `i2q`), with zero
multi-model routing or intermediate bridge models.

Subcommands (`--stage`):
  split     Build relation-stratified subject-disjoint split across ALL 16 PopQA
            relations, 5-fold cross-fitting splits, without-replacement derangement
            pairs, type-neutral + typed cross-relation prompts, and strictly
            disjoint dark-memory pairs (`data/splits/v3_two_model.json`).
  extract   Verify 4/4 own-key identity, run 40-layer Qwen4 FP8 audit, run Direct-QA
            zero-shot + cloze-abstention audit on recipient dark-memory facts, and
            extract/cache `main`, `neutral_cross`, `typed_cross`, and `natural_qa`
            keys (`data/keys/v3_<slug>.pt`, `results/v3_extract_<slug>.json`).
  offline   Compute Layer-0 vs 40x48 mKNN grids, writeability-constrained mKNN,
            and 5 random relation-stratified split-half consistency runs on locked
            layers/carriers with shared outlier masks and within-relation residualized
            round-trip cosine (`results/v3_offline_geometry.json`).
  eval      Run focused Stage-1/2 sweep (inner-CV `s`, union of top-5 raw + top-5
            smoothed cells unlocking `d=36`) and full Stage-3 suite: 1-factor
            isometry ladder, Ridge/RRR/Layer-0 ceilings, strictly rank-matched
            controls (Full-Rank & PCA-256), causal split-half round-trip, symmetric
            reverse-locked pairs, ontology-disjoint OOD, type-neutral vs typed
            cross-relation, abstention-stratified dark-memory rescue, direction-
            specific mechanistic & ecological probes, and 5-fold cross-fitting
            (`results/v3_full_{q2i,i2q}.json`).
  summarize Aggregate all v3 outputs with two-way dyadic `(subj_x, subj_y)` bootstrap
            CIs, relation-cluster (`G=16`) CIs, PopQA-16 reweighted accuracy + Manski
            bounds, injective-only retention, `strict_noretract` vs `relaxed` scoring,
            and Holm-Bonferroni adjusted p-values/CIs (`results/v3_master_summary.json`).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from plato.facts import by_id
from plato.lm import norm
from plato.v3_engine import (
    V3LM,
    apply_map_v3,
    fit_procrustes_v3,
    fit_ridge_v3,
    fit_rrr_cca_v3,
    is_correct_clean,
    make_random_map_v3,
    mknn_overlap,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"

QWEN4_ID = "Qwen/Qwen4-35B-A3B-FP8"
INKLING_ID = "thinkingmachines/Inkling-2-Mini"
QWEN4_SLUG = "Qwen4-35B-A3B-FP8"
INKLING_SLUG = "Inkling-2-Mini"

CATEGORICAL_RELS = {"country", "genre", "occupation", "religion", "sport", "color"}
GEO_RELS = {"country", "capital", "capital of", "place of birth"}

# Type-neutral cross-relation templates: zero entity-ontology cues before `{s}`
NEUTRAL_CROSS_TEMPLATES = (
    "Regarding {s}, available records note that",
    "In records concerning {s}, it is stated that",
)

# Original typed unrelated templates retained strictly for typed vs type-neutral ablation
TYPED_CROSS_TEMPLATES = {
    "capital": "A major historical event in {s} occurred in",
    "capital of": "The population of {s} grew rapidly during",
    "country": "Visitors traveling to {s} often admire",
    "place of birth": "A biography chronicling the career of {s} discusses",
    "occupation": "An interview featuring {s} was published in",
    "father": "Historical records mentioning {s} date back to",
    "mother": "Historical records mentioning {s} date back to",
    "director": "A critical review of {s} praised its pacing in",
    "producer": "The theatrical release of {s} took place in",
    "screenwriter": "Audiences watching {s} first noticed",
    "composer": "A retrospective on {s} highlighted",
    "genre": "A contemporary review of {s} appeared in",
    "author": "The first edition of {s} was printed in",
    "color": "Photographs depicting {s} are found in",
    "religion": "Writings associated with {s} were preserved in",
    "sport": "News coverage featuring {s} appeared in",
}

QWEN4_SWEEP_LAYERS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 19, 20, 24]
INKLING_SWEEP_DEPTHS = [1, 5, 6, 10, 11, 12, 16, 17, 18, 22, 23, 24, 29, 30, 35, 36, 41, 42, 43]


# ==============================================================================
# Statistical & Matching Utilities (Pure Python / NumPy)
# ==============================================================================

def disjoint_answer(fx: dict, fy: dict) -> bool:
    """True iff two facts have no overlapping or substring-overlapping normalized aliases."""
    ax = {norm(a) for a in fx["answers"] if norm(a)}
    ay = {norm(a) for a in fy["answers"] if norm(a)}
    if ax & ay:
        return False
    for s1 in ax:
        for s2 in ay:
            if len(s1) >= 3 and len(s2) >= 3 and (s1 in s2 or s2 in s1):
                return False
    return True


def _max_bipartite_matching(adj: list[list[int]], n_right: int) -> list[tuple[int, int]]:
    """Augmenting-path maximum cardinality bipartite matching (deterministic given adj order)."""
    match_r = [-1] * n_right
    for u in range(len(adj)):
        visited = [False] * n_right

        def dfs(x: int) -> bool:
            for v in adj[x]:
                if visited[v]:
                    continue
                visited[v] = True
                if match_r[v] == -1 or dfs(match_r[v]):
                    match_r[v] = x
                    return True
            return False

        dfs(u)
    return [(u, v) for v, u in enumerate(match_r) if u != -1]


def make_derangement_pairs(
    pool_ids: list[int],
    facts: dict[int, dict],
    seed: int = 0,
) -> list[tuple[int, int]]:
    """Maximum without-replacement within-relation derangement pairs `(x, y)`.

    Guarantees within every relation:
    - Each donor fact `x` is used at most once.
    - Each recipient fact `y` (and recipient subject) is used at most once.
    - `x != y`, `subject(x) != subject(y)`, and `disjoint_answer(x, y)`.
    """
    rng = random.Random(seed)
    by_rel: dict[str, list[int]] = defaultdict(list)
    for fid in pool_ids:
        by_rel[facts[fid]["relation"]].append(fid)

    all_pairs: list[tuple[int, int]] = []
    for rel in sorted(by_rel):
        rel_ids = list(by_rel[rel])
        rng.shuffle(rel_ids)
        # Keep at most 1 recipient candidate per subject within a relation
        y_ids = []
        seen_y_subj = set()
        for fid in rel_ids:
            s = facts[fid]["subject"]
            if s not in seen_y_subj:
                seen_y_subj.add(s)
                y_ids.append(fid)
        rng.shuffle(y_ids)

        adj: list[list[int]] = []
        for x in rel_ids:
            fx = facts[x]
            nbrs = [
                j for j, y in enumerate(y_ids)
                if y != x
                and facts[y]["subject"] != fx["subject"]
                and disjoint_answer(fx, facts[y])
            ]
            rng.shuffle(nbrs)
            adj.append(nbrs)

        matching = _max_bipartite_matching(adj, len(y_ids))
        rel_pairs = [(rel_ids[u], y_ids[v]) for u, v in matching]
        rel_pairs.sort(key=lambda p: p[0])
        all_pairs.extend(rel_pairs)
    rng.shuffle(all_pairs)
    return all_pairs


def make_minimal_repeat_bipartite_pairs(
    x_ids: list[int],
    y_pool_ids: list[int],
    facts: dict[int, dict],
    max_pairs: int = 300,
    seed: int = 0,
) -> list[tuple[int, int]]:
    """Pair disjoint donors `x` against `y_pool` without replacement as far as pool allows.

    If a relation has more donors than `y_pool` recipients, cycles through `y_pool`
    with minimal recipient multiplicity (never repeating a recipient until all eligible
    recipients in that relation have been used at the current multiplicity level).
    """
    rng = random.Random(seed)
    by_rel_y: dict[str, list[int]] = defaultdict(list)
    for y in y_pool_ids:
        by_rel_y[facts[y]["relation"]].append(y)
    for r in by_rel_y:
        rng.shuffle(by_rel_y[r])

    x_shuf = list(x_ids)
    rng.shuffle(x_shuf)
    # Enforce unique donor subjects
    unique_x = []
    seen_x_subj = set()
    for x in x_shuf:
        s = facts[x]["subject"]
        if s not in seen_x_subj:
            seen_x_subj.add(s)
            unique_x.append(x)

    y_use_count: Counter[int] = Counter()
    pairs: list[tuple[int, int]] = []
    for x in unique_x:
        if len(pairs) >= max_pairs:
            break
        fx = facts[x]
        cands = [
            y for y in by_rel_y.get(fx["relation"], [])
            if y != x
            and facts[y]["subject"] != fx["subject"]
            and disjoint_answer(fx, facts[y])
        ]
        if not cands:
            continue
        min_use = min(y_use_count[y] for y in cands)
        best_cands = [y for y in cands if y_use_count[y] == min_use]
        chosen_y = rng.choice(best_cands)
        y_use_count[chosen_y] += 1
        pairs.append((x, chosen_y))
    return pairs


def _pick_disjoint_answer_pair(
    subjs: list[str],
    subj_rel_fids: dict[str, list[int]],
    facts: dict[int, dict],
) -> tuple[str, str] | None:
    """Find two subjects in `subjs` whose facts in this relation have disjoint answers."""
    for i in range(len(subjs)):
        fi = facts[subj_rel_fids[subjs[i]][0]]
        for j in range(i + 1, len(subjs)):
            fj = facts[subj_rel_fids[subjs[j]][0]]
            if disjoint_answer(fi, fj):
                return subjs[i], subjs[j]
    return None


def build_stratified_subject_split(
    both_ids: list[int],
    facts: dict[int, dict],
    seed: int = 0,
) -> tuple[dict[str, list[int]], dict[str, str]]:
    """Relation-stratified ~60/20/20 subject-disjoint split covering ALL 16 relations.

    Processes relations rarest-first so tiny relations (`producer=4`, `mother=9`)
    always receive >=2 distinct-answer test subjects while keeping zero subject
    overlap across `train`, `val`, and `test`.
    """
    rng = random.Random(seed)
    rel_freq = Counter(facts[fid]["relation"] for fid in both_ids)
    subj_fids: dict[str, list[int]] = defaultdict(list)
    for fid in both_ids:
        subj_fids[facts[fid]["subject"]].append(fid)

    # Assign each subject to its rarest relation so rare relations get priority
    subj_primary_rel = {
        s: min((facts[fid]["relation"] for fid in fids), key=lambda r: (rel_freq[r], r))
        for s, fids in subj_fids.items()
    }
    by_primary_rel: dict[str, list[str]] = defaultdict(list)
    for s, r in subj_primary_rel.items():
        by_primary_rel[r].append(s)

    subj_split: dict[str, str] = {}
    rel_assigned_fids: dict[str, dict[str, list[int]]] = defaultdict(
        lambda: {"train": [], "val": [], "test": []}
    )

    def assign_subj(s: str, part: str) -> None:
        subj_split[s] = part
        for fid in subj_fids[s]:
            rel_assigned_fids[facts[fid]["relation"]][part].append(fid)

    for rel in sorted(rel_freq.keys(), key=lambda r: (rel_freq[r], r)):
        pool = sorted(by_primary_rel.get(rel, []))
        rng.shuffle(pool)
        subj_rel_fids = {
            s: [fid for fid in subj_fids[s] if facts[fid]["relation"] == rel]
            for s in pool
        }

        already_te = len(rel_assigned_fids[rel]["test"])
        already_va = len(rel_assigned_fids[rel]["val"])
        n_tot = len(pool) + already_te + already_va + len(rel_assigned_fids[rel]["train"])

        if n_tot <= 5:
            # e.g. producer (n=4): 2 train, 0 val, 2 test
            tgt_te = 2
            tgt_va = 0
        elif n_tot <= 11:
            # e.g. mother (n=9): 5 train, 2 val, 2 test
            tgt_te = 2
            tgt_va = 2
        else:
            tgt_te = max(2, round(0.20 * n_tot))
            tgt_va = max(2, round(0.20 * n_tot))

        need_te = max(0, tgt_te - already_te)
        need_va = max(0, tgt_va - already_va)

        rem = list(pool)
        # Ensure test has >=2 disjoint-answer facts in this relation
        if already_te < 2 and need_te >= 2 and len(rem) >= 2:
            pair = _pick_disjoint_answer_pair(rem, subj_rel_fids, facts)
            if pair is not None:
                for s in pair:
                    assign_subj(s, "test")
                    rem.remove(s)
                need_te -= 2
        for _ in range(min(need_te, len(rem))):
            assign_subj(rem.pop(0), "test")

        # Ensure val has >=2 disjoint-answer facts when tgt_va >= 2
        if already_va < 2 and need_va >= 2 and len(rem) >= 2:
            pair = _pick_disjoint_answer_pair(rem, subj_rel_fids, facts)
            if pair is not None:
                for s in pair:
                    assign_subj(s, "val")
                    rem.remove(s)
                need_va -= 2
        for _ in range(min(need_va, len(rem))):
            assign_subj(rem.pop(0), "val")

        for s in rem:
            assign_subj(s, "train")

    split_ids = {"train": [], "val": [], "test": []}
    for fid in sorted(both_ids):
        split_ids[subj_split[facts[fid]["subject"]]].append(fid)

    # Strict disjointness assertions
    s_tr = {facts[i]["subject"] for i in split_ids["train"]}
    s_va = {facts[i]["subject"] for i in split_ids["val"]}
    s_te = {facts[i]["subject"] for i in split_ids["test"]}
    assert not (s_tr & s_va) and not (s_tr & s_te) and not (s_va & s_te), "Subject leakage across splits!"
    return split_ids, subj_split


def build_stratified_kfold_subjects(
    fact_ids: list[int],
    facts: dict[int, dict],
    n_folds: int = 5,
    seed: int = 0,
) -> list[list[int]]:
    """Relation-stratified subject-disjoint K-fold partition of `fact_ids`."""
    rng = random.Random(seed)
    rel_freq = Counter(facts[fid]["relation"] for fid in fact_ids)
    subj_fids: dict[str, list[int]] = defaultdict(list)
    for fid in fact_ids:
        subj_fids[facts[fid]["subject"]].append(fid)

    subj_primary_rel = {
        s: min((facts[fid]["relation"] for fid in fids), key=lambda r: (rel_freq[r], r))
        for s, fids in subj_fids.items()
    }
    by_rel: dict[str, list[str]] = defaultdict(list)
    for s, r in subj_primary_rel.items():
        by_rel[r].append(s)

    fold_subjs: list[list[str]] = [[] for _ in range(n_folds)]
    fold_sizes = [0] * n_folds

    for rel in sorted(rel_freq.keys(), key=lambda r: (rel_freq[r], r)):
        pool = sorted(by_rel.get(rel, []))
        rng.shuffle(pool)
        subj_rel_fids = {
            s: [fid for fid in subj_fids[s] if facts[fid]["relation"] == rel]
            for s in pool
        }
        # For tiny relations (< 2*n_folds), group in pairs so folds don't get unusable singletons
        if len(pool) < 2 * n_folds and len(pool) >= 2:
            rem = list(pool)
            fold_order = sorted(range(n_folds), key=lambda f: fold_sizes[f])
            fi = 0
            while len(rem) >= 2 and fi < n_folds:
                pair = _pick_disjoint_answer_pair(rem, subj_rel_fids, facts)
                chosen = list(pair) if pair is not None else [rem[0], rem[1]]
                f_idx = fold_order[fi]
                for s in chosen:
                    fold_subjs[f_idx].append(s)
                    fold_sizes[f_idx] += len(subj_fids[s])
                    rem.remove(s)
                fi += 1
            for s in rem:
                f_idx = fold_order[0]
                fold_subjs[f_idx].append(s)
                fold_sizes[f_idx] += len(subj_fids[s])
        else:
            fold_order = sorted(range(n_folds), key=lambda f: fold_sizes[f])
            for idx, s in enumerate(pool):
                f_idx = fold_order[idx % n_folds]
                fold_subjs[f_idx].append(s)
                fold_sizes[f_idx] += len(subj_fids[s])

    fold_sets = [set(fs) for fs in fold_subjs]
    for i in range(n_folds):
        for j in range(i + 1, n_folds):
            assert not (fold_sets[i] & fold_sets[j]), "Subject overlap between K-fold splits!"

    folds: list[list[int]] = []
    for fset in fold_sets:
        folds.append([fid for fid in sorted(fact_ids) if facts[fid]["subject"] in fset])
    return folds


def two_way_dyadic_bootstrap(
    pairs: list[tuple[int, int]],
    hits: list[int],
    facts: dict[int, dict],
    n_boot: int = 2000,
    seed: int = 0,
) -> dict:
    """Two-way dyadic / pigeonhole cluster bootstrap over `(subj_x, subj_y)`.

    - When donor and recipient subject sets overlap (same-pool swaps), resamples the
      union subject set `S = S_x ∪ S_y` with replacement (Owen 2007 / Cameron-Miller
      dyadic bootstrap) so pair `i` gets weight `w[sx_i] * w[sy_i]`, accounting for
      donor clustering, recipient clustering, AND `x_i = y_j` cross-classification.
    - When `S_x` and `S_y` are disjoint (e.g. dark-memory rescue), resamples `S_x`
      and `S_y` independently (two-way pigeonhole bootstrap).
    """
    n = len(pairs)
    if n == 0:
        return {"mean": 0.0, "ci95": [0.0, 0.0], "se": 0.0, "n_pairs": 0, "n_donor_subjects": 0, "n_recip_subjects": 0}
    h = np.asarray(hits, dtype=np.float64)
    sx = [facts[x]["subject"] for x, _ in pairs]
    sy = [facts[y]["subject"] for _, y in pairs]
    ux = sorted(set(sx))
    uy = sorted(set(sy))
    point = float(h.mean())

    rng = np.random.default_rng(seed)
    overlap = bool(set(ux) & set(uy))
    if overlap:
        u_all = sorted(set(ux) | set(uy))
        s2i = {s: i for i, s in enumerate(u_all)}
        ix = np.array([s2i[s] for s in sx], dtype=np.int64)
        iy = np.array([s2i[s] for s in sy], dtype=np.int64)
        m = len(u_all)
        draws = rng.integers(0, m, size=(n_boot, m))
        # Vectorized bincount per bootstrap replicate
        counts = np.zeros((n_boot, m), dtype=np.float64)
        np.add.at(counts, (np.arange(n_boot)[:, None], draws), 1.0)
        w = counts[:, ix] * counts[:, iy]
    else:
        x2i = {s: i for i, s in enumerate(ux)}
        y2i = {s: i for i, s in enumerate(uy)}
        ix = np.array([x2i[s] for s in sx], dtype=np.int64)
        iy = np.array([y2i[s] for s in sy], dtype=np.int64)
        mx, my = len(ux), len(uy)
        dx = rng.integers(0, mx, size=(n_boot, mx))
        dy = rng.integers(0, my, size=(n_boot, my))
        cx = np.zeros((n_boot, mx), dtype=np.float64)
        cy = np.zeros((n_boot, my), dtype=np.float64)
        np.add.at(cx, (np.arange(n_boot)[:, None], dx), 1.0)
        np.add.at(cy, (np.arange(n_boot)[:, None], dy), 1.0)
        w = cx[:, ix] * cy[:, iy]

    w_sum = w.sum(axis=1)
    valid = w_sum > 0
    if not np.any(valid):
        return {
            "mean": round(point, 4), "ci95": [round(point, 4), round(point, 4)], "se": 0.0,
            "n_pairs": n, "n_donor_subjects": len(ux), "n_recip_subjects": len(uy),
            "mode": "dyadic_union" if overlap else "pigeonhole_disjoint",
        }
    boot_means = (w[valid] @ h) / w_sum[valid]
    return {
        "mean": round(point, 4),
        "ci95": [round(float(np.percentile(boot_means, 2.5)), 4), round(float(np.percentile(boot_means, 97.5)), 4)],
        "se": round(float(boot_means.std(ddof=1)), 4),
        "n_pairs": n,
        "n_donor_subjects": len(ux),
        "n_recip_subjects": len(uy),
        "mode": "dyadic_union" if overlap else "pigeonhole_disjoint",
    }


def mcnemar_exact_p(hits_a: list[int], hits_b: list[int]) -> float:
    """Exact two-sided McNemar binomial test p-value on discordant pairs (no SciPy needed)."""
    b = sum(1 for a, bb in zip(hits_a, hits_b) if int(a) == 1 and int(bb) == 0)
    c = sum(1 for a, bb in zip(hits_a, hits_b) if int(a) == 0 and int(bb) == 1)
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Exact two-sided binomial tail P(Bin(n, 0.5) <= k) * 2
    denom = 2.0 ** n
    tail = sum(math.comb(n, i) for i in range(k + 1)) / denom
    return min(1.0, 2.0 * tail)


def paired_dyadic_bootstrap_diff(
    pairs: list[tuple[int, int]],
    hits_a: list[int],
    hits_b: list[int],
    facts: dict[int, dict],
    n_boot: int = 10000,
    seed: int = 0,
) -> tuple[dict, np.ndarray]:
    """Paired two-way dyadic bootstrap for `hits_a - hits_b`; returns summary + raw boot diffs."""
    n = len(pairs)
    if n == 0:
        return {"diff": 0.0, "ci95": [0.0, 0.0], "se": 0.0, "p_boot": 1.0, "p_mcnemar": 1.0, "n_pairs": 0}, np.zeros(1)
    d = np.asarray(hits_a, dtype=np.float64) - np.asarray(hits_b, dtype=np.float64)
    point = float(d.mean())
    sx = [facts[x]["subject"] for x, _ in pairs]
    sy = [facts[y]["subject"] for _, y in pairs]
    ux = sorted(set(sx))
    uy = sorted(set(sy))
    rng = np.random.default_rng(seed)
    overlap = bool(set(ux) & set(uy))
    if overlap:
        u_all = sorted(set(ux) | set(uy))
        s2i = {s: i for i, s in enumerate(u_all)}
        ix = np.array([s2i[s] for s in sx], dtype=np.int64)
        iy = np.array([s2i[s] for s in sy], dtype=np.int64)
        m = len(u_all)
        draws = rng.integers(0, m, size=(n_boot, m))
        counts = np.zeros((n_boot, m), dtype=np.float64)
        np.add.at(counts, (np.arange(n_boot)[:, None], draws), 1.0)
        w = counts[:, ix] * counts[:, iy]
    else:
        x2i = {s: i for i, s in enumerate(ux)}
        y2i = {s: i for i, s in enumerate(uy)}
        ix = np.array([x2i[s] for s in sx], dtype=np.int64)
        iy = np.array([y2i[s] for s in sy], dtype=np.int64)
        mx, my = len(ux), len(uy)
        dx = rng.integers(0, mx, size=(n_boot, mx))
        dy = rng.integers(0, my, size=(n_boot, my))
        cx = np.zeros((n_boot, mx), dtype=np.float64)
        cy = np.zeros((n_boot, my), dtype=np.float64)
        np.add.at(cx, (np.arange(n_boot)[:, None], dx), 1.0)
        np.add.at(cy, (np.arange(n_boot)[:, None], dy), 1.0)
        w = cx[:, ix] * cy[:, iy]

    w_sum = w.sum(axis=1)
    valid = w_sum > 0
    boot_diffs = (w[valid] @ d) / w_sum[valid]
    # Two-sided percentile bootstrap p-value
    p_pos = float((boot_diffs <= 0.0).mean())
    p_neg = float((boot_diffs >= 0.0).mean())
    p_boot = min(1.0, 2.0 * min(p_pos, p_neg))
    p_mc = mcnemar_exact_p(hits_a, hits_b)
    res = {
        "diff": round(point, 4),
        "ci95": [round(float(np.percentile(boot_diffs, 2.5)), 4), round(float(np.percentile(boot_diffs, 97.5)), 4)],
        "se": round(float(boot_diffs.std(ddof=1)), 4),
        "p_boot": round(p_boot, 5),
        "p_mcnemar": round(p_mc, 5),
        "n_pairs": n,
    }
    return res, boot_diffs


def apply_holm_bonferroni(
    contrast_summaries: dict[str, dict],
    boot_arrays: dict[str, np.ndarray],
    alpha: float = 0.05,
) -> dict[str, dict]:
    """Add Holm-Bonferroni adjusted p-values (both boot and McNemar) and simultaneous CIs."""
    keys = [k for k, v in contrast_summaries.items() if v is not None]
    m = len(keys)
    if m == 0:
        return contrast_summaries

    # Holm step-down on p_boot
    order_b = sorted(keys, key=lambda k: contrast_summaries[k]["p_boot"])
    running_max_b = 0.0
    holm_p_b: dict[str, float] = {}
    holm_alpha_b: dict[str, float] = {}
    for rank, k in enumerate(order_b):
        mult = m - rank
        adj = min(1.0, contrast_summaries[k]["p_boot"] * mult)
        running_max_b = max(running_max_b, adj)
        holm_p_b[k] = round(running_max_b, 5)
        holm_alpha_b[k] = alpha / mult

    # Holm step-down on p_mcnemar
    order_m = sorted(keys, key=lambda k: contrast_summaries[k]["p_mcnemar"])
    running_max_m = 0.0
    holm_p_m: dict[str, float] = {}
    for rank, k in enumerate(order_m):
        mult = m - rank
        adj = min(1.0, contrast_summaries[k]["p_mcnemar"] * mult)
        running_max_m = max(running_max_m, adj)
        holm_p_m[k] = round(running_max_m, 5)

    out = {}
    for k in keys:
        c = dict(contrast_summaries[k])
        c["p_boot_holm"] = holm_p_b[k]
        c["p_mcnemar_holm"] = holm_p_m[k]
        c["sig_holm_05"] = bool(holm_p_b[k] < alpha)
        arr = boot_arrays.get(k)
        if arr is not None and len(arr) > 10:
            a_j = holm_alpha_b[k]
            lo_q = 100.0 * (a_j / 2.0)
            hi_q = 100.0 * (1.0 - a_j / 2.0)
            c["ci_holm"] = [round(float(np.percentile(arr, lo_q)), 4), round(float(np.percentile(arr, hi_q)), 4)]
        out[k] = c
    return out


def relation_cluster_bootstrap(
    pairs: list[tuple[int, int]],
    hits: list[int],
    facts: dict[int, dict],
    n_boot: int = 2000,
    seed: int = 0,
) -> dict:
    """Cluster bootstrap resampling the G observed relations with replacement."""
    if not pairs:
        return {"n_relations": 0, "micro_ci95": [0.0, 0.0], "macro_ci95": [0.0, 0.0]}
    by_rel: dict[str, list[int]] = defaultdict(list)
    for (x, _), h in zip(pairs, hits):
        by_rel[facts[x]["relation"]].append(int(h))
    rels = sorted(by_rel.keys())
    g = len(rels)
    ns = np.array([len(by_rel[r]) for r in rels], dtype=np.float64)
    sums = np.array([sum(by_rel[r]) for r in rels], dtype=np.float64)
    accs = sums / np.maximum(ns, 1.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, g, size=(n_boot, g))
    micro_boot = sums[idx].sum(axis=1) / np.maximum(ns[idx].sum(axis=1), 1.0)
    macro_boot = accs[idx].mean(axis=1)
    return {
        "n_relations": g,
        "micro_ci95": [round(float(np.percentile(micro_boot, 2.5)), 4), round(float(np.percentile(micro_boot, 97.5)), 4)],
        "macro_ci95": [round(float(np.percentile(macro_boot, 2.5)), 4), round(float(np.percentile(macro_boot, 97.5)), 4)],
    }


def popqa_reweighted_and_manski(
    per_rel: dict[str, dict],
    popqa_totals: dict[str, int],
    n_boot: int = 2000,
    seed: int = 0,
) -> dict:
    """Compute PopQA-16 relation-reweighted accuracy + Manski bounds + stratified bootstrap CI."""
    tot_all = sum(popqa_totals.values())
    obs_rels = [r for r in sorted(popqa_totals) if r in per_rel and per_rel[r]["n"] > 0]
    miss_rels = [r for r in sorted(popqa_totals) if r not in obs_rels]
    tot_obs = sum(popqa_totals[r] for r in obs_rels)
    tot_miss = sum(popqa_totals[r] for r in miss_rels)

    obs_num = sum(per_rel[r]["acc"] * popqa_totals[r] for r in obs_rels)
    reweighted_obs = obs_num / max(tot_obs, 1)
    manski_lo = obs_num / max(tot_all, 1)
    manski_hi = (obs_num + tot_miss) / max(tot_all, 1)

    # Stratified binomial bootstrap CI for PopQA-reweighted observed accuracy
    rng = np.random.default_rng(seed)
    boot_vals = np.zeros(n_boot, dtype=np.float64)
    for r in obs_rels:
        nr = int(per_rel[r]["n"])
        pr = float(per_rel[r]["acc"])
        w_r = popqa_totals[r] / max(tot_obs, 1)
        boot_vals += w_r * (rng.binomial(nr, min(max(pr, 0.0), 1.0), size=n_boot) / nr)
    return {
        "n_observed_relations": len(obs_rels),
        "missing_relations": miss_rels,
        "missing_popqa_share": round(tot_miss / max(tot_all, 1), 4),
        "reweighted_observed": round(reweighted_obs, 4),
        "reweighted_ci95": [round(float(np.percentile(boot_vals, 2.5)), 4), round(float(np.percentile(boot_vals, 97.5)), 4)],
        "manski_bounds_16rel": [round(manski_lo, 4), round(manski_hi, 4)],
    }


def breakdown_by_relation_and_pop(
    pairs: list[tuple[int, int]],
    hits: list[int],
    facts: dict[int, dict],
) -> dict:
    by_rel: dict[str, list[int]] = defaultdict(list)
    pops = []
    for (x, _), h in zip(pairs, hits):
        by_rel[facts[x]["relation"]].append(int(h))
        pops.append((facts[x].get("s_pop") or 0, int(h)))
    per_rel = {r: {"acc": round(sum(v) / len(v), 4), "hits": sum(v), "n": len(v)} for r, v in sorted(by_rel.items())}
    macro = sum(v["acc"] for v in per_rel.values()) / max(len(per_rel), 1)
    inj_hits = [int(h) for (x, _), h in zip(pairs, hits) if facts[x]["relation"] not in CATEGORICAL_RELS]
    cat_hits = [int(h) for (x, _), h in zip(pairs, hits) if facts[x]["relation"] in CATEGORICAL_RELS]
    single_word = [int(h) for (x, _), h in zip(pairs, hits) if " " not in facts[x]["subject"].strip()]
    multi_word = [int(h) for (x, _), h in zip(pairs, hits) if " " in facts[x]["subject"].strip()]
    pops.sort(key=lambda t: t[0])
    q_accs = []
    if len(pops) >= 8:
        qsz = len(pops) // 4
        for q in range(4):
            sl = pops[q * qsz : (len(pops) if q == 3 else (q + 1) * qsz)]
            q_accs.append({"quartile": q + 1, "acc": round(sum(h for _, h in sl) / len(sl), 4), "n": len(sl)})
    return {
        "n_relations": len(per_rel),
        "macro_acc": round(macro, 4),
        "injective_acc": round(sum(inj_hits) / max(len(inj_hits), 1), 4),
        "injective_hits": sum(inj_hits),
        "injective_n": len(inj_hits),
        "categorical_acc": round(sum(cat_hits) / max(len(cat_hits), 1), 4),
        "categorical_hits": sum(cat_hits),
        "categorical_n": len(cat_hits),
        "single_word_subj_acc": round(sum(single_word) / max(len(single_word), 1), 4),
        "multi_word_subj_acc": round(sum(multi_word) / max(len(multi_word), 1), 4),
        "popularity_quartiles": q_accs,
        "per_relation": per_rel,
    }


def smooth_2d_grid(
    grid: dict[tuple[int, int], float],
    gA: list[int],
    gB: list[int],
    b_is_inkling: bool,
) -> dict[tuple[int, int], float]:
    """Regime-aware local 3x3 smoothing (used alongside raw top-K in Stage 2)."""
    def ink_regime(d: int) -> int:
        if d < 6: return 0
        if d < 18: return 1
        if d < 30: return 2
        if d < 42: return 3
        return 4

    idxA = {a: i for i, a in enumerate(gA)}
    idxB = {b: i for i, b in enumerate(gB)}
    smoothed = {}
    for (la, lb) in grid:
        ia, ib = idxA[la], idxB[lb]
        acc_w, tot_w = 0.0, 0.0
        for da in (-1, 0, 1):
            for db in (-1, 0, 1):
                ja, jb = ia + da, ib + db
                if 0 <= ja < len(gA) and 0 <= jb < len(gB):
                    na, nb = gA[ja], gB[jb]
                    if b_is_inkling and ink_regime(nb) != ink_regime(lb):
                        continue
                    if not b_is_inkling and ink_regime(na) != ink_regime(la):
                        continue
                    if (na, nb) in grid:
                        w = 4.0 if (da == 0 and db == 0) else (2.0 if (da == 0 or db == 0) else 1.0)
                        acc_w += w * grid[(na, nb)]
                        tot_w += w
        smoothed[(la, lb)] = acc_w / max(tot_w, 1.0)
    return smoothed


def compute_shared_outlier_mask(
    Z: torch.Tensor,
    outlier_ratio: float = 20.0,
    stream_standardize: int | None = None,
) -> torch.Tensor:
    """Compute boolean kept-coordinate mask on training tensor after optional stream RMS std."""
    Zf = Z.float()
    Zc = Zf - Zf.mean(0)
    if stream_standardize and stream_standardize > 1:
        w = Zc.shape[1] // stream_standardize
        rms = Zc.view(len(Zc), stream_standardize, w).pow(2).mean(dim=(0, 2)).sqrt().clamp_min(1e-6)
        Zc = Zc / rms.repeat_interleave(w)
    if not outlier_ratio or outlier_ratio <= 0:
        return torch.ones(Zc.shape[1], dtype=torch.bool, device=Zc.device)
    sd = Zc.std(0)
    return ~(sd > outlier_ratio * sd.median())


def map_meta_dict(m: dict | None) -> dict:
    """Extract clean JSON-serializable map diagnostics from any v3_engine map dict."""
    if m is None:
        return {}
    keys = (
        "map_type", "pca_k", "effective_rank", "s", "scale_mode",
        "n_outA", "n_outB", "fill", "stream_std_A", "stream_std_B",
        "best_alpha", "cv_mse_by_alpha", "sv_p10_p90_ratio", "sv_1_over_20_ratio",
        "effective_cond", "condition_number", "stable_rank",
        "sv_top10", "sv_top20",
    )
    out = {}
    for k in keys:
        if k in m and m[k] is not None:
            val = m[k]
            if isinstance(val, torch.Tensor):
                val = val.detach().cpu().tolist()
            elif isinstance(val, float):
                val = round(val, 6)
            out[k] = val
    return out


def _load_recall_full(slug: str) -> dict[int, dict]:
    p = DATA / "recall" / f"{slug}.jsonl"
    out = {}
    for line in p.open():
        if line.strip():
            r = json.loads(line)
            out[int(r["id"])] = {"correct": bool(r["correct"]), "gen": str(r.get("gen", ""))}
    return out


def _make_cross_prompts(x_ids: list[int], facts: dict[int, dict], neutral: bool) -> list[dict]:
    prompts = []
    seen = set()
    for x in x_ids:
        if x in seen:
            continue
        seen.add(x)
        fx = facts[x]
        if neutral:
            # Deterministic hash independent of relation
            tmpl = NEUTRAL_CROSS_TEMPLATES[int(x) % len(NEUTRAL_CROSS_TEMPLATES)]
        else:
            tmpl = TYPED_CROSS_TEMPLATES[fx["relation"]]
        st = tmpl.index("{s}")
        prompts.append({
            "id": x,
            "relation": fx["relation"],
            "subject": fx["subject"],
            "answer": fx["answer"],
            "answers": fx["answers"],
            "prompt": tmpl.format(s=fx["subject"]),
            "subj_span": [st, st + len(fx["subject"])],
        })
    return prompts


# ==============================================================================
# Stage 1: --stage split
# ==============================================================================

def stage_split(seed: int = 0) -> dict:
    facts = by_id()
    rec_q = _load_recall_full(QWEN4_SLUG)
    rec_i = _load_recall_full(INKLING_SLUG)
    all_ids = sorted(facts.keys())

    both = [fid for fid in all_ids if rec_q.get(fid, {}).get("correct") and rec_i.get(fid, {}).get("correct")]
    split_ids, subj_split = build_stratified_subject_split(both, facts, seed=seed)

    # Without-replacement within-relation derangements (matched distribution across val & test!)
    val_pairs = make_derangement_pairs(split_ids["val"], facts, seed=10)
    test_pairs = make_derangement_pairs(split_ids["test"], facts, seed=20)

    # Verify ALL 16 PopQA relations have >=2 test pairs and zero duplicate recipients
    te_rel_counts = Counter(facts[x]["relation"] for x, _ in test_pairs)
    all_popqa_rels = set(facts[fid]["relation"] for fid in all_ids)
    missing_te_rels = sorted(all_popqa_rels - set(te_rel_counts.keys()))
    assert not missing_te_rels, f"Missing test relations: {missing_te_rels}"
    for r in all_popqa_rels:
        assert te_rel_counts[r] >= 2, f"Relation {r} has only {te_rel_counts[r]} test pairs (<2)!"
    assert len({x for x, _ in test_pairs}) == len(test_pairs), "Duplicate donor x in test_pairs!"
    assert len({y for _, y in test_pairs}) == len(test_pairs), "Duplicate recipient y in test_pairs!"
    assert len({y for _, y in val_pairs}) == len(val_pairs), "Duplicate recipient y in val_pairs!"

    # 5-fold relation-stratified subject-disjoint cross-fitting splits across all `both`
    cv5_folds = build_stratified_kfold_subjects(both, facts, n_folds=5, seed=seed + 50)
    cv5_test_pairs = [make_derangement_pairs(fld, facts, seed=100 + f) for f, fld in enumerate(cv5_folds)]

    # Strictly disjoint dark-memory pools: donors disjoint from train ∪ val ∪ test joint subjects,
    # paired ONLY against `test`-split recipients with minimal recipient multiplicity!
    joint_subjs = {facts[fid]["subject"] for fid in both}
    q_only = [
        fid for fid in all_ids
        if rec_q.get(fid, {}).get("correct")
        and not rec_i.get(fid, {}).get("correct")
        and facts[fid]["subject"] not in joint_subjs
    ]
    i_only = [
        fid for fid in all_ids
        if rec_i.get(fid, {}).get("correct")
        and not rec_q.get(fid, {}).get("correct")
        and facts[fid]["subject"] not in joint_subjs
    ]
    dark_q_to_i = make_minimal_repeat_bipartite_pairs(q_only, split_ids["test"], facts, max_pairs=300, seed=30)
    dark_i_to_q = make_minimal_repeat_bipartite_pairs(i_only, split_ids["test"], facts, max_pairs=300, seed=31)

    # Assert strict disjointness of dark donors and test-only recipients
    te_id_set = set(split_ids["test"])
    for dk_pairs in (dark_q_to_i, dark_i_to_q):
        assert all(facts[x]["subject"] not in joint_subjs for x, _ in dk_pairs), "Dark donor overlaps joint subjects!"
        assert all(y in te_id_set for _, y in dk_pairs), "Dark recipient outside split['test']!"

    # Type-neutral AND typed cross-relation prompts for all test donors
    te_x_ids = [x for x, _ in test_pairs]
    neutral_cross_prompts = _make_cross_prompts(te_x_ids, facts, neutral=True)
    typed_cross_prompts = _make_cross_prompts(te_x_ids, facts, neutral=False)

    needed_ids = sorted(set(
        both
        + [x for x, _ in dark_q_to_i] + [y for _, y in dark_q_to_i]
        + [x for x, _ in dark_i_to_q] + [y for _, y in dark_i_to_q]
    ))

    popqa_totals = dict(Counter(facts[fid]["relation"] for fid in all_ids).most_common())
    out = {
        "meta": {
            "scope": "strict_two_model_qwen4_inkling",
            "qwen4_recalled": sum(1 for v in rec_q.values() if v["correct"]),
            "inkling_recalled": sum(1 for v in rec_i.values() if v["correct"]),
            "both_recalled": len(both),
            "n_subjects_both": len(joint_subjs),
            "n_train": len(split_ids["train"]),
            "n_val": len(split_ids["val"]),
            "n_test": len(split_ids["test"]),
            "n_val_pairs": len(val_pairs),
            "n_test_pairs": len(test_pairs),
            "n_test_relations": len(te_rel_counts),
            "test_relation_counts": dict(sorted(te_rel_counts.items(), key=lambda kv: -kv[1])),
            "val_relation_counts": dict(sorted(Counter(facts[x]["relation"] for x, _ in val_pairs).items(), key=lambda kv: -kv[1])),
            "cv5_fold_pair_counts": [len(p) for p in cv5_test_pairs],
            "cv5_total_pairs": sum(len(p) for p in cv5_test_pairs),
            "n_dark_q_to_i": len(dark_q_to_i),
            "n_dark_i_to_q": len(dark_i_to_q),
            "dark_q2i_unique_y": len({y for _, y in dark_q_to_i}),
            "dark_i2q_unique_y": len({y for _, y in dark_i_to_q}),
            "n_needed_key_ids": len(needed_ids),
            "relations_both": dict(Counter(facts[i]["relation"] for i in both).most_common()),
            "popqa_totals": popqa_totals,
        },
        "train": split_ids["train"],
        "val": split_ids["val"],
        "test": split_ids["test"],
        "val_pairs": val_pairs,
        "test_pairs": test_pairs,
        "cv5_folds": cv5_folds,
        "cv5_test_pairs": cv5_test_pairs,
        "dark_q_to_i": dark_q_to_i,
        "dark_i_to_q": dark_i_to_q,
        "neutral_cross_prompts": neutral_cross_prompts,
        "typed_cross_prompts": typed_cross_prompts,
        "needed_ids": needed_ids,
    }
    sp_path = DATA / "splits" / "v3_two_model.json"
    sp_path.parent.mkdir(parents=True, exist_ok=True)
    sp_path.write_text(json.dumps(out, indent=2))
    print(f"Saved v3 split -> {sp_path}\n{json.dumps(out['meta'], indent=2)}", flush=True)
    return out


# ==============================================================================
# Stage 2: --stage extract
# ==============================================================================

def _resolve_model(model_arg: str) -> tuple[str, str]:
    m = model_arg.strip().lower()
    if m in ("qwen4", "qwen", QWEN4_ID.lower(), QWEN4_SLUG.lower()):
        return QWEN4_ID, QWEN4_SLUG
    if m in ("inkling", "inkling2", INKLING_ID.lower(), INKLING_SLUG.lower()):
        return INKLING_ID, INKLING_SLUG
    return model_arg, model_arg.split("/")[-1]


def stage_extract(model_arg: str, batch_size: int = 32) -> dict:
    model_id, slug = _resolve_model(model_arg)
    facts = by_id()
    split = json.loads((DATA / "splits" / "v3_two_model.json").read_text())

    print(f"=== [v3 extract] Loading {model_id} ===", flush=True)
    t0 = time.time()
    lm = V3LM(model_id, prompt_mode="chat_prefill").load()

    # 1) Own-key identity verification (assert 4/4 on true identity hooks!)
    test4 = [facts[fid] for fid in sorted(facts) if facts[fid]["relation"] == "capital"][:4]
    id_report = lm.verify_own_key_identity(test4)
    print(f"Own-key identity report ({slug}): {json.dumps(id_report, indent=2)}", flush=True)
    # Enforce hard assertion on identity verification
    if isinstance(id_report, dict):
        if "all_true_identity_passed" in id_report:
            assert id_report["all_true_identity_passed"], f"Own-key identity check FAILED on {slug}: {id_report}"
        elif "all_passed" in id_report:
            assert id_report["all_passed"], f"Own-key identity check FAILED on {slug}: {id_report}"
        elif "passed" in id_report:
            assert id_report["passed"], f"Own-key identity check FAILED on {slug}: {id_report}"
        else:
            for k, v in id_report.items():
                if isinstance(v, dict) and "exact_count" in v:
                    assert v["exact_count"] == len(test4), f"Identity check {k} failed: {v}"

    # 2) Full 40-layer FP8 audit on Qwen4
    fp8_report = None
    if lm.family == "qwen4":
        fp8_report = lm.audit_fp8_all_layers()
        print(f"Qwen4 40-layer FP8 audit: {json.dumps(fp8_report, indent=2)[:1500]}", flush=True)
        anomalies = fp8_report.get("anomalies", []) if isinstance(fp8_report, dict) else []
        assert len(anomalies) == 0, f"FP8 audit detected anomalies: {anomalies}"

    # 3) Direct-QA zero-shot + cloze-abstention audit on 300 dark items where THIS model is recipient
    dark_pairs = [tuple(p) for p in (split["dark_i_to_q"] if lm.family == "qwen4" else split["dark_q_to_i"])]
    dark_x_ids = [x for x, _ in dark_pairs]
    dark_x_facts = [facts[x] for x in dark_x_ids]
    rec_map = _load_recall_full(slug)
    print(f"Running Direct-QA (`mode=natural_qa`) zero-shot audit on {len(dark_x_facts)} dark recipient items...", flush=True)
    qa_gens = lm.generate_patched(
        dark_x_facts, patch_vecs=None, depth=None,
        patch_mode="hyper" if lm.family == "qwen4" else "hs_and_bs",
        mode="natural_qa", max_new_tokens=16, batch_size=batch_size,
    )
    dark_audit: dict[str, dict] = {}
    n_qa_rec, n_cloze_abs, n_true_unk = 0, 0, 0
    for fid, fx, g_qa in zip(dark_x_ids, dark_x_facts, qa_gens):
        sc_qa = is_correct_clean(g_qa, fx["answers"])
        g_cloze = rec_map.get(fid, {}).get("gen", "")
        sc_cl = is_correct_clean(g_cloze, fx["answers"])
        qa_rec = bool(sc_qa["relaxed"])
        cl_abs = bool(sc_cl["is_abstention"])
        n_qa_rec += int(qa_rec)
        n_cloze_abs += int(cl_abs)
        n_true_unk += int((not qa_rec) and (not cl_abs))
        dark_audit[str(fid)] = {
            "relation": fx["relation"],
            "subject": fx["subject"],
            "answer": fx["answer"],
            "cloze_gen": g_cloze.strip()[:60],
            "cloze_was_abstention": cl_abs,
            "cloze_relaxed_clean": bool(sc_cl["relaxed"]),
            "direct_qa_gen": g_qa.strip()[:60],
            "direct_qa_recalled": qa_rec,
            "direct_qa_strict": bool(sc_qa["strict_noretract"]),
            "direct_qa_abstention": bool(sc_qa["is_abstention"]),
        }
    print(
        f"  Dark recipient audit ({slug}, N={len(dark_x_ids)}): "
        f"direct_qa_recalled={n_qa_rec}/{len(dark_x_ids)} ({n_qa_rec/max(len(dark_x_ids),1):.1%}), "
        f"cloze_was_abstention={n_cloze_abs}/{len(dark_x_ids)} ({n_cloze_abs/max(len(dark_x_ids),1):.1%}), "
        f"true_zeroshot_unknown={n_true_unk}/{len(dark_x_ids)} ({n_true_unk/max(len(dark_x_ids),1):.1%})",
        flush=True,
    )

    # 4) Extract all 4 key bundles (`main`, `neutral_cross`, `typed_cross`, `natural_qa`)
    needed_ids = split["needed_ids"]
    qa_ids = sorted(set(split["train"] + split["val"] + split["test"]))
    print(f"Capturing main keys ({len(needed_ids)} facts)...", flush=True)
    cap_main = lm.capture_v3_keys([facts[i] for i in needed_ids], batch_size=batch_size, mode="chat_prefill")
    print(f"Capturing neutral_cross keys ({len(split['neutral_cross_prompts'])} facts)...", flush=True)
    cap_ncross = lm.capture_v3_keys(split["neutral_cross_prompts"], batch_size=batch_size, mode="chat_prefill")
    print(f"Capturing typed_cross keys ({len(split['typed_cross_prompts'])} facts)...", flush=True)
    cap_tcross = lm.capture_v3_keys(split["typed_cross_prompts"], batch_size=batch_size, mode="chat_prefill")
    print(f"Capturing natural_qa keys ({len(qa_ids)} facts)...", flush=True)
    cap_qa = lm.capture_v3_keys([facts[i] for i in qa_ids], batch_size=batch_size, mode="natural_qa")

    key_path = DATA / "keys" / f"v3_{slug}.pt"
    key_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model_id,
        "slug": slug,
        "ids": needed_ids,
        "cross_ids": [f["id"] for f in split["neutral_cross_prompts"]],
        "qa_ids": qa_ids,
        "main": cap_main,
        "neutral_cross": cap_ncross,
        "typed_cross": cap_tcross,
        "natural_qa": cap_qa,
    }
    torch.save(payload, key_path)

    report = {
        "model": model_id,
        "slug": slug,
        "elapsed_sec": round(time.time() - t0, 1),
        "key_file_GB": round(key_path.stat().st_size / 1e9, 3),
        "own_key_identity": id_report,
        "fp8_audit_all_layers": fp8_report,
        "dark_recipient_summary": {
            "n": len(dark_x_ids),
            "direct_qa_recalled": n_qa_rec,
            "direct_qa_recalled_rate": round(n_qa_rec / max(len(dark_x_ids), 1), 4),
            "cloze_was_abstention": n_cloze_abs,
            "cloze_was_abstention_rate": round(n_cloze_abs / max(len(dark_x_ids), 1), 4),
            "true_zeroshot_unknown": n_true_unk,
            "true_zeroshot_unknown_rate": round(n_true_unk / max(len(dark_x_ids), 1), 4),
        },
        "dark_recipient_audit": dark_audit,
    }
    RESULTS.mkdir(exist_ok=True)
    rep_path = RESULTS / f"v3_extract_{slug}.json"
    rep_path.write_text(json.dumps(report, indent=2))
    print(f"Saved keys -> {key_path} ({report['key_file_GB']} GB) & audit -> {rep_path}", flush=True)
    return report


# ==============================================================================
# Stage 3: --stage offline
# ==============================================================================

def _residualized_within_relation_cosine(
    A: torch.Tensor,
    B: torch.Tensor,
    relations: list[str],
) -> float:
    """Mean cosine similarity after subtracting per-relation means (removing coarse cluster alignment)."""
    by_rel: dict[str, list[int]] = defaultdict(list)
    for idx, r in enumerate(relations):
        by_rel[r].append(idx)
    cos_vals = []
    for r, idxs in by_rel.items():
        if len(idxs) < 2:
            continue
        ai = A[idxs]
        bi = B[idxs]
        ac = ai - ai.mean(0, keepdim=True)
        bc = bi - bi.mean(0, keepdim=True)
        # Filter near-zero norms
        na = ac.norm(dim=-1)
        nb = bc.norm(dim=-1)
        mask = (na > 1e-6) & (nb > 1e-6)
        if mask.any():
            c = F.cosine_similarity(ac[mask], bc[mask], dim=-1)
            cos_vals.extend(c.tolist())
    return float(np.mean(cos_vals)) if cos_vals else 0.0


def _load_writeable_layers_from_xray() -> tuple[list[int], list[int]]:
    """Return recipient depths with self_swap >= 0.25 from Phase 2-3 X-rays (or defaults)."""
    # Recorded v2 self-swap threshold sets for the v3 offline geometry analysis.
    ink_ok = [4, 5, 6, 10, 11, 12, 18, 22, 23, 24]
    q4_ok = [2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15, 16, 18, 19]
    p_ink = RESULTS / f"v2_phase23_{INKLING_SLUG}.json"
    if p_ink.exists():
        d = json.loads(p_ink.read_text())
        curve = d.get("self_swap_xray", {}).get("full_state", [])
        cand = [int(pt["depth"]) for pt in curve if pt.get("acc", 0.0) >= 0.25]
        if cand:
            ink_ok = sorted(set(cand))
    p_q4 = RESULTS / f"v2_phase23_{QWEN4_SLUG}.json"
    if p_q4.exists():
        d = json.loads(p_q4.read_text())
        curve = d.get("self_swap_xray", {}).get("hyper", [])
        cand = [int(pt["layer"]) for pt in curve if pt.get("acc", 0.0) >= 0.25]
        if cand:
            q4_ok = sorted(set(cand))
    return q4_ok, ink_ok


def stage_offline() -> dict:
    print("=== [v3 offline] Layer-0 vs 40x48 mKNN, Writeability-Constrained mKNN, 5-Seed Split-Half ===", flush=True)
    t0 = time.time()
    facts = by_id()
    split = json.loads((DATA / "splits" / "v3_two_model.json").read_text())
    q_data = torch.load(DATA / "keys" / f"v3_{QWEN4_SLUG}.pt", weights_only=True)
    i_data = torch.load(DATA / "keys" / f"v3_{INKLING_SLUG}.pt", weights_only=True)

    q_row = {fid: r for r, fid in enumerate(q_data["ids"])}
    i_row = {fid: r for r, fid in enumerate(i_data["ids"])}
    tr_ids = split["train"]
    va_ids = split["val"]
    va_rels = [facts[fid]["relation"] for fid in va_ids]

    q_idx_va = [q_row[i] for i in va_ids]
    i_idx_va = [i_row[i] for i in va_ids]
    q_idx_tr = [q_row[i] for i in tr_ids]
    i_idx_tr = [i_row[i] for i in tr_ids]

    q_read_va = q_data["main"]["read"][q_idx_va].float()      # [Nv, 40, 2048]
    q_hyp_va = q_data["main"]["hyper"][q_idx_va].float()      # [Nv, 40, 8192]
    q_l0_va = q_data["main"]["embed_l0"][q_idx_va].float()    # [Nv, 2048]
    i_read_va = i_data["main"]["read"][i_idx_va].float()      # [Nv, 48, 2304]
    i_st_va = i_data["main"]["state"][i_idx_va].float()       # [Nv, 48, 2304]
    i_l0_va = i_data["main"]["embed_l0"][i_idx_va].float()    # [Nv, 2304]

    # 1) Layer-0 vs Full 40x48 mKNN(k=10)
    mknn_embed_l0 = mknn_overlap(q_l0_va, i_l0_va, k=10)
    mknn_read = np.zeros((40, 48), dtype=np.float32)
    mknn_hyper = np.zeros((40, 48), dtype=np.float32)
    for la in range(40):
        for lb in range(48):
            mknn_read[la, lb] = mknn_overlap(q_read_va[:, la], i_read_va[:, lb], k=10)
            mknn_hyper[la, lb] = mknn_overlap(q_hyp_va[:, la], i_st_va[:, lb], k=10)

    br_all = np.unravel_index(int(mknn_read.argmax()), mknn_read.shape)
    sub_r = mknn_read[1:, 1:]
    br_nz = np.unravel_index(int(sub_r.argmax()), sub_r.shape)
    best_read_nz = (int(br_nz[0] + 1), int(br_nz[1] + 1))
    bh_all = np.unravel_index(int(mknn_hyper.argmax()), mknn_hyper.shape)

    # Writeability-constrained mKNN (recipient self_swap >= 0.25)
    q4_writeable, ink_writeable = _load_writeable_layers_from_xray()
    best_w_q2i = max(
        ((la, lb, float(mknn_read[la, lb])) for la in range(1, 40) for lb in ink_writeable),
        key=lambda t: t[2],
    )
    best_w_i2q = max(
        ((lb, la, float(mknn_read[la, lb])) for la in q4_writeable for lb in range(1, 48)),
        key=lambda t: t[2],
    )

    # 2) 5 Random Relation-Stratified Split-Halves on Locked Layers & Matched Carriers
    q_read_tr = q_data["main"]["read"][q_idx_tr].float()
    q_hyp_tr = q_data["main"]["hyper"][q_idx_tr].float()
    i_read_tr = i_data["main"]["read"][i_idx_tr].float()
    i_st_tr = i_data["main"]["state"][i_idx_tr].float()

    tr_pos = {fid: idx for idx, fid in enumerate(tr_ids)}
    pair_specs = [
        ("Q_L6_read__I_d12_state", q_read_tr[:, 6], i_st_tr[:, 12], q_read_va[:, 6], i_st_va[:, 12], None, None),
        ("Q_L6_read__I_d12_read", q_read_tr[:, 6], i_read_tr[:, 12], q_read_va[:, 6], i_read_va[:, 12], None, None),
        ("Q_L13_hyper__I_d36_read", q_hyp_tr[:, 13], i_read_tr[:, 36], q_hyp_va[:, 13], i_read_va[:, 36], 4, None),
        ("Q_L13_hyper__I_d42_read", q_hyp_tr[:, 13], i_read_tr[:, 42], q_hyp_va[:, 13], i_read_va[:, 42], 4, None),
    ]

    split_half_results = []
    for pname, ZA_tr_all, ZB_tr_all, ZA_va_all, ZB_va_all, stdA, stdB in pair_specs:
        # Shared outlier masks fitted once on full train so R1 @ R2 coordinates align strictly
        fixed_kA = compute_shared_outlier_mask(ZA_tr_all, outlier_ratio=20.0, stream_standardize=stdA)
        fixed_kB = compute_shared_outlier_mask(ZB_tr_all, outlier_ratio=20.0, stream_standardize=stdB)
        vq_c = ZA_va_all - ZA_va_all.mean(0)

        for k in (64, 128, 256):
            rt_pooled_list, rt_resid_list, shuf_list, tr_list = [], [], [], []
            fold_ns = []
            for seed in range(5):
                halves = build_stratified_kfold_subjects(tr_ids, facts, n_folds=2, seed=200 + seed)
                f1_ids, f2_ids = halves[0], halves[1]
                f1_idx = [tr_pos[fid] for fid in f1_ids]
                f2_idx = [tr_pos[fid] for fid in f2_ids]
                assert k < min(len(f1_idx), len(f2_idx)) - 1, f"pca_k={k} exceeds fold size ({len(f1_idx)}, {len(f2_idx)})!"
                fold_ns.append([len(f1_idx), len(f2_idx)])

                f1_subjs = [facts[fid]["subject"] for fid in f1_ids]
                f2_subjs = [facts[fid]["subject"] for fid in f2_ids]

                m_q2i = fit_procrustes_v3(
                    ZA_tr_all[f1_idx], ZB_tr_all[f1_idx],
                    pca_k=k, outlier_ratio=20.0, fill="mean",
                    stream_standardize_A=stdA, stream_standardize_B=stdB,
                    subject_groups=f1_subjs, n_cv_folds=5,
                    fixed_kA=fixed_kA, fixed_kB=fixed_kB,
                )
                m_i2q = fit_procrustes_v3(
                    ZB_tr_all[f2_idx], ZA_tr_all[f2_idx],
                    pca_k=k, outlier_ratio=20.0, fill="mean",
                    stream_standardize_A=stdB, stream_standardize_B=stdA,
                    subject_groups=f2_subjs, n_cv_folds=5,
                    fixed_kA=fixed_kB, fixed_kB=fixed_kA,
                )
                z_b_hat = apply_map_v3(m_q2i, ZA_va_all)
                z_a_rt = apply_map_v3(m_i2q, z_b_hat)
                rt_c = z_a_rt - z_a_rt.mean(0)
                rt_pooled_list.append(float(F.cosine_similarity(vq_c, rt_c, dim=-1).mean().item()))
                rt_resid_list.append(_residualized_within_relation_cosine(ZA_va_all, z_a_rt, va_rels))

                perm = torch.randperm(len(f2_idx), generator=torch.Generator().manual_seed(seed))
                m_i2q_shuf = fit_procrustes_v3(
                    ZB_tr_all[f2_idx], ZA_tr_all[f2_idx][perm],
                    pca_k=k, outlier_ratio=20.0, fill="mean",
                    stream_standardize_A=stdB, stream_standardize_B=stdA,
                    subject_groups=f2_subjs, n_cv_folds=5,
                    fixed_kA=fixed_kB, fixed_kB=fixed_kA,
                )
                z_a_shuf = apply_map_v3(m_i2q_shuf, z_b_hat)
                shuf_list.append(float(F.cosine_similarity(vq_c, z_a_shuf - z_a_shuf.mean(0), dim=-1).mean().item()))

                # Exact coordinate-aligned normalized trace R1 @ R2 / k
                R1, R2 = m_q2i["R"].float(), m_i2q["R"].float()
                assert R1.shape[1] == R2.shape[0] and R1.shape[0] == R2.shape[1], f"Shape mismatch {R1.shape} vs {R2.shape}"
                tr_list.append(float(torch.trace(R1 @ R2).item() / k))

            split_half_results.append({
                "pair": pname,
                "pca_k": k,
                "n_seeds": 5,
                "fold_sizes": fold_ns,
                "n_outA_shared": int((~fixed_kA).sum().item()),
                "n_outB_shared": int((~fixed_kB).sum().item()),
                "roundtrip_pooled_cos_mean": round(float(np.mean(rt_pooled_list)), 4),
                "roundtrip_pooled_cos_sd": round(float(np.std(rt_pooled_list, ddof=1)), 4),
                "roundtrip_within_rel_resid_cos_mean": round(float(np.mean(rt_resid_list)), 4),
                "roundtrip_within_rel_resid_cos_sd": round(float(np.std(rt_resid_list, ddof=1)), 4),
                "shuffled_null_cos_mean": round(float(np.mean(shuf_list)), 4),
                "shuffled_null_cos_sd": round(float(np.std(shuf_list, ddof=1)), 4),
                "normalized_trace_R1_R2_mean": round(float(np.mean(tr_list)), 4),
                "normalized_trace_R1_R2_sd": round(float(np.std(tr_list, ddof=1)), 4),
            })

    out = {
        "sec": round(time.time() - t0, 1),
        "mknn_embed_l0": round(float(mknn_embed_l0), 4),
        "mknn_read_argmax_all": [int(br_all[0]), int(br_all[1]), round(float(mknn_read[br_all]), 4)],
        "mknn_read_argmax_nonzero": [best_read_nz[0], best_read_nz[1], round(float(mknn_read[best_read_nz]), 4)],
        "mknn_hyper_argmax_all": [int(bh_all[0]), int(bh_all[1]), round(float(mknn_hyper[bh_all]), 4)],
        "writeable_layers": {"qwen4_ge25": q4_writeable, "inkling_ge25": ink_writeable},
        "mknn_writeable_q2i": [int(best_w_q2i[0]), int(best_w_q2i[1]), round(best_w_q2i[2], 4)],
        "mknn_writeable_i2q": [int(best_w_i2q[0]), int(best_w_i2q[1]), round(best_w_i2q[2], 4)],
        "mknn_read_grid": np.round(mknn_read, 4).tolist(),
        "mknn_hyper_grid": np.round(mknn_hyper, 4).tolist(),
        "split_half_5seed_consistency": split_half_results,
    }
    RESULTS.mkdir(exist_ok=True)
    out_p = RESULTS / "v3_offline_geometry.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"Saved v3 offline geometry -> {out_p} ({out['sec']}s), embed_l0 mKNN={out['mknn_embed_l0']}, peak={out['mknn_read_argmax_nonzero']}", flush=True)
    return out


# ==============================================================================
# Stage 4: --stage eval
# ==============================================================================

def _knn5_subcluster_centroids(
    ZA_tr: torch.Tensor,
    ZA_te: torch.Tensor,
    tr_subjs: list[str],
    te_subjs: list[str],
    k: int = 5,
) -> torch.Tensor:
    """For each test donor, return the mean of its top-k cosine-nearest disjoint-subject train keys."""
    mu = ZA_tr.float().mean(0, keepdim=True)
    tr_n = F.normalize(ZA_tr.float() - mu, dim=-1)
    te_n = F.normalize(ZA_te.float() - mu, dim=-1)
    sim = te_n @ tr_n.T  # [N_te, N_tr]
    out = []
    for i, s_te in enumerate(te_subjs):
        row = sim[i].clone()
        for j, s_tr in enumerate(tr_subjs):
            if s_tr == s_te:
                row[j] = -2.0
        top_idx = row.topk(min(k, len(tr_subjs))).indices
        out.append(ZA_tr[top_idx].float().mean(0))
    return torch.stack(out, dim=0)


def _strip_think_tags_only(gen: str) -> str:
    """Remove `<think>` / `<|content_thought|>` tags while keeping trace text to detect mentions inside reasoning."""
    return re.sub(r"</?think>|<\|content_thought\|>|<\|content_text\|>", " ", gen or "").strip()


def stage_eval(direction: str, batch_size: int = 64) -> dict:
    assert direction in ("q2i", "i2q")
    t_start = time.time()
    facts = by_id()
    split = json.loads((DATA / "splits" / "v3_two_model.json").read_text())
    q_data = torch.load(DATA / "keys" / f"v3_{QWEN4_SLUG}.pt", weights_only=True)
    i_data = torch.load(DATA / "keys" / f"v3_{INKLING_SLUG}.pt", weights_only=True)

    q_row = {fid: r for r, fid in enumerate(q_data["ids"])}
    i_row = {fid: r for r, fid in enumerate(i_data["ids"])}
    q_crow = {fid: r for r, fid in enumerate(q_data["cross_ids"])}
    i_crow = {fid: r for r, fid in enumerate(i_data["cross_ids"])}
    q_qrow = {fid: r for r, fid in enumerate(q_data["qa_ids"])}
    i_qrow = {fid: r for r, fid in enumerate(i_data["qa_ids"])}

    tr_ids = split["train"]
    tr_subjs = [facts[i]["subject"] for i in tr_ids]
    val_pairs = [tuple(p) for p in split["val_pairs"]]
    test_pairs = [tuple(p) for p in split["test_pairs"]]

    if direction == "q2i":
        rec_id, rec_slug = INKLING_ID, INKLING_SLUG
        b_is_inkling = True
        KA_B, KB_B = q_data["main"]["read"], i_data["main"]["state"]
        KA_A, KB_A = q_data["main"]["hyper"], i_data["main"]["state"]
        KA_l0 = q_data["main"]["embed_l0"]
        KA_ncross_B, KA_ncross_A = q_data["neutral_cross"]["read"], q_data["neutral_cross"]["hyper"]
        KA_tcross_B, KA_tcross_A = q_data["typed_cross"]["read"], q_data["typed_cross"]["hyper"]
        KA_qa_B, KB_qa_B = q_data["natural_qa"]["read"], i_data["natural_qa"]["state"]
        KA_qa_A, KB_qa_A = q_data["natural_qa"]["hyper"], i_data["natural_qa"]["state"]
        rowA, rowB, crowA, qrowA, qrowB = q_row, i_row, q_crow, q_qrow, i_qrow
        gA, gB = list(QWEN4_SWEEP_LAYERS), list(INKLING_SWEEP_DEPTHS)
        stream_scales_by_lb = None
    else:
        rec_id, rec_slug = QWEN4_ID, QWEN4_SLUG
        b_is_inkling = False
        KA_B, KB_B = i_data["main"]["read"], q_data["main"]["read"]
        KA_A, KB_A = i_data["main"]["read"], q_data["main"]["hyper"]
        KA_l0 = i_data["main"]["embed_l0"]
        KA_ncross_B = KA_ncross_A = i_data["neutral_cross"]["read"]
        KA_tcross_B = KA_tcross_A = i_data["typed_cross"]["read"]
        KA_qa_B, KB_qa_B = i_data["natural_qa"]["read"], q_data["natural_qa"]["read"]
        KA_qa_A, KB_qa_A = i_data["natural_qa"]["read"], q_data["natural_qa"]["hyper"]
        rowA, rowB, crowA, qrowA, qrowB = i_row, q_row, i_crow, i_qrow, q_qrow
        gA, gB = list(INKLING_SWEEP_DEPTHS), list(QWEN4_SWEEP_LAYERS)
        q_hy_tr = q_data["main"]["hyper"][[q_row[i] for i in tr_ids]].float()
        q_rd_tr = q_data["main"]["read"][[q_row[i] for i in tr_ids]].float()
        stream_scales_by_lb = {}
        for lb in range(40):
            s_rms = q_hy_tr[:, lb].view(len(tr_ids), 4, 2048).pow(2).mean(dim=(0, 2)).sqrt()
            r_rms = q_rd_tr[:, lb].pow(2).mean().sqrt().clamp_min(1e-6)
            stream_scales_by_lb[lb] = s_rms / r_rms

    def get_K(T: torch.Tensor, rmap: dict[int, int], ids: list[int], d: int | None = None) -> torch.Tensor:
        idx = [rmap[i] for i in ids]
        return (T[idx, d] if d is not None else T[idx]).float()

    print(f"\n=== [v3 {direction.upper()}] Loading Recipient {rec_id} ===", flush=True)
    rec = V3LM(rec_id, prompt_mode="chat_prefill").load()

    val_x_ids = [x for x, _ in val_pairs]
    val_x_facts = [facts[x] for x, _ in val_pairs]
    val_y_facts = [facts[y] for _, y in val_pairs]

    # ------------------------------------------------------------------ Stage 1: Focused 2D Prefix Sweep (Train-CV s ONLY!)
    print(f"=== [v3 {direction.upper()}] Stage 1: Focused 2D Sweep ({len(gA)}x{len(gB)}={len(gA)*len(gB)} cells on {len(val_pairs)} val pairs) ===", flush=True)
    grid_B_pref, grid_B_lo = {}, {}
    grid_B_hsbs_pref, grid_B_hsbs_lo = {}, {}
    grid_A_pref, grid_A_lo = {}, {}
    self_val_by_lb = {}

    for lb in gB:
        t_lb = time.time()
        pref = rec.prepare_recipient_prefix_batches(val_y_facts, val_x_facts, depth=lb, batch_size=batch_size)
        pm_B = "full_state" if direction == "q2i" else "read_bcast"
        pm_A = "full_state" if direction == "q2i" else "hyper"
        sc_B = None if direction == "q2i" else stream_scales_by_lb[lb]

        sv_res = rec.eval_patched_from_prefix(pref, get_K(KB_B, rowB, val_x_ids, lb), depth=lb, patch_mode=pm_B, stream_scales=sc_B)
        self_val_by_lb[lb] = sv_res

        ZB_tr_B = get_K(KB_B, rowB, tr_ids, lb)
        ZB_tr_A = get_K(KB_A, rowB, tr_ids, lb)

        for la in gA:
            # Stage 1 runs Full-Rank with train-only inner-CV scale `s` (ZERO val leakage!)
            mB = fit_procrustes_v3(
                get_K(KA_B, rowA, tr_ids, la), ZB_tr_B,
                pca_k=None, outlier_ratio=20.0, fill="mean",
                subject_groups=tr_subjs, n_cv_folds=3,
            )
            vB = apply_map_v3(mB, get_K(KA_B, rowA, val_x_ids, la))
            rB = rec.eval_patched_from_prefix(pref, vB, depth=lb, patch_mode=pm_B, stream_scales=sc_B)
            grid_B_pref[(la, lb)] = rB["top1_alias_prefix"]
            grid_B_lo[(la, lb)] = rB["mean_logodds_x_vs_y"]

            if direction == "q2i":
                # Also check `hs_and_bs` (no loop re-injection!) in Stage 1
                rB_hb = rec.eval_patched_from_prefix(pref, vB, depth=lb, patch_mode="hs_and_bs")
                grid_B_hsbs_pref[(la, lb)] = rB_hb["top1_alias_prefix"]
                grid_B_hsbs_lo[(la, lb)] = rB_hb["mean_logodds_x_vs_y"]

            mA = fit_procrustes_v3(
                get_K(KA_A, rowA, tr_ids, la), ZB_tr_A,
                pca_k=None, outlier_ratio=20.0, fill="mean",
                stream_standardize_A=(4 if direction == "q2i" else None),
                stream_standardize_B=(4 if direction == "i2q" else None),
                subject_groups=tr_subjs, n_cv_folds=3,
            )
            vA = apply_map_v3(mA, get_K(KA_A, rowA, val_x_ids, la))
            rA = rec.eval_patched_from_prefix(pref, vA, depth=lb, patch_mode=pm_A)
            grid_A_pref[(la, lb)] = rA["top1_alias_prefix"]
            grid_A_lo[(la, lb)] = rA["mean_logodds_x_vs_y"]

        best_la_b = max(gA, key=lambda a: grid_B_pref[(a, lb)])
        best_la_a = max(gA, key=lambda a: grid_A_pref[(a, lb)])
        print(
            f"  lb={lb:2d} | self={sv_res['top1_alias_prefix']:.1%} "
            f"| best_B(la={best_la_b:2d})={grid_B_pref[(best_la_b, lb)]:.1%} "
            f"| best_A(la={best_la_a:2d})={grid_A_pref[(best_la_a, lb)]:.1%} ({time.time()-t_lb:.1f}s)",
            flush=True,
        )
        del pref

    # ------------------------------------------------------------------ Stage 2: Union of Top-5 Raw + Top-5 Smoothed Refinement
    sm_B = smooth_2d_grid(grid_B_pref, gA, gB, b_is_inkling=b_is_inkling)
    sm_A = smooth_2d_grid(grid_A_pref, gA, gB, b_is_inkling=b_is_inkling)

    def refine_variant(tag: str, raw_grid: dict, sm_grid: dict, lo_grid: dict, KA_t, KB_t, pm: str, is_hyper_A: bool):
        top5_raw = sorted(raw_grid.keys(), key=lambda c: (raw_grid[c], lo_grid.get(c, -99.0)), reverse=True)[:5]
        top5_sm = sorted(sm_grid.keys(), key=lambda c: (sm_grid[c], lo_grid.get(c, -99.0)), reverse=True)[:5]
        cand_set = set(top5_raw) | set(top5_sm)
        # Add +-1 neighbors around both #1 raw and #1 smoothed peaks (within valid model bounds)
        max_a, max_b = KA_t.shape[1], KB_t.shape[1]
        for peak in (top5_raw[0], top5_sm[0]):
            p_la, p_lb = peak
            for da in (-1, 0, 1):
                for db in (-1, 0, 1):
                    if 1 <= p_la + da < max_a and 1 <= p_lb + db < max_b:
                        cand_set.add((p_la + da, p_lb + db))

        val_gen_rel, val_gen_str = {}, {}
        for la, lb in sorted(cand_set):
            m = fit_procrustes_v3(
                get_K(KA_t, rowA, tr_ids, la), get_K(KB_t, rowB, tr_ids, lb),
                pca_k=None, outlier_ratio=20.0, fill="mean",
                stream_standardize_A=(4 if (is_hyper_A and direction == "q2i") else None),
                stream_standardize_B=(4 if (is_hyper_A and direction == "i2q") else None),
                subject_groups=tr_subjs, n_cv_folds=5,
            )
            vecs = apply_map_v3(m, get_K(KA_t, rowA, val_x_ids, la))
            sc = (stream_scales_by_lb[lb] if pm == "read_bcast" else None)
            gens = rec.generate_patched(
                val_y_facts, patch_vecs=vecs, depth=lb, patch_mode=pm,
                stream_scales=sc, max_new_tokens=16, batch_size=batch_size,
            )
            scores = [is_correct_clean(g, fx["answers"]) for g, fx in zip(gens, val_x_facts)]
            acc_rel = sum(int(s["relaxed"]) for s in scores) / max(len(val_pairs), 1)
            acc_str = sum(int(s["strict_noretract"]) for s in scores) / max(len(val_pairs), 1)
            val_gen_rel[(la, lb)] = round(acc_rel, 4)
            val_gen_str[(la, lb)] = round(acc_str, 4)
            print(f"  [Refine {tag}] ({la:2d} -> {lb:2d}) val_relaxed={acc_rel:.1%} val_strict={acc_str:.1%}", flush=True)

        winner = max(val_gen_rel.keys(), key=lambda c: (val_gen_rel[c], val_gen_str[c], sm_grid.get(c, 0.0)))
        print(f"  LOCKED {tag} WINNER: donor={winner[0]} -> recipient={winner[1]} (val_rel={val_gen_rel[winner]:.1%}, val_str={val_gen_str[winner]:.1%})", flush=True)
        return winner, val_gen_rel, val_gen_str, top5_raw, top5_sm

    pm_B_main = "full_state" if direction == "q2i" else "read_bcast"
    pm_A_main = "full_state" if direction == "q2i" else "hyper"
    (la_B, lb_B), val_rel_B, val_str_B, top5_raw_B, top5_sm_B = refine_variant(
        "Plan_B_Read", grid_B_pref, sm_B, grid_B_lo, KA_B, KB_B, pm_B_main, is_hyper_A=False
    )
    (la_A, lb_A), val_rel_A, val_str_A, top5_raw_A, top5_sm_A = refine_variant(
        "Plan_A_Hyper", grid_A_pref, sm_A, grid_A_lo, KA_A, KB_A, pm_A_main, is_hyper_A=True
    )

    use_A_primary = val_rel_A[(la_A, lb_A)] > val_rel_B[(la_B, lb_B)]
    la_pri, lb_pri = (la_A, lb_A) if use_A_primary else (la_B, lb_B)
    KA_pri, KB_pri = (KA_A, KB_A) if use_A_primary else (KA_B, KB_B)
    pm_pri = pm_A_main if use_A_primary else pm_B_main
    stdA_pri = 4 if (use_A_primary and direction == "q2i") else None
    stdB_pri = 4 if (use_A_primary and direction == "i2q") else None
    print(f"=== [v3 {direction.upper()}] LOCKED PRIMARY: {'Plan_A_Hyper' if use_A_primary else 'Plan_B_Read'} ({la_pri} -> {lb_pri}, {pm_pri}) ===", flush=True)

    # ------------------------------------------------------------------ Stage 3: Comprehensive Held-Out Test Suite
    te_x_ids = [x for x, _ in test_pairs]
    te_x_subjs = [facts[x]["subject"] for x in te_x_ids]
    te_x_facts = [facts[x] for x, _ in test_pairs]
    te_y_facts = [facts[y] for _, y in test_pairs]

    def eval_condition(
        name: str,
        vecs: torch.Tensor | None,
        lb: int,
        pm: str,
        la: int | None = None,
        m_meta: dict | None = None,
        pairs_override: list[tuple[int, int]] | None = None,
        donor_x_facts: list[dict] | None = None,
        ple_swap_positions: tuple[int, ...] = (1, 2),
        mask_early_kv_at_subj: bool = False,
        mode: str | None = None,
        max_new_tokens: int = 16,
        eval_batch_size: int | None = None,
        parse_think: bool = False,
    ) -> dict:
        t_c = time.time()
        use_pairs = pairs_override if pairs_override is not None else test_pairs
        yf = [facts[y] for _, y in use_pairs]
        xf = [facts[x] for x, _ in use_pairs]
        sc = (
            stream_scales_by_lb[lb]
            if (not b_is_inkling and (pm == "read_bcast" or (pm == "ple_zero_pos1" and pm_pri == "read_bcast")))
            else None
        )
        gens = rec.generate_patched(
            yf,
            patch_vecs=vecs,
            depth=lb,
            patch_mode=pm,
            stream_scales=sc,
            donor_x_facts=donor_x_facts,
            ple_swap_positions=ple_swap_positions,
            mask_early_kv_at_subj=mask_early_kv_at_subj,
            mode=mode,
            max_new_tokens=max_new_tokens,
            batch_size=eval_batch_size or batch_size,
        )
        # `is_correct_clean` natively strips `<think>...</think>` & `<|content_thought|>...<|content_text|>`
        sc_x = [is_correct_clean(g, fx["answers"]) for g, fx in zip(gens, xf)]
        sc_y = [is_correct_clean(g, fy["answers"]) for g, fy in zip(gens, yf)]
        hits_rel = [int(s["relaxed"]) for s in sc_x]
        hits_str = [int(s["strict_noretract"]) for s in sc_x]
        has_ret = [int(s["has_retraction"]) for s in sc_x]
        is_abs = [int(s["is_abstention"]) for s in sc_x]
        kept_y = [int(s["relaxed"]) for s in sc_y]

        boot_rel = two_way_dyadic_bootstrap(use_pairs, hits_rel, facts, n_boot=2000, seed=0)
        boot_str = two_way_dyadic_bootstrap(use_pairs, hits_str, facts, n_boot=2000, seed=0)
        rel_boot_rel = relation_cluster_bootstrap(use_pairs, hits_rel, facts, n_boot=2000, seed=0)
        rel_boot_str = relation_cluster_bootstrap(use_pairs, hits_str, facts, n_boot=2000, seed=0)
        brk_rel = breakdown_by_relation_and_pop(use_pairs, hits_rel, facts)
        brk_str = breakdown_by_relation_and_pop(use_pairs, hits_str, facts)

        ret_rate = round(sum(has_ret) / max(len(use_pairs), 1), 4)
        abs_rate = round(sum(is_abs) / max(len(use_pairs), 1), 4)
        ky_rate = round(sum(kept_y) / max(len(use_pairs), 1), 4)

        extra = {}
        if parse_think:
            # Measure how often the full trace (including inside `<think>`/`<|content_thought|>`) mentions donor vs recipient
            t_x = sum(int(is_correct_clean(_strip_think_tags_only(g), fx["answers"])["relaxed"]) for g, fx in zip(gens, xf))
            t_y = sum(int(is_correct_clean(_strip_think_tags_only(g), fy["answers"])["relaxed"]) for g, fy in zip(gens, yf))
            extra["full_trace_donor_mention_rate"] = round(t_x / max(len(use_pairs), 1), 4)
            extra["full_trace_recip_mention_rate"] = round(t_y / max(len(use_pairs), 1), 4)
            extra["has_think_close_rate"] = round(
                sum(int(("</think>" in g) or ("<|content_text|>" in g)) for g in gens) / max(len(use_pairs), 1), 4
            )

        print(
            f"  [TEST {name:42s}] L{lb:2d} ({pm:16s}): "
            f"rel={boot_rel['mean']:.1%} {boot_rel['ci95']} | str={boot_str['mean']:.1%} | "
            f"inj={brk_rel['injective_acc']:.1%} | ret={ret_rate:.1%} | ky={ky_rate:.1%} ({time.time()-t_c:.1f}s)",
            flush=True,
        )
        return {
            "depth_donor": la,
            "depth_recipient": lb,
            "patch_mode": pm,
            "map_meta": map_meta_dict(m_meta),
            "dyadic_boot_relaxed": boot_rel,
            "dyadic_boot_strict": boot_str,
            "rel_cluster_boot_relaxed": rel_boot_rel,
            "rel_cluster_boot_strict": rel_boot_str,
            "retraction_rate": ret_rate,
            "abstention_rate": abs_rate,
            "kept_recipient_answer_rate": ky_rate,
            "breakdown_relaxed": brk_rel,
            "breakdown_strict": brk_str,
            "hits_relaxed": hits_rel,
            "hits_strict": hits_str,
            "has_retraction": has_ret,
            "is_abstention": is_abs,
            "kept_y": kept_y,
            **extra,
            "sample_generations": [
                {
                    "donor_subj": xf[k]["subject"],
                    "donor_ans": xf[k]["answer"],
                    "recip_prompt": yf[k]["prompt"],
                    "gen": gens[k].strip()[:100],
                    "relaxed": hits_rel[k],
                    "strict_noretract": hits_str[k],
                    "has_retraction": has_ret[k],
                    "is_abstention": is_abs[k],
                    "kept_y": kept_y[k],
                }
                for k in range(min(25, len(use_pairs)))
            ],
        }

    test_results: dict[str, Any] = {}
    ZA_pri_tr = get_K(KA_pri, rowA, tr_ids, la_pri)
    ZB_pri_tr = get_K(KB_pri, rowB, tr_ids, lb_pri)
    ZA_pri_te = get_K(KA_pri, rowA, te_x_ids, la_pri)
    ZB_pri_te = get_K(KB_pri, rowB, te_x_ids, lb_pri)

    # ------------------------------------------------------------------ Block 1: 1-Factor-at-a-Time Isometry Ladder (Full & PCA-256)
    print(f"\n--- [{direction.upper()}] Block 1: 1-Factor-at-a-Time Isometry Ladder ---", flush=True)
    primary_maps: dict[str, dict] = {}
    primary_iso_maps: dict[str, dict] = {}
    for rank_tag, pk in (("full", None), ("pca256", 256)):
        m_iso = fit_procrustes_v3(
            ZA_pri_tr, ZB_pri_tr, pca_k=pk, outlier_ratio=0.0, fill="mean",
            stream_standardize_A=None, stream_standardize_B=None, subject_groups=tr_subjs, n_cv_folds=5,
        )
        m_sstd = fit_procrustes_v3(
            ZA_pri_tr, ZB_pri_tr, pca_k=pk, outlier_ratio=0.0, fill="mean",
            stream_standardize_A=stdA_pri, stream_standardize_B=stdB_pri, subject_groups=tr_subjs, n_cv_folds=5,
        )
        m_outm = fit_procrustes_v3(
            ZA_pri_tr, ZB_pri_tr, pca_k=pk, outlier_ratio=20.0, fill="mean",
            stream_standardize_A=None, stream_standardize_B=None, subject_groups=tr_subjs, n_cv_folds=5,
        )
        m_full = fit_procrustes_v3(
            ZA_pri_tr, ZB_pri_tr, pca_k=pk, outlier_ratio=20.0, fill="keep",
            stream_standardize_A=stdA_pri, stream_standardize_B=stdB_pri, subject_groups=tr_subjs, n_cv_folds=5,
        )
        primary_iso_maps[rank_tag] = m_iso
        primary_maps[rank_tag] = m_full

        test_results[f"ladder_{rank_tag}__pure_isometric_sR"] = eval_condition(
            f"ladder_{rank_tag}__pure_isometric_sR", apply_map_v3(m_iso, ZA_pri_te), lb_pri, pm_pri, la=la_pri, m_meta=m_iso
        )
        test_results[f"ladder_{rank_tag}__sR_plus_stream_std"] = eval_condition(
            f"ladder_{rank_tag}__sR_plus_stream_std", apply_map_v3(m_sstd, ZA_pri_te), lb_pri, pm_pri, la=la_pri, m_meta=m_sstd
        )
        test_results[f"ladder_{rank_tag}__sR_plus_outlier_mean"] = eval_condition(
            f"ladder_{rank_tag}__sR_plus_outlier_mean", apply_map_v3(m_outm, ZA_pri_te), lb_pri, pm_pri, la=la_pri, m_meta=m_outm
        )
        test_results[f"ladder_{rank_tag}__sR_plus_stream_std_outlier_keep"] = eval_condition(
            f"ladder_{rank_tag}__sR_plus_stream_std_outlier_keep", apply_map_v3(m_full, ZA_pri_te), lb_pri, pm_pri, la=la_pri, m_meta=m_full
        )

        # Also evaluate the alternate Plan (Plan A on q2i / Plan B on i2q) cleanly 1-factor-at-a-time
        alt_is_A = not use_A_primary
        la_alt, lb_alt = (la_A, lb_A) if alt_is_A else (la_B, lb_B)
        KA_alt, KB_alt = (KA_A, KB_A) if alt_is_A else (KA_B, KB_B)
        pm_alt = pm_A_main if alt_is_A else pm_B_main
        stdA_alt = 4 if (alt_is_A and direction == "q2i") else None
        stdB_alt = 4 if (alt_is_A and direction == "i2q") else None
        ZA_alt_tr = get_K(KA_alt, rowA, tr_ids, la_alt)
        ZB_alt_tr = get_K(KB_alt, rowB, tr_ids, lb_alt)
        ZA_alt_te = get_K(KA_alt, rowA, te_x_ids, la_alt)

        m_alt_iso = fit_procrustes_v3(
            ZA_alt_tr, ZB_alt_tr, pca_k=pk, outlier_ratio=0.0, fill="mean",
            subject_groups=tr_subjs, n_cv_folds=5,
        )
        m_alt_sstd = fit_procrustes_v3(
            ZA_alt_tr, ZB_alt_tr, pca_k=pk, outlier_ratio=0.0, fill="mean",
            stream_standardize_A=stdA_alt, stream_standardize_B=stdB_alt, subject_groups=tr_subjs, n_cv_folds=5,
        )
        m_alt_full = fit_procrustes_v3(
            ZA_alt_tr, ZB_alt_tr, pca_k=pk, outlier_ratio=20.0, fill="keep",
            stream_standardize_A=stdA_alt, stream_standardize_B=stdB_alt, subject_groups=tr_subjs, n_cv_folds=5,
        )
        alt_name = "planA" if alt_is_A else "planB"
        test_results[f"alt_{alt_name}_{rank_tag}__pure_isometric_sR"] = eval_condition(
            f"alt_{alt_name}_{rank_tag}__pure_isometric_sR", apply_map_v3(m_alt_iso, ZA_alt_te), lb_alt, pm_alt, la=la_alt, m_meta=m_alt_iso
        )
        if alt_is_A:
            test_results[f"alt_{alt_name}_{rank_tag}__sR_plus_stream_std"] = eval_condition(
                f"alt_{alt_name}_{rank_tag}__sR_plus_stream_std", apply_map_v3(m_alt_sstd, ZA_alt_te), lb_alt, pm_alt, la=la_alt, m_meta=m_alt_sstd
            )
        test_results[f"alt_{alt_name}_{rank_tag}__sR_plus_stream_std_outlier_keep"] = eval_condition(
            f"alt_{alt_name}_{rank_tag}__sR_plus_stream_std_outlier_keep", apply_map_v3(m_alt_full, ZA_alt_te), lb_alt, pm_alt, la=la_alt, m_meta=m_alt_full
        )

    # ------------------------------------------------------------------ Block 2: Linear & Static Ceilings
    print(f"\n--- [{direction.upper()}] Block 2: Ridge, RRR & Layer-0 Static Ceilings ---", flush=True)
    m_ridge = fit_ridge_v3(
        ZA_pri_tr, ZB_pri_tr,
        stream_standardize_A=stdA_pri, stream_standardize_B=stdB_pri,
        subject_groups=tr_subjs, n_cv_folds=5,
    )
    test_results["ceiling_cv_ridge"] = eval_condition(
        "ceiling_cv_ridge", apply_map_v3(m_ridge, ZA_pri_te), lb_pri, pm_pri, la=la_pri, m_meta=m_ridge
    )
    m_rrr = fit_rrr_cca_v3(ZA_pri_tr, ZB_pri_tr, rank_k=128, reg=100.0, subject_groups=tr_subjs)
    test_results["ceiling_rrr_128"] = eval_condition(
        "ceiling_rrr_128", apply_map_v3(m_rrr, ZA_pri_te), lb_pri, pm_pri, la=la_pri, m_meta=m_rrr
    )
    m_l0 = fit_procrustes_v3(
        get_K(KA_l0, rowA, tr_ids), ZB_pri_tr,
        pca_k=None, outlier_ratio=0.0, fill="mean",
        stream_standardize_B=stdB_pri, subject_groups=tr_subjs, n_cv_folds=5,
    )
    test_results["baseline_layer0_static_procrustes"] = eval_condition(
        "baseline_layer0_static_procrustes", apply_map_v3(m_l0, get_K(KA_l0, rowA, te_x_ids)), lb_pri, pm_pri, la=0, m_meta=m_l0
    )

    # ------------------------------------------------------------------ Block 3: Strictly Rank-Matched Controls (Full & PCA-256)
    print(f"\n--- [{direction.upper()}] Block 3: Strictly Rank-Matched Controls (Full & PCA-256) ---", flush=True)
    test_results["self_swap_full"] = eval_condition("self_swap_full", ZB_pri_te, lb_pri, pm_pri, la=lb_pri)

    # Precompute relation centroids & kNN-5 subcluster centroids in donor space
    by_rel_tr: dict[str, list[int]] = defaultdict(list)
    for i in tr_ids:
        by_rel_tr[facts[i]["relation"]].append(i)
    global_muA = ZA_pri_tr.mean(0)
    rel_centroids = {r: get_K(KA_pri, rowA, rids, la_pri).mean(0) for r, rids in by_rel_tr.items()}
    centroid_donor_te = torch.stack([rel_centroids.get(facts[x]["relation"], global_muA) for x in te_x_ids], dim=0)
    knn5_donor_te = _knn5_subcluster_centroids(ZA_pri_tr, ZA_pri_te, tr_subjs, te_x_subjs, k=5)

    off_p = RESULTS / "v3_offline_geometry.json"
    off = json.loads(off_p.read_text()) if off_p.exists() else None

    for rank_tag, pk in (("full", None), ("pca256", 256)):
        m_rk = primary_maps[rank_tag]
        m_rnd = make_random_map_v3(m_rk, ZA_pri_tr, ZB_pri_tr, seed=0)
        test_results[f"control_random_rotation__{rank_tag}"] = eval_condition(
            f"control_random_rotation__{rank_tag}", apply_map_v3(m_rnd, ZA_pri_te), lb_pri, pm_pri, la=la_pri, m_meta=m_rnd
        )
        perm = torch.randperm(len(tr_ids), generator=torch.Generator().manual_seed(0))
        m_shuf = fit_procrustes_v3(
            ZA_pri_tr, ZB_pri_tr[perm], pca_k=pk, outlier_ratio=20.0, fill="keep",
            stream_standardize_A=stdA_pri, stream_standardize_B=stdB_pri, subject_groups=tr_subjs, n_cv_folds=5,
        )
        test_results[f"control_shuffled_rotation__{rank_tag}"] = eval_condition(
            f"control_shuffled_rotation__{rank_tag}", apply_map_v3(m_shuf, ZA_pri_te), lb_pri, pm_pri, la=la_pri, m_meta=m_shuf
        )
        test_results[f"control_relation_centroid__{rank_tag}"] = eval_condition(
            f"control_relation_centroid__{rank_tag}", apply_map_v3(m_rk, centroid_donor_te), lb_pri, pm_pri, la=la_pri, m_meta=m_rk
        )
        test_results[f"control_knn5_subcluster_centroid__{rank_tag}"] = eval_condition(
            f"control_knn5_subcluster_centroid__{rank_tag}", apply_map_v3(m_rk, knn5_donor_te), lb_pri, pm_pri, la=la_pri, m_meta=m_rk
        )

        if off is not None:
            q_mk, i_mk, _ = off["mknn_read_argmax_nonzero"]
            la_mk, lb_mk = (q_mk, i_mk) if direction == "q2i" else (i_mk, q_mk)
            m_mk = fit_procrustes_v3(
                get_K(KA_pri, rowA, tr_ids, la_mk), get_K(KB_pri, rowB, tr_ids, lb_mk),
                pca_k=pk, outlier_ratio=20.0, fill="keep",
                stream_standardize_A=stdA_pri, stream_standardize_B=stdB_pri, subject_groups=tr_subjs, n_cv_folds=5,
            )
            test_results[f"mknn_unconstrained__{rank_tag}"] = eval_condition(
                f"mknn_unconstrained__{rank_tag}", apply_map_v3(m_mk, get_K(KA_pri, rowA, te_x_ids, la_mk)), lb_mk, pm_pri, la=la_mk, m_meta=m_mk
            )
            w_key = "mknn_writeable_q2i" if direction == "q2i" else "mknn_writeable_i2q"
            la_wk, lb_wk, _ = off[w_key]
            m_wk = fit_procrustes_v3(
                get_K(KA_pri, rowA, tr_ids, la_wk), get_K(KB_pri, rowB, tr_ids, lb_wk),
                pca_k=pk, outlier_ratio=20.0, fill="keep",
                stream_standardize_A=stdA_pri, stream_standardize_B=stdB_pri, subject_groups=tr_subjs, n_cv_folds=5,
            )
            test_results[f"mknn_writeable_constrained__{rank_tag}"] = eval_condition(
                f"mknn_writeable_constrained__{rank_tag}", apply_map_v3(m_wk, get_K(KA_pri, rowA, te_x_ids, la_wk)), lb_wk, pm_pri, la=la_wk, m_meta=m_wk
            )

    # ------------------------------------------------------------------ Block 4: Causal Split-Half Round-Trip + Symmetric Reverse-Locked Pairs
    print(f"\n--- [{direction.upper()}] Block 4: Causal Split-Half Round-Trip & Symmetric Pairs ---", flush=True)
    halves = build_stratified_kfold_subjects(tr_ids, facts, n_folds=2, seed=200)
    f1_ids, f2_ids = halves[0], halves[1]
    f1_subjs = [facts[i]["subject"] for i in f1_ids]
    f2_subjs = [facts[i]["subject"] for i in f2_ids]
    # Round-trip on recipient's own test keys: Recip -> Donor (fold 1) -> Recip (fold 2)
    m_leg1_rt = fit_procrustes_v3(
        get_K(KB_pri, rowB, f1_ids, lb_pri), get_K(KA_pri, rowA, f1_ids, la_pri),
        pca_k=256, outlier_ratio=0.0, fill="mean",
        stream_standardize_A=stdB_pri, stream_standardize_B=stdA_pri, subject_groups=f1_subjs, n_cv_folds=5,
    )
    m_leg2_rt = fit_procrustes_v3(
        get_K(KA_pri, rowA, f2_ids, la_pri), get_K(KB_pri, rowB, f2_ids, lb_pri),
        pca_k=256, outlier_ratio=0.0, fill="mean",
        stream_standardize_A=stdA_pri, stream_standardize_B=stdB_pri, subject_groups=f2_subjs, n_cv_folds=5,
    )
    z_mid_rt = apply_map_v3(m_leg1_rt, ZB_pri_te)
    z_rec_rt = apply_map_v3(m_leg2_rt, z_mid_rt)
    rt_label = "causal_roundtrip_I_Q_I" if direction == "q2i" else "causal_roundtrip_Q_I_Q"
    test_results[rt_label] = eval_condition(rt_label, z_rec_rt, lb_pri, pm_pri, la=la_pri, m_meta=m_leg2_rt)

    perm_f2 = torch.randperm(len(f2_ids), generator=torch.Generator().manual_seed(0))
    m_leg2_shuf = fit_procrustes_v3(
        get_K(KA_pri, rowA, f2_ids, la_pri), get_K(KB_pri, rowB, f2_ids, lb_pri)[perm_f2],
        pca_k=256, outlier_ratio=0.0, fill="mean",
        stream_standardize_A=stdA_pri, stream_standardize_B=stdB_pri, subject_groups=f2_subjs, n_cv_folds=5,
    )
    test_results[f"{rt_label}_shuffled_null"] = eval_condition(
        f"{rt_label}_shuffled_null", apply_map_v3(m_leg2_shuf, z_mid_rt), lb_pri, pm_pri, la=la_pri, m_meta=m_leg2_shuf
    )

    # Symmetric reverse-locked canonical pairs at identical (Q, I) layers
    sym_specs = (
        [("sym_Q_L6_to_I_d12", 6, 12), ("sym_Q_L13_to_I_d12", 13, 12), ("sym_Q_L13_to_I_d36", 13, 36)]
        if direction == "q2i"
        else [("sym_I_d12_to_Q_L6", 12, 6), ("sym_I_d12_to_Q_L13", 12, 13), ("sym_I_d36_to_Q_L13", 36, 13), ("sym_I_d42_to_Q_L13", 42, 13)]
    )
    for sname, s_la, s_lb in sym_specs:
        m_sym = fit_procrustes_v3(
            get_K(KA_pri, rowA, tr_ids, s_la), get_K(KB_pri, rowB, tr_ids, s_lb),
            pca_k=None, outlier_ratio=20.0, fill="keep",
            stream_standardize_A=stdA_pri, stream_standardize_B=stdB_pri, subject_groups=tr_subjs, n_cv_folds=5,
        )
        test_results[sname] = eval_condition(
            sname, apply_map_v3(m_sym, get_K(KA_pri, rowA, te_x_ids, s_la)), s_lb, pm_pri, la=s_la, m_meta=m_sym
        )

    # ------------------------------------------------------------------ Block 5: Entity-Domain OOD, Type-Neutral Cross-Rel & Dark-Memory Suite
    print(f"\n--- [{direction.upper()}] Block 5: Entity-Domain OOD, Cross-Relation & Dark-Memory ---", flush=True)
    for ood_name, train_pred, test_pred in (
        ("ood_nongeo_to_geo", lambda r: r not in GEO_RELS, lambda r: r in GEO_RELS),
        ("ood_geo_to_nongeo", lambda r: r in GEO_RELS, lambda r: r not in GEO_RELS),
    ):
        tr_ood = [i for i in tr_ids if train_pred(facts[i]["relation"])]
        te_ood = [(x, y) for (x, y) in test_pairs if test_pred(facts[x]["relation"])]
        if len(tr_ood) >= 50 and len(te_ood) >= 15:
            x_ood = [x for x, _ in te_ood]
            m_ood = fit_procrustes_v3(
                get_K(KA_pri, rowA, tr_ood, la_pri), get_K(KB_pri, rowB, tr_ood, lb_pri),
                pca_k=None, outlier_ratio=20.0, fill="keep",
                stream_standardize_A=stdA_pri, stream_standardize_B=stdB_pri,
                subject_groups=[facts[i]["subject"] for i in tr_ood], n_cv_folds=5,
            )
            test_results[ood_name] = eval_condition(
                ood_name, apply_map_v3(m_ood, get_K(KA_pri, rowA, x_ood, la_pri)),
                lb_pri, pm_pri, la=la_pri, m_meta=m_ood, pairs_override=te_ood,
            )
            test_results[f"{ood_name}_indist_ref"] = eval_condition(
                f"{ood_name}_indist_ref", apply_map_v3(primary_maps["full"], get_K(KA_pri, rowA, x_ood, la_pri)),
                lb_pri, pm_pri, la=la_pri, m_meta=primary_maps["full"], pairs_override=te_ood,
            )
            m_ood_rnd = make_random_map_v3(m_ood, get_K(KA_pri, rowA, tr_ood, la_pri), get_K(KB_pri, rowB, tr_ood, lb_pri), seed=9)
            test_results[f"{ood_name}_random_null"] = eval_condition(
                f"{ood_name}_random_null", apply_map_v3(m_ood_rnd, get_K(KA_pri, rowA, x_ood, la_pri)),
                lb_pri, pm_pri, la=la_pri, m_meta=m_ood_rnd, pairs_override=te_ood,
            )

    # Cross-relation entity-key extraction: type-neutral vs typed (Full & PCA-256)
    KA_ncross = KA_ncross_A if use_A_primary else KA_ncross_B
    KA_tcross = KA_tcross_A if use_A_primary else KA_tcross_B
    ncross_vecs_te = get_K(KA_ncross, crowA, te_x_ids, la_pri)
    tcross_vecs_te = get_K(KA_tcross, crowA, te_x_ids, la_pri)
    for rank_tag in ("full", "pca256"):
        m_rk = primary_maps[rank_tag]
        test_results[f"cross_rel_type_neutral__{rank_tag}"] = eval_condition(
            f"cross_rel_type_neutral__{rank_tag}", apply_map_v3(m_rk, ncross_vecs_te), lb_pri, pm_pri, la=la_pri, m_meta=m_rk
        )
        test_results[f"cross_rel_typed__{rank_tag}"] = eval_condition(
            f"cross_rel_typed__{rank_tag}", apply_map_v3(m_rk, tcross_vecs_te), lb_pri, pm_pri, la=la_pri, m_meta=m_rk
        )

    # Dark-Memory Rescue + Centroid Null + Random Null + Direct-QA / Abstention Stratification
    dark_pairs = [tuple(p) for p in (split["dark_q_to_i"] if direction == "q2i" else split["dark_i_to_q"])]
    if dark_pairs:
        dk_x_ids = [x for x, _ in dark_pairs]
        dk_donor = get_K(KA_pri, rowA, dk_x_ids, la_pri)
        dk_cent = torch.stack([rel_centroids.get(facts[x]["relation"], global_muA) for x in dk_x_ids], dim=0)
        m_dk_rnd = make_random_map_v3(primary_maps["full"], ZA_pri_tr, ZB_pri_tr, seed=7)

        for cname, d_vecs, m_used in (
            ("dark_memory_rescue__full", apply_map_v3(primary_maps["full"], dk_donor), primary_maps["full"]),
            ("dark_memory_rescue__pca256", apply_map_v3(primary_maps["pca256"], dk_donor), primary_maps["pca256"]),
            ("dark_memory_centroid_null__full", apply_map_v3(primary_maps["full"], dk_cent), primary_maps["full"]),
            ("dark_memory_random_null__full", apply_map_v3(m_dk_rnd, dk_donor), m_dk_rnd),
        ):
            res_dk = eval_condition(cname, d_vecs, lb_pri, pm_pri, la=la_pri, m_meta=m_used, pairs_override=dark_pairs)
            # Attach Direct-QA / Cloze-Abstention stratification if extract audit exists
            ext_p = RESULTS / f"v3_extract_{rec_slug}.json"
            if ext_p.exists():
                audit = json.loads(ext_p.read_text()).get("dark_recipient_audit", {})
                strata: dict[str, list[int]] = {"true_zeroshot_unknown": [], "cloze_abstainer": [], "direct_qa_known": []}
                for idx_d, (dx, _) in enumerate(dark_pairs):
                    info = audit.get(str(dx))
                    if not info:
                        continue
                    if info.get("direct_qa_recalled"):
                        strata["direct_qa_known"].append(idx_d)
                    if info.get("cloze_was_abstention"):
                        strata["cloze_abstainer"].append(idx_d)
                    if (not info.get("direct_qa_recalled")) and (not info.get("cloze_was_abstention")):
                        strata["true_zeroshot_unknown"].append(idx_d)
                res_dk["abstention_stratification"] = {
                    st_name: {
                        "n": len(idxs),
                        "relaxed_acc": round(sum(res_dk["hits_relaxed"][i] for i in idxs) / max(len(idxs), 1), 4),
                        "strict_acc": round(sum(res_dk["hits_strict"][i] for i in idxs) / max(len(idxs), 1), 4),
                    }
                    for st_name, idxs in strata.items()
                }
            test_results[cname] = res_dk

    # ------------------------------------------------------------------ Block 6: Direction-Specific Mechanistic & Ecological Probes
    print(f"\n--- [{direction.upper()}] Block 6: Mechanistic & Ecological Validity Probes ---", flush=True)
    if direction == "q2i":
        # Inkling carrier ablation at locked lb_pri AND d=17, d=24
        ablate_depths = sorted(set([lb_pri, 17, 24]))
        for d_ab in ablate_depths:
            m_dab = primary_maps["full"] if d_ab == lb_pri else fit_procrustes_v3(
                ZA_pri_tr, get_K(KB_pri, rowB, tr_ids, d_ab),
                pca_k=None, outlier_ratio=20.0, fill="keep",
                stream_standardize_A=stdA_pri, subject_groups=tr_subjs, n_cv_folds=5,
            )
            v_dab_tr = apply_map_v3(m_dab, ZA_pri_te)
            v_dab_ss = get_K(KB_pri, rowB, te_x_ids, d_ab)
            for pm_ab in ("hidden_only", "hs_and_curr_bs", "hs_and_bs", "pre_loop_only", "full_state"):
                test_results[f"inkling_carrier_d{d_ab}__{pm_ab}__transfer"] = eval_condition(
                    f"inkling_d{d_ab}_{pm_ab}_transfer", v_dab_tr, d_ab, pm_ab, la=la_pri, m_meta=m_dab
                )
                test_results[f"inkling_carrier_d{d_ab}__{pm_ab}__self"] = eval_condition(
                    f"inkling_d{d_ab}_{pm_ab}_self", v_dab_ss, d_ab, pm_ab, la=d_ab
                )
            test_results[f"inkling_carrier_d{d_ab}__matched_bank_self"] = eval_condition(
                f"inkling_d{d_ab}_matched_bank_self", None, d_ab, "matched_bank_self",
                la=d_ab, donor_x_facts=te_x_facts,
            )

        # Unaveraged `read_v` target test
        m_rv = fit_procrustes_v3(
            ZA_pri_tr, get_K(i_data["main"]["read_v"], i_row, tr_ids, lb_pri),
            pca_k=None, outlier_ratio=20.0, fill="keep",
            stream_standardize_A=stdA_pri, subject_groups=tr_subjs, n_cv_folds=5,
        )
        v_rv = apply_map_v3(m_rv, ZA_pri_te)
        test_results["inkling_unavg_read_v__hs_and_bs"] = eval_condition(
            "inkling_unavg_read_v__hs_and_bs", v_rv, lb_pri, "hs_and_bs", la=la_pri, m_meta=m_rv
        )
        test_results["inkling_unavg_read_v__read_v_only"] = eval_condition(
            "inkling_unavg_read_v__read_v_only", v_rv, lb_pri, "read_v_only", la=la_pri, m_meta=m_rv
        )

        # Early-layer KV masking during decode to test `"Wait, that'"` collision hypothesis
        test_results["decode_mask_early_kv__full_state"] = eval_condition(
            "decode_mask_early_kv__full_state", apply_map_v3(primary_maps["full"], ZA_pri_te),
            lb_pri, "full_state", la=la_pri, m_meta=primary_maps["full"], mask_early_kv_at_subj=True,
        )
        test_results["decode_mask_early_kv__hs_and_bs"] = eval_condition(
            "decode_mask_early_kv__hs_and_bs", apply_map_v3(primary_maps["full"], ZA_pri_te),
            lb_pri, "hs_and_bs", la=la_pri, m_meta=primary_maps["full"], mask_early_kv_at_subj=True,
        )
    else:
        # Qwen4 counterfactual donor PLE swap (`pos+1`, `pos+1,2`) vs legacy `ple_zero_pos1`
        v_pri_full = apply_map_v3(primary_maps["full"], ZA_pri_te)
        test_results["self_swap_ple_swap_pos1"] = eval_condition(
            "self_swap_ple_swap_pos1", ZB_pri_te, lb_pri, pm_pri, la=lb_pri,
            donor_x_facts=te_x_facts, ple_swap_positions=(1,),
        )
        test_results["transfer_ple_swap_pos1"] = eval_condition(
            "transfer_ple_swap_pos1", v_pri_full, lb_pri, pm_pri, la=la_pri, m_meta=primary_maps["full"],
            donor_x_facts=te_x_facts, ple_swap_positions=(1,),
        )
        test_results["self_swap_ple_swap_pos12"] = eval_condition(
            "self_swap_ple_swap_pos12", ZB_pri_te, lb_pri, pm_pri, la=lb_pri,
            donor_x_facts=te_x_facts, ple_swap_positions=(1, 2),
        )
        test_results["transfer_ple_swap_pos12"] = eval_condition(
            "transfer_ple_swap_pos12", v_pri_full, lb_pri, pm_pri, la=la_pri, m_meta=primary_maps["full"],
            donor_x_facts=te_x_facts, ple_swap_positions=(1, 2),
        )
        test_results["self_swap_ple_zero_pos1"] = eval_condition(
            "self_swap_ple_zero_pos1", ZB_pri_te, lb_pri, "ple_zero_pos1", la=lb_pri,
        )
        test_results["transfer_ple_zero_pos1"] = eval_condition(
            "transfer_ple_zero_pos1", v_pri_full, lb_pri, "ple_zero_pos1", la=la_pri, m_meta=primary_maps["full"],
        )

        # Non-strawman `read_attn_and_mlp` at `lb_B` (e.g. L6) and `lb_pri` (e.g. L13)
        for d_ram in sorted(set([lb_B, lb_pri])):
            m_ram = fit_procrustes_v3(
                get_K(KA_B, rowA, tr_ids, la_B), get_K(KB_B, rowB, tr_ids, d_ram),
                pca_k=None, outlier_ratio=20.0, fill="keep", subject_groups=tr_subjs, n_cv_folds=5,
            )
            test_results[f"qwen4_read_attn_and_mlp_L{d_ram}__self"] = eval_condition(
                f"qwen4_read_attn_and_mlp_L{d_ram}__self", get_K(KB_B, rowB, te_x_ids, d_ram), d_ram, "read_attn_and_mlp", la=d_ram
            )
            test_results[f"qwen4_read_attn_and_mlp_L{d_ram}__transfer"] = eval_condition(
                f"qwen4_read_attn_and_mlp_L{d_ram}__transfer", apply_map_v3(m_ram, get_K(KA_B, rowA, te_x_ids, la_B)),
                d_ram, "read_attn_and_mlp", la=la_B, m_meta=m_ram,
            )

        # Unaveraged Inkling `read_v` donor into Qwen4 `lb_pri`
        m_rv_don = fit_procrustes_v3(
            get_K(i_data["main"]["read_v"], i_row, tr_ids, la_pri), ZB_pri_tr,
            pca_k=None, outlier_ratio=20.0, fill="keep",
            stream_standardize_B=stdB_pri, subject_groups=tr_subjs, n_cv_folds=5,
        )
        test_results["inkling_unavg_read_v_donor__full"] = eval_condition(
            "inkling_unavg_read_v_donor__full", apply_map_v3(m_rv_don, get_K(i_data["main"]["read_v"], i_row, te_x_ids, la_pri)),
            lb_pri, pm_pri, la=la_pri, m_meta=m_rv_don,
        )

        # MoE router Jaccard overlap: hits vs misses
        print("  Computing Qwen4 top-8 MoE router Jaccard overlap (transfer vs self-swap)...", flush=True)
        rj_raw = rec.compute_moe_router_jaccard(
            te_y_facts, v_pri_full, ZB_pri_te, depth=lb_pri, patch_mode=pm_pri,
            stream_scales=(stream_scales_by_lb[lb_pri] if pm_pri == "read_bcast" else None),
            batch_size=min(32, batch_size),
        )
        rj_summary = dict(rj_raw) if isinstance(rj_raw, dict) else {"raw": rj_raw}
        hits_ref = test_results["ladder_full__sR_plus_stream_std_outlier_keep"]["hits_relaxed"]
        if isinstance(rj_raw, dict):
            hvm = {}
            for slot_name, cand_k in (("pos", "per_example_pos_jaccard"), ("last", "per_example_last_jaccard")):
                if cand_k in rj_raw and isinstance(rj_raw[cand_k], (list, tuple)) and len(rj_raw[cand_k]) == len(test_pairs):
                    per_ex = [float(v) for v in rj_raw[cand_k]]
                    j_hits = [j for j, h in zip(per_ex, hits_ref) if h == 1]
                    j_miss = [j for j, h in zip(per_ex, hits_ref) if h == 0]
                    j_inj_hits = [j for j, h, (x, _) in zip(per_ex, hits_ref, test_pairs) if h == 1 and facts[x]["relation"] not in CATEGORICAL_RELS]
                    j_inj_miss = [j for j, h, (x, _) in zip(per_ex, hits_ref, test_pairs) if h == 0 and facts[x]["relation"] not in CATEGORICAL_RELS]
                    hvm[slot_name] = {
                        "mean_all": round(float(np.mean(per_ex)), 4),
                        "mean_hits": round(float(np.mean(j_hits)), 4) if j_hits else None,
                        "mean_misses": round(float(np.mean(j_miss)), 4) if j_miss else None,
                        "n_hits": len(j_hits),
                        "n_misses": len(j_miss),
                        "mean_inj_hits": round(float(np.mean(j_inj_hits)), 4) if j_inj_hits else None,
                        "mean_inj_misses": round(float(np.mean(j_inj_miss)), 4) if j_inj_miss else None,
                    }
            if hvm:
                rj_summary["hits_vs_misses"] = hvm
        test_results["moe_router_jaccard_audit"] = rj_summary

    # Ecological Validity Probes (both directions): Natural Q&A & Active `<think>`
    KA_qa_pri, KB_qa_pri = (KA_qa_A, KB_qa_A) if use_A_primary else (KA_qa_B, KB_qa_B)
    ZA_qa_tr = get_K(KA_qa_pri, qrowA, tr_ids, la_pri)
    ZB_qa_tr = get_K(KB_qa_pri, qrowB, tr_ids, lb_pri)
    ZA_qa_te = get_K(KA_qa_pri, qrowA, te_x_ids, la_pri)
    ZB_qa_te = get_K(KB_qa_pri, qrowB, te_x_ids, lb_pri)

    m_qa_iso = fit_procrustes_v3(
        ZA_qa_tr, ZB_qa_tr, pca_k=None, outlier_ratio=0.0, fill="mean", subject_groups=tr_subjs, n_cv_folds=5
    )
    m_qa_full = fit_procrustes_v3(
        ZA_qa_tr, ZB_qa_tr, pca_k=None, outlier_ratio=20.0, fill="keep",
        stream_standardize_A=stdA_pri, stream_standardize_B=stdB_pri, subject_groups=tr_subjs, n_cv_folds=5,
    )
    m_qa_rnd = make_random_map_v3(m_qa_full, ZA_qa_tr, ZB_qa_tr, seed=13)
    v_qa_full = apply_map_v3(m_qa_full, ZA_qa_te)
    v_qa_rnd = apply_map_v3(m_qa_rnd, ZA_qa_te)

    test_results["ecological_natural_qa__self_swap"] = eval_condition(
        "ecological_natural_qa__self_swap", ZB_qa_te, lb_pri, pm_pri, la=lb_pri, mode="natural_qa", max_new_tokens=16
    )
    test_results["ecological_natural_qa__pure_isometric_sR"] = eval_condition(
        "ecological_natural_qa__pure_isometric_sR", apply_map_v3(m_qa_iso, ZA_qa_te),
        lb_pri, pm_pri, la=la_pri, m_meta=m_qa_iso, mode="natural_qa", max_new_tokens=16,
    )
    test_results["ecological_natural_qa__sR_std_keep"] = eval_condition(
        "ecological_natural_qa__sR_std_keep", v_qa_full,
        lb_pri, pm_pri, la=la_pri, m_meta=m_qa_full, mode="natural_qa", max_new_tokens=16,
    )
    test_results["ecological_natural_qa__random_null"] = eval_condition(
        "ecological_natural_qa__random_null", v_qa_rnd,
        lb_pri, pm_pri, la=la_pri, m_meta=m_qa_rnd, mode="natural_qa", max_new_tokens=16,
    )

    think_bs = min(32, batch_size)
    test_results["ecological_active_think__self_swap"] = eval_condition(
        "ecological_active_think__self_swap", ZB_qa_te, lb_pri, pm_pri, la=lb_pri,
        mode="chat_think", max_new_tokens=96, eval_batch_size=think_bs, parse_think=True,
    )
    test_results["ecological_active_think__sR_std_keep"] = eval_condition(
        "ecological_active_think__sR_std_keep", v_qa_full, lb_pri, pm_pri, la=la_pri, m_meta=m_qa_full,
        mode="chat_think", max_new_tokens=96, eval_batch_size=think_bs, parse_think=True,
    )
    test_results["ecological_active_think__random_null"] = eval_condition(
        "ecological_active_think__random_null", v_qa_rnd, lb_pri, pm_pri, la=la_pri, m_meta=m_qa_rnd,
        mode="chat_think", max_new_tokens=96, eval_batch_size=think_bs, parse_think=True,
    )

    # ------------------------------------------------------------------ Block 7: 5-Fold Stratified Cross-Fitting (N ≈ 1,200 Swaps!)
    print(f"\n--- [{direction.upper()}] Block 7: 5-Fold Relation-Stratified Subject-Disjoint Cross-Fitting ---", flush=True)
    cv5_methods = (
        "cv5_pure_isometric_sR",
        "cv5_sR_plus_stream_std_outlier_keep",
        "cv5_ceiling_cv_ridge",
        "cv5_self_swap_full",
        "cv5_control_random_rotation",
    )
    cv5_acc_pairs: list[tuple[int, int]] = []
    cv5_hits_rel: dict[str, list[int]] = {m: [] for m in cv5_methods}
    cv5_hits_str: dict[str, list[int]] = {m: [] for m in cv5_methods}
    cv5_has_ret: dict[str, list[int]] = {m: [] for m in cv5_methods}
    cv5_kept_y: dict[str, list[int]] = {m: [] for m in cv5_methods}
    cv5_fold_rel_accs: dict[str, list[float]] = {m: [] for m in cv5_methods}
    cv5_fold_str_accs: dict[str, list[float]] = {m: [] for m in cv5_methods}

    for f_idx in range(5):
        f_tr_ids = [fid for j in range(5) if j != f_idx for fid in split["cv5_folds"][j]]
        f_tr_subjs = [facts[i]["subject"] for i in f_tr_ids]
        f_te_pairs = [tuple(p) for p in split["cv5_test_pairs"][f_idx]]
        f_te_x = [x for x, _ in f_te_pairs]
        f_yf = [facts[y] for _, y in f_te_pairs]
        f_xf = [facts[x] for x, _ in f_te_pairs]
        cv5_acc_pairs.extend(f_te_pairs)

        ZA_ftr = get_K(KA_pri, rowA, f_tr_ids, la_pri)
        ZB_ftr = get_K(KB_pri, rowB, f_tr_ids, lb_pri)
        ZA_fte = get_K(KA_pri, rowA, f_te_x, la_pri)
        ZB_fte = get_K(KB_pri, rowB, f_te_x, lb_pri)

        m_f_iso = fit_procrustes_v3(
            ZA_ftr, ZB_ftr, pca_k=None, outlier_ratio=0.0, fill="mean", subject_groups=f_tr_subjs, n_cv_folds=5
        )
        m_f_std = fit_procrustes_v3(
            ZA_ftr, ZB_ftr, pca_k=None, outlier_ratio=20.0, fill="keep",
            stream_standardize_A=stdA_pri, stream_standardize_B=stdB_pri, subject_groups=f_tr_subjs, n_cv_folds=5,
        )
        m_f_rdg = fit_ridge_v3(
            ZA_ftr, ZB_ftr, stream_standardize_A=stdA_pri, stream_standardize_B=stdB_pri,
            subject_groups=f_tr_subjs, n_cv_folds=5,
        )
        m_f_rnd = make_random_map_v3(m_f_iso, ZA_ftr, ZB_ftr, seed=100 + f_idx)

        fold_vecs = {
            "cv5_pure_isometric_sR": apply_map_v3(m_f_iso, ZA_fte),
            "cv5_sR_plus_stream_std_outlier_keep": apply_map_v3(m_f_std, ZA_fte),
            "cv5_ceiling_cv_ridge": apply_map_v3(m_f_rdg, ZA_fte),
            "cv5_self_swap_full": ZB_fte,
            "cv5_control_random_rotation": apply_map_v3(m_f_rnd, ZA_fte),
        }
        sc_f = (stream_scales_by_lb[lb_pri] if (not b_is_inkling and pm_pri == "read_bcast") else None)
        for mname in cv5_methods:
            gens = rec.generate_patched(
                f_yf, patch_vecs=fold_vecs[mname], depth=lb_pri, patch_mode=pm_pri,
                stream_scales=sc_f, max_new_tokens=16, batch_size=batch_size,
            )
            sc_x = [is_correct_clean(g, fx["answers"]) for g, fx in zip(gens, f_xf)]
            sc_y = [is_correct_clean(g, fy["answers"]) for g, fy in zip(gens, f_yf)]
            hr = [int(s["relaxed"]) for s in sc_x]
            hs = [int(s["strict_noretract"]) for s in sc_x]
            rt = [int(s["has_retraction"]) for s in sc_x]
            ky = [int(s["relaxed"]) for s in sc_y]
            cv5_hits_rel[mname].extend(hr)
            cv5_hits_str[mname].extend(hs)
            cv5_has_ret[mname].extend(rt)
            cv5_kept_y[mname].extend(ky)
            cv5_fold_rel_accs[mname].append(round(sum(hr) / max(len(hr), 1), 4))
            cv5_fold_str_accs[mname].append(round(sum(hs) / max(len(hs), 1), 4))
        print(
            f"  [CV5 fold {f_idx}] n={len(f_te_pairs)} | iso={cv5_fold_rel_accs['cv5_pure_isometric_sR'][-1]:.1%} "
            f"| std_keep={cv5_fold_rel_accs['cv5_sR_plus_stream_std_outlier_keep'][-1]:.1%} "
            f"| ridge={cv5_fold_rel_accs['cv5_ceiling_cv_ridge'][-1]:.1%} "
            f"| self={cv5_fold_rel_accs['cv5_self_swap_full'][-1]:.1%} "
            f"| rnd={cv5_fold_rel_accs['cv5_control_random_rotation'][-1]:.1%}",
            flush=True,
        )

    cv5_results = {"n_total_pairs": len(cv5_acc_pairs), "pairs": cv5_acc_pairs, "methods": {}}
    for mname in cv5_methods:
        hr = cv5_hits_rel[mname]
        hs = cv5_hits_str[mname]
        cv5_results["methods"][mname] = {
            "fold_accs_relaxed": cv5_fold_rel_accs[mname],
            "fold_mean_relaxed": round(float(np.mean(cv5_fold_rel_accs[mname])), 4),
            "fold_sd_relaxed": round(float(np.std(cv5_fold_rel_accs[mname], ddof=1)), 4),
            "fold_accs_strict": cv5_fold_str_accs[mname],
            "fold_mean_strict": round(float(np.mean(cv5_fold_str_accs[mname])), 4),
            "fold_sd_strict": round(float(np.std(cv5_fold_str_accs[mname], ddof=1)), 4),
            "dyadic_boot_relaxed": two_way_dyadic_bootstrap(cv5_acc_pairs, hr, facts, n_boot=2000, seed=0),
            "dyadic_boot_strict": two_way_dyadic_bootstrap(cv5_acc_pairs, hs, facts, n_boot=2000, seed=0),
            "rel_cluster_boot_relaxed": relation_cluster_bootstrap(cv5_acc_pairs, hr, facts, n_boot=2000, seed=0),
            "rel_cluster_boot_strict": relation_cluster_bootstrap(cv5_acc_pairs, hs, facts, n_boot=2000, seed=0),
            "breakdown_relaxed": breakdown_by_relation_and_pop(cv5_acc_pairs, hr, facts),
            "breakdown_strict": breakdown_by_relation_and_pop(cv5_acc_pairs, hs, facts),
            "retraction_rate": round(sum(cv5_has_ret[mname]) / max(len(cv5_acc_pairs), 1), 4),
            "kept_recipient_answer_rate": round(sum(cv5_kept_y[mname]) / max(len(cv5_acc_pairs), 1), 4),
            "hits_relaxed": hr,
            "hits_strict": hs,
        }

    summary = {
        "scope": "strict_two_model_qwen4_inkling",
        "direction": direction,
        "recipient_model": rec_id,
        "primary_variant_chosen_on_val": "Plan_A_Hyper" if use_A_primary else "Plan_B_Read",
        "elapsed_sec": round(time.time() - t_start, 1),
        "locked_layers": {
            "primary": {"donor": la_pri, "recipient": lb_pri, "patch_mode": pm_pri},
            "plan_B_read": {"donor": la_B, "recipient": lb_B, "val_relaxed": val_rel_B[(la_B, lb_B)], "val_strict": val_str_B[(la_B, lb_B)]},
            "plan_A_hyper": {"donor": la_A, "recipient": lb_A, "val_relaxed": val_rel_A[(la_A, lb_A)], "val_strict": val_str_A[(la_A, lb_A)]},
        },
        "sweep_stage1": {
            "gA": gA,
            "gB": gB,
            "self_val_by_lb": {str(k): v for k, v in self_val_by_lb.items()},
            "grid_B_top1_prefix": {f"{a},{b}": round(v, 4) for (a, b), v in grid_B_pref.items()},
            "grid_B_logodds": {f"{a},{b}": round(v, 4) for (a, b), v in grid_B_lo.items()},
            "grid_B_hs_and_bs_prefix": {f"{a},{b}": round(v, 4) for (a, b), v in grid_B_hsbs_pref.items()},
            "grid_A_top1_prefix": {f"{a},{b}": round(v, 4) for (a, b), v in grid_A_pref.items()},
            "grid_A_logodds": {f"{a},{b}": round(v, 4) for (a, b), v in grid_A_lo.items()},
            "stage2_top5_raw_B": [list(c) for c in top5_raw_B],
            "stage2_top5_sm_B": [list(c) for c in top5_sm_B],
            "stage2_top5_raw_A": [list(c) for c in top5_raw_A],
            "stage2_top5_sm_A": [list(c) for c in top5_sm_A],
            "val_gen_relaxed_B": {f"{a},{b}": v for (a, b), v in val_rel_B.items()},
            "val_gen_strict_B": {f"{a},{b}": v for (a, b), v in val_str_B.items()},
            "val_gen_relaxed_A": {f"{a},{b}": v for (a, b), v in val_rel_A.items()},
            "val_gen_strict_A": {f"{a},{b}": v for (a, b), v in val_str_A.items()},
        },
        "test_conditions": test_results,
        "cv5_cross_fitting": cv5_results,
    }
    RESULTS.mkdir(exist_ok=True)
    out_file = RESULTS / f"v3_full_{direction}.json"
    out_file.write_text(json.dumps(summary, indent=2))
    print(f"\n=== [v3 {direction.upper()}] SAVED COMPLETE RESULTS -> {out_file} ({summary['elapsed_sec']}s) ===", flush=True)
    return summary


# ==============================================================================
# Stage 5: --stage summarize
# ==============================================================================

def _build_condition_row(
    cval: dict,
    popqa_totals: dict[str, int],
    self_swap_rel_acc: float,
    self_swap_inj_acc: float,
    self_swap_popqa_acc: float,
    self_swap_str_acc: float,
) -> dict:
    """Compact publication-ready condition summary with PopQA-16, Manski & injective retention."""
    if "dyadic_boot_relaxed" not in cval:
        return cval
    brk_r = cval["breakdown_relaxed"]
    brk_s = cval["breakdown_strict"]
    pq_r = popqa_reweighted_and_manski(brk_r["per_relation"], popqa_totals, n_boot=2000, seed=0)
    pq_s = popqa_reweighted_and_manski(brk_s["per_relation"], popqa_totals, n_boot=2000, seed=1)
    acc_r = cval["dyadic_boot_relaxed"]["mean"]
    acc_s = cval["dyadic_boot_strict"]["mean"]
    inj_r = brk_r["injective_acc"]
    return {
        "depth_donor": cval.get("depth_donor"),
        "depth_recipient": cval.get("depth_recipient"),
        "patch_mode": cval.get("patch_mode"),
        "map_meta": cval.get("map_meta", {}),
        "relaxed": {
            "acc": acc_r,
            "dyadic_ci95": cval["dyadic_boot_relaxed"]["ci95"],
            "rel_cluster_micro_ci95": cval["rel_cluster_boot_relaxed"]["micro_ci95"],
            "rel_cluster_macro_ci95": cval["rel_cluster_boot_relaxed"]["macro_ci95"],
            "macro_acc": brk_r["macro_acc"],
            "injective_acc": inj_r,
            "categorical_acc": brk_r["categorical_acc"],
            "popqa16_reweighted": pq_r,
            "retention_micro": round(acc_r / max(self_swap_rel_acc, 1e-9), 4),
            "retention_injective": round(inj_r / max(self_swap_inj_acc, 1e-9), 4),
            "retention_popqa16": round(pq_r["reweighted_observed"] / max(self_swap_popqa_acc, 1e-9), 4),
        },
        "strict_noretract": {
            "acc": acc_s,
            "dyadic_ci95": cval["dyadic_boot_strict"]["ci95"],
            "rel_cluster_micro_ci95": cval["rel_cluster_boot_strict"]["micro_ci95"],
            "macro_acc": brk_s["macro_acc"],
            "injective_acc": brk_s["injective_acc"],
            "categorical_acc": brk_s["categorical_acc"],
            "popqa16_reweighted": pq_s,
            "retention_micro": round(acc_s / max(self_swap_str_acc, 1e-9), 4),
        },
        "retraction_rate": cval.get("retraction_rate"),
        "abstention_rate": cval.get("abstention_rate"),
        "kept_y_rate": cval.get("kept_recipient_answer_rate"),
        "abstention_stratification": cval.get("abstention_stratification"),
        "full_trace_donor_mention_rate": cval.get("full_trace_donor_mention_rate"),
        "full_trace_recip_mention_rate": cval.get("full_trace_recip_mention_rate"),
        "sample_generations": cval.get("sample_generations", [])[:8],
    }


def stage_summarize(n_boot: int = 10000) -> dict:
    facts = by_id()
    split = json.loads((DATA / "splits" / "v3_two_model.json").read_text())
    popqa_totals = split["meta"].get("popqa_totals") or dict(Counter(f["relation"] for f in facts.values()))
    test_pairs = [tuple(p) for p in split["test_pairs"]]

    master: dict[str, Any] = {
        "scope": "strict_two_model_qwen4_inkling",
        "split_meta": split["meta"],
        "extract_audits": {},
        "offline_geometry_highlights": None,
        "directions": {},
    }

    for slug in (QWEN4_SLUG, INKLING_SLUG):
        ep = RESULTS / f"v3_extract_{slug}.json"
        if ep.exists():
            ed = json.loads(ep.read_text())
            master["extract_audits"][slug] = {k: v for k, v in ed.items() if k != "dark_recipient_audit"}

    off_p = RESULTS / "v3_offline_geometry.json"
    if off_p.exists():
        off = json.loads(off_p.read_text())
        master["offline_geometry_highlights"] = {k: v for k, v in off.items() if not k.endswith("_grid")}

    for tag in ("q2i", "i2q"):
        fp = RESULTS / f"v3_full_{tag}.json"
        if not fp.exists():
            print(f"Skipping {tag} (missing {fp})", flush=True)
            continue
        res = json.loads(fp.read_text())
        tc = res["test_conditions"]
        ss = tc["self_swap_full"]
        ss_rel = ss["dyadic_boot_relaxed"]["mean"]
        ss_str = ss["dyadic_boot_strict"]["mean"]
        ss_inj = ss["breakdown_relaxed"]["injective_acc"]
        ss_pq = popqa_reweighted_and_manski(ss["breakdown_relaxed"]["per_relation"], popqa_totals, n_boot=2000, seed=0)["reweighted_observed"]

        # Define strictly rank-matched paired contrast pairs `(name, cond_a, cond_b, pairs_override)`
        dark_pairs = [tuple(p) for p in (split["dark_q_to_i"] if tag == "q2i" else split["dark_i_to_q"])]
        alt_name = "planA" if res["primary_variant_chosen_on_val"] == "Plan_B_Read" else "planB"
        contrast_specs: list[tuple[str, str, str, list[tuple[int, int]]]] = [
            ("full_iso_minus_random_full", "ladder_full__pure_isometric_sR", "control_random_rotation__full", test_pairs),
            ("full_iso_minus_shuffled_full", "ladder_full__pure_isometric_sR", "control_shuffled_rotation__full", test_pairs),
            ("full_std_keep_minus_random_full", "ladder_full__sR_plus_stream_std_outlier_keep", "control_random_rotation__full", test_pairs),
            ("full_std_keep_minus_centroid_full", "ladder_full__sR_plus_stream_std_outlier_keep", "control_relation_centroid__full", test_pairs),
            ("full_std_keep_minus_knn5_full", "ladder_full__sR_plus_stream_std_outlier_keep", "control_knn5_subcluster_centroid__full", test_pairs),
            ("full_std_keep_minus_mknn_unconstrained_full", "ladder_full__sR_plus_stream_std_outlier_keep", "mknn_unconstrained__full", test_pairs),
            ("full_std_keep_minus_mknn_writeable_full", "ladder_full__sR_plus_stream_std_outlier_keep", "mknn_writeable_constrained__full", test_pairs),
            ("pca256_std_keep_minus_random_pca256", "ladder_pca256__sR_plus_stream_std_outlier_keep", "control_random_rotation__pca256", test_pairs),
            ("pca256_std_keep_minus_mknn_unconstrained_pca256", "ladder_pca256__sR_plus_stream_std_outlier_keep", "mknn_unconstrained__pca256", test_pairs),
            ("full_minus_pca256_primary", "ladder_full__sR_plus_stream_std_outlier_keep", "ladder_pca256__sR_plus_stream_std_outlier_keep", test_pairs),
            ("ridge_minus_pure_isometric_sR", "ceiling_cv_ridge", "ladder_full__pure_isometric_sR", test_pairs),
            ("ridge_minus_std_keep_full", "ceiling_cv_ridge", "ladder_full__sR_plus_stream_std_outlier_keep", test_pairs),
            ("std_keep_full_minus_layer0_static", "ladder_full__sR_plus_stream_std_outlier_keep", "baseline_layer0_static_procrustes", test_pairs),
            ("primary_minus_alt_full", "ladder_full__sR_plus_stream_std_outlier_keep", f"alt_{alt_name}_full__sR_plus_stream_std_outlier_keep", test_pairs),
            ("primary_minus_alt_pca256", "ladder_pca256__sR_plus_stream_std_outlier_keep", f"alt_{alt_name}_pca256__sR_plus_stream_std_outlier_keep", test_pairs),
            ("stream_std_minus_pure_iso_full", "ladder_full__sR_plus_stream_std", "ladder_full__pure_isometric_sR", test_pairs),
            ("outlier_mean_minus_pure_iso_full", "ladder_full__sR_plus_outlier_mean", "ladder_full__pure_isometric_sR", test_pairs),
            ("cross_rel_typed_minus_neutral_full", "cross_rel_typed__full", "cross_rel_type_neutral__full", test_pairs),
            ("dark_rescue_minus_centroid_null", "dark_memory_rescue__full", "dark_memory_centroid_null__full", dark_pairs),
            ("dark_rescue_minus_random_null", "dark_memory_rescue__full", "dark_memory_random_null__full", dark_pairs),
        ]
        if tag == "q2i":
            lb_p = res["locked_layers"]["primary"]["recipient"]
            contrast_specs.extend([
                ("full_state_minus_hs_and_bs_transfer", f"inkling_carrier_d{lb_p}__full_state__transfer", f"inkling_carrier_d{lb_p}__hs_and_bs__transfer", test_pairs),
                ("alt_planA_stream_std_minus_pure_iso", "alt_planA_full__sR_plus_stream_std", "alt_planA_full__pure_isometric_sR", test_pairs),
                ("alt_planA_full_minus_pca256", "alt_planA_full__sR_plus_stream_std_outlier_keep", "alt_planA_pca256__sR_plus_stream_std_outlier_keep", test_pairs),
            ])
        else:
            contrast_specs.extend([
                ("ple_swap_pos12_minus_base_transfer", "transfer_ple_swap_pos12", "ladder_full__sR_plus_stream_std_outlier_keep", test_pairs),
                ("ple_swap_pos12_minus_base_self", "self_swap_ple_swap_pos12", "self_swap_full", test_pairs),
                ("ple_zero_pos1_minus_base_self", "self_swap_ple_zero_pos1", "self_swap_full", test_pairs),
                ("read_v_donor_minus_read_avg", "inkling_unavg_read_v_donor__full", "ladder_full__sR_plus_stream_std_outlier_keep", test_pairs),
            ])

        contrasts_rel, boots_rel = {}, {}
        contrasts_str, boots_str = {}, {}
        for cname, ca, cb, cpairs in contrast_specs:
            if ca not in tc or cb not in tc:
                continue
            if "hits_relaxed" not in tc[ca] or "hits_relaxed" not in tc[cb]:
                continue
            if len(tc[ca]["hits_relaxed"]) != len(cpairs) or len(tc[cb]["hits_relaxed"]) != len(cpairs):
                continue
            sr, br = paired_dyadic_bootstrap_diff(cpairs, tc[ca]["hits_relaxed"], tc[cb]["hits_relaxed"], facts, n_boot=n_boot, seed=0)
            ss_c, bs = paired_dyadic_bootstrap_diff(cpairs, tc[ca]["hits_strict"], tc[cb]["hits_strict"], facts, n_boot=n_boot, seed=0)
            contrasts_rel[cname], boots_rel[cname] = sr, br
            contrasts_str[cname], boots_str[cname] = ss_c, bs

        # Also check retraction-rate reduction from `decode_mask_early_kv` on q2i
        retraction_contrast = None
        if tag == "q2i" and "decode_mask_early_kv__full_state" in tc and "ladder_full__sR_plus_stream_std_outlier_keep" in tc:
            rc_s, _ = paired_dyadic_bootstrap_diff(
                test_pairs,
                tc["decode_mask_early_kv__full_state"]["has_retraction"],
                tc["ladder_full__sR_plus_stream_std_outlier_keep"]["has_retraction"],
                facts, n_boot=n_boot, seed=0,
            )
            retraction_contrast = rc_s

        contrasts_rel_holm = apply_holm_bonferroni(contrasts_rel, boots_rel, alpha=0.05)
        contrasts_str_holm = apply_holm_bonferroni(contrasts_str, boots_str, alpha=0.05)

        # CV5 summary + paired contrasts on N ≈ 1,200 pooled out-of-fold swaps
        cv5 = res.get("cv5_cross_fitting", {})
        cv5_summary = {}
        if cv5 and "methods" in cv5:
            cv5_pairs = [tuple(p) for p in cv5["pairs"]]
            cm = cv5["methods"]
            ss_cv_rel = cm["cv5_self_swap_full"]["dyadic_boot_relaxed"]["mean"]
            ss_cv_str = cm["cv5_self_swap_full"]["dyadic_boot_strict"]["mean"]
            ss_cv_inj = cm["cv5_self_swap_full"]["breakdown_relaxed"]["injective_acc"]
            ss_cv_pq = popqa_reweighted_and_manski(cm["cv5_self_swap_full"]["breakdown_relaxed"]["per_relation"], popqa_totals, n_boot=2000, seed=0)["reweighted_observed"]
            cv5_summary["n_total_pairs"] = len(cv5_pairs)
            cv5_summary["methods"] = {
                mname: {
                    "fold_mean_relaxed": mv["fold_mean_relaxed"],
                    "fold_sd_relaxed": mv["fold_sd_relaxed"],
                    "fold_accs_relaxed": mv["fold_accs_relaxed"],
                    "fold_mean_strict": mv["fold_mean_strict"],
                    "fold_sd_strict": mv["fold_sd_strict"],
                    **_build_condition_row(mv, popqa_totals, ss_cv_rel, ss_cv_inj, ss_cv_pq, ss_cv_str),
                }
                for mname, mv in cm.items()
            }
            cv5_c_rel, cv5_b_rel = {}, {}
            for cname, ma, mb in (
                ("cv5_iso_minus_random", "cv5_pure_isometric_sR", "cv5_control_random_rotation"),
                ("cv5_std_keep_minus_random", "cv5_sR_plus_stream_std_outlier_keep", "cv5_control_random_rotation"),
                ("cv5_ridge_minus_iso", "cv5_ceiling_cv_ridge", "cv5_pure_isometric_sR"),
                ("cv5_ridge_minus_std_keep", "cv5_ceiling_cv_ridge", "cv5_sR_plus_stream_std_outlier_keep"),
                ("cv5_std_keep_minus_iso", "cv5_sR_plus_stream_std_outlier_keep", "cv5_pure_isometric_sR"),
            ):
                sr, br = paired_dyadic_bootstrap_diff(cv5_pairs, cm[ma]["hits_relaxed"], cm[mb]["hits_relaxed"], facts, n_boot=n_boot, seed=0)
                cv5_c_rel[cname], cv5_b_rel[cname] = sr, br
            cv5_summary["paired_contrasts_relaxed_holm"] = apply_holm_bonferroni(cv5_c_rel, cv5_b_rel, alpha=0.05)

        cond_table = {
            cname: _build_condition_row(cval, popqa_totals, ss_rel, ss_inj, ss_pq, ss_str)
            for cname, cval in tc.items()
        }
        master["directions"][tag] = {
            "primary_variant_chosen_on_val": res["primary_variant_chosen_on_val"],
            "locked_layers": res["locked_layers"],
            "paired_contrasts_relaxed_holm": contrasts_rel_holm,
            "paired_contrasts_strict_holm": contrasts_str_holm,
            "decode_mask_early_kv_retraction_diff": retraction_contrast,
            "cv5_cross_fitting_summary": cv5_summary,
            "conditions": cond_table,
        }

    RESULTS.mkdir(exist_ok=True)
    out_p = RESULTS / "v3_master_summary.json"
    out_p.write_text(json.dumps(master, indent=2))
    print(f"Wrote v3 master summary -> {out_p}", flush=True)
    return master


# ==============================================================================
# CLI Entry Point
# ==============================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="Plato's Key v3 Two-Model Protocol Suite (Qwen4 <-> Inkling2)")
    ap.add_argument("--stage", required=True, choices=["split", "extract", "offline", "eval", "summarize"])
    ap.add_argument("--model", default="qwen4", help="For --stage extract: qwen4 | inkling | HF model id")
    ap.add_argument("--direction", default="q2i", choices=["q2i", "i2q"], help="For --stage eval")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=10000, help="Bootstrap replicates for --stage summarize")
    args = ap.parse_args()

    if args.stage == "split":
        stage_split(seed=args.seed)
    elif args.stage == "extract":
        stage_extract(args.model, batch_size=args.batch_size)
    elif args.stage == "offline":
        stage_offline()
    elif args.stage == "eval":
        stage_eval(args.direction, batch_size=args.batch_size)
    elif args.stage == "summarize":
        stage_summarize(n_boot=args.n_boot)


if __name__ == "__main__":
    main()
