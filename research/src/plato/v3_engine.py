"""Production v3 engine for strict two-model Plato's Key evaluation: Qwen4-35B-A3B-FP8 <-> Inkling-2-Mini.

Zero multi-model routing / zero intermediate bridge models.
Fixes every v2 mechanistic & protocol defect:
- Clean punctuation/markdown-normalized relaxed & strict_noretract scoring (fixing `:\\n\\nDakar` false negatives).
- Strictly in-train group-CV global scale estimation (`fit_procrustes_v3`), explicit `pca_k` rank assertions,
  recalibrated rank-matched random maps (`make_random_map_v3`), fast dual CV-Ridge (`fit_ridge_v3`),
  and regularized Reduced-Rank Regression (`fit_rrr_cca_v3`) all unified under `apply_map_v3`.
- Left-pad-corrected `position_ids` everywhere + length-sorted prefix caching (`prepare_recipient_prefix_batches`).
- Full 40-layer Qwen4 FP8 weight/scale audit (`audit_fp8_all_layers`) and bit-exact own-key identity verification
  (`verify_own_key_identity`).
- Inkling carrier ablation (`hidden_only`, `hs_and_curr_bs`, `hs_and_bs`, `pre_loop_only`, `full_state`,
  `read_v_only`, `matched_bank_self`) + unaveraged `read_v` capture + `embed_l0` static baseline capture.
- Qwen4 counterfactual donor PLE swapping across `cfg.ple_layer_ids` at `pos + (1, 2)`, non-strawman
  `read_attn_and_mlp`, decode-time early-KV subject masking (`mask_early_kv_at_subj`), ecological
  `natural_qa` / `chat_think` modes, and top-k MoE router Jaccard auditing (`compute_moe_router_jaccard`).
"""
from __future__ import annotations

import copy
import os
import random
import re
import time
from collections import defaultdict
from dataclasses import dataclass, field

os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

import torch
import torch.nn.functional as F

from .lm import is_correct, norm, pick_device, text_model


# ------------------------------------------------------------------ Clean Answer Scoring
_ABSTENTION_RE = re.compile(
    r"^(?:[_\-\.\u2026\?\s:]*$|"
    r"(?:[_\u2026]{1,}|\.{3,}|\[[^\]]*\]|"
    r"don['’]t know|do not know|i['’]?m not sure|i am not sure|not sure|"
    r"unknown|n/a|cannot (?:be )?determin|unable to|no information|"
    r"an? (?:author|person|city|country|film|director|composer|writer|place) whose name i don['’]t know))",
    re.IGNORECASE,
)
_RETRACTION_RE = re.compile(
    r"\b(wait|actually|sorry|correction|corrected|not)\b",
    re.IGNORECASE,
)
_MULTI_OPT_LIST_RE = re.compile(
    r"(?:,\s*[^,]{1,32}(?:,\s*(?:and|or)\b|\s+(?:and|or)\b)|"
    r"\b(?:blend of|mix of|combination of|either\s+\S+\s+or|both\s+\S+\s+and)\b)",
    re.IGNORECASE,
)
_SENT_SPLIT_RE = re.compile(
    r"(?<!\b[A-Z])(?<!\bMr)(?<!\bMs)(?<!\bDr)(?<!\bSt)(?<!\bJr)(?<!\bSr)(?<!\bMt)"
    r"\.(?:\s+|$)|[;!\?]+(?:\s+|$)|\s+[—–-]{1,2}\s+"
)


def _strip_think_prefix(gen: str) -> tuple[str, bool]:
    """Return (text_for_scoring, truncated_inside_think)."""
    s = gen or ""
    if "</think>" in s:
        return s.split("</think>", 1)[1], False
    if "<think>" in s:
        return "", True
    if "<|content_thought|>" in s:
        if "<|content_text|>" in s:
            return s.split("<|content_text|>", 1)[1], False
        return "", True
    return s, False


def _strip_leading_decor(text: str) -> str:
    """Strip leading whitespace, colons, bullets, quotes, and markdown delimiters."""
    s = re.sub(r"^[\s:\-\*\u2022>\"'`#]+", "", text)
    s = re.sub(r"\*\*([^*]+)\*\*", r"\1", s)
    s = re.sub(r"__([^_]+)__", r"\1", s)
    s = re.sub(r"(?<!\w)\*([^*]+)\*(?!\w)", r"\1", s)
    return s.strip()


def _norm_clean(text: str) -> str:
    t = _strip_leading_decor(text)
    t = norm(t)
    t = re.sub(r"[^a-z0-9\s]", " ", t.lower())
    return re.sub(r"\s+", " ", t).strip()


def _word_boundary_match(alias_norm: str, target_norm: str) -> bool:
    if not alias_norm or not target_norm:
        return False
    return bool(re.search(rf"(?<![a-z0-9]){re.escape(alias_norm)}(?![a-z0-9])", target_norm))


def is_correct_clean(gen: str, answers: list[str]) -> dict:
    """Clean, retraction-aware answer scorer fixing `:\\n\\nDakar` false negatives and hedged-list false positives."""
    raw = gen or ""
    after_think, truncated_think = _strip_think_prefix(raw)
    if truncated_think:
        return {
            "relaxed": False,
            "strict_noretract": False,
            "has_retraction": False,
            "is_abstention": True,
        }

    # Detect abstention on first non-empty line after stripping leading whitespace/colons (keeping underscores/ellipses)
    stripped_ws = re.sub(r"^[\s:]+", "", after_think).strip()
    raw_first_line = stripped_ws.split("\n", 1)[0].strip() if stripped_ws else ""
    is_abst = bool(not stripped_ws or _ABSTENTION_RE.match(raw_first_line))

    cleaned = _strip_leading_decor(after_think)
    if not cleaned:
        return {
            "relaxed": False,
            "strict_noretract": False,
            "has_retraction": False,
            "is_abstention": True,
        }

    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    first_line = _strip_leading_decor(lines[0]) if lines else ""
    rest_lines = "\n".join(lines[1:]) if len(lines) > 1 else ""

    m_split = _SENT_SPLIT_RE.search(first_line)
    if m_split:
        first_clause = first_line[: m_split.start()].strip()
        tail_in_line = first_line[m_split.end() :].strip()
    else:
        first_clause = first_line
        tail_in_line = ""

    remainder = " ".join(p for p in (tail_in_line, rest_lines) if p).strip()
    has_retraction = bool(remainder and _RETRACTION_RE.search(remainder))

    norm_first_line = _norm_clean(first_line)
    norm_first_clause = _norm_clean(first_clause)

    relaxed_hit = False
    strict_hit = False

    if not is_abst:
        for ans in answers:
            na = _norm_clean(ans)
            if not na:
                continue
            if _word_boundary_match(na, norm_first_line):
                relaxed_hit = True
            if _word_boundary_match(na, norm_first_clause):
                ans_has_comma = "," in ans
                is_multi_list = False
                if not ans_has_comma:
                    if _MULTI_OPT_LIST_RE.search(first_clause):
                        is_multi_list = True
                    elif first_clause.count(",") >= 2 and not norm_first_clause.startswith(na):
                        is_multi_list = True
                if not has_retraction and not is_multi_list:
                    strict_hit = True

    return {
        "relaxed": bool(relaxed_hit),
        "strict_noretract": bool(strict_hit),
        "has_retraction": bool(has_retraction),
        "is_abstention": bool(is_abst),
    }


# ------------------------------------------------------------------ Natural Q&A Templates
NATURAL_QA_TEMPLATES: dict[str, str] = {
    "capital": "What is the capital of {s}? Answer concisely with the entity name only.",
    "capital of": "What country, state, or region is {s} the capital of? Answer concisely with the entity name only.",
    "country": "What country is {s} located in? Answer concisely with the entity name only.",
    "place of birth": "What city was {s} born in? Answer concisely with the city name only.",
    "occupation": "What is the occupation of {s}? Answer concisely with the occupation only.",
    "father": "Who is the father of {s}? Answer concisely with the name only.",
    "mother": "Who is the mother of {s}? Answer concisely with the name only.",
    "director": "Who directed {s}? Answer concisely with the name only.",
    "producer": "Who produced {s}? Answer concisely with the name only.",
    "screenwriter": "Who wrote the screenplay for {s}? Answer concisely with the name only.",
    "composer": "Who composed the music for {s}? Answer concisely with the name only.",
    "genre": "What genre is {s}? Answer concisely with the genre only.",
    "author": "Who is the author of {s}? Answer concisely with the name only.",
    "color": "What color is {s}? Answer concisely with the color only.",
    "religion": "What religion is {s} associated with? Answer concisely with the religion only.",
    "sport": "What sport is {s} associated with? Answer concisely with the sport only.",
}


def fact_to_qa(fact: dict) -> tuple[str, int, int]:
    """Convert a PopQA fact dict into a concise natural question preserving exact subject character span."""
    subj = fact["subject"]
    if fact.get("qa_prompt"):
        qa = fact["qa_prompt"]
        idx = qa.find(subj)
        if idx >= 0:
            return qa, idx, idx + len(subj)
    rel = fact.get("relation", "")
    tmpl = NATURAL_QA_TEMPLATES.get(rel)
    if tmpl is not None:
        st = tmpl.index("{s}")
        qa = tmpl.format(s=subj)
        return qa, st, st + len(subj)
    # Generic fallback preserving subject span
    prompt = fact["prompt"]
    qa = f"Complete this fact concisely with the entity name only: {prompt}"
    lo, hi = fact["subj_span"]
    off = len("Complete this fact concisely with the entity name only: ")
    return qa, off + lo, off + hi


# ------------------------------------------------------------------ Procrustes, Ridge, RRR & Geometry
def outlier_dims(Z: torch.Tensor, ratio: float = 20.0) -> torch.Tensor:
    if not ratio or ratio <= 0:
        return torch.zeros(Z.shape[1], dtype=torch.bool, device=Z.device)
    sd = Z.std(0)
    return sd > ratio * sd.median()


def _make_group_folds(
    n: int,
    subject_groups: list[str] | None,
    n_cv_folds: int = 5,
    seed: int = 0,
) -> list[tuple[list[int], list[int]]]:
    """Deterministic subject-group-disjoint K-fold split over `range(n)`."""
    if n < 2:
        return []
    by_grp: dict[str, list[int]] = defaultdict(list)
    if subject_groups is None:
        for i in range(n):
            by_grp[str(i)].append(i)
    else:
        assert len(subject_groups) == n, f"len(subject_groups)={len(subject_groups)} != n={n}"
        for i, g in enumerate(subject_groups):
            by_grp[str(g)].append(i)

    grps = sorted(by_grp.keys())
    k = min(max(int(n_cv_folds), 2), len(grps))
    if k < 2:
        # Degenerate single group: fall back to row-level 2-fold
        mid = n // 2
        idx_all = list(range(n))
        return [(idx_all[mid:], idx_all[:mid]), (idx_all[:mid], idx_all[mid:])]

    rng = random.Random(seed)
    rng.shuffle(grps)
    # Largest-first bin packing keeps fold sizes balanced
    grps.sort(key=lambda g: len(by_grp[g]), reverse=True)
    bins: list[list[int]] = [[] for _ in range(k)]
    for g in grps:
        smallest = min(range(k), key=lambda bi: len(bins[bi]))
        bins[smallest].extend(by_grp[g])

    folds = []
    for fi in range(k):
        va_idx = sorted(bins[fi])
        tr_idx = sorted(i for bj in range(k) if bj != fi for i in bins[bj])
        if tr_idx and va_idx:
            folds.append((tr_idx, va_idx))
    return folds


def _preprocess_pair(
    ZA: torch.Tensor,
    ZB: torch.Tensor,
    stream_standardize_A: int | None = None,
    stream_standardize_B: int | None = None,
    outlier_ratio: float = 0.0,
    fixed_kA: torch.Tensor | None = None,
    fixed_kB: torch.Tensor | None = None,
):
    ZA = ZA.float()
    ZB = ZB.float()
    muA = ZA.mean(0)
    muB = ZB.mean(0)
    Ac_full = ZA - muA
    Bc_full = ZB - muB

    scaleA = torch.ones(ZA.shape[1], dtype=torch.float32, device=ZA.device)
    scaleB = torch.ones(ZB.shape[1], dtype=torch.float32, device=ZB.device)
    if stream_standardize_A and stream_standardize_A > 1:
        assert ZA.shape[1] % stream_standardize_A == 0
        w = ZA.shape[1] // stream_standardize_A
        rmsA = Ac_full.view(len(ZA), stream_standardize_A, w).pow(2).mean(dim=(0, 2)).sqrt().clamp_min(1e-6)
        scaleA = rmsA.repeat_interleave(w)
        Ac_full = Ac_full / scaleA
    if stream_standardize_B and stream_standardize_B > 1:
        assert ZB.shape[1] % stream_standardize_B == 0
        w = ZB.shape[1] // stream_standardize_B
        rmsB = Bc_full.view(len(ZB), stream_standardize_B, w).pow(2).mean(dim=(0, 2)).sqrt().clamp_min(1e-6)
        scaleB = rmsB.repeat_interleave(w)
        Bc_full = Bc_full / scaleB

    kA = fixed_kA.to(dtype=torch.bool, device=ZA.device) if fixed_kA is not None else ~outlier_dims(Ac_full, outlier_ratio)
    kB = fixed_kB.to(dtype=torch.bool, device=ZB.device) if fixed_kB is not None else ~outlier_dims(Bc_full, outlier_ratio)
    Ac = Ac_full[:, kA]
    Bc = Bc_full[:, kB]
    return muA, muB, scaleA, scaleB, kA, kB, Ac, Bc


def _fit_orthogonal_matrix(Ac: torch.Tensor, Bc: torch.Tensor, pca_k: int | None) -> tuple[torch.Tensor, torch.Tensor, int]:
    if pca_k is not None:
        _, _, VhA = torch.linalg.svd(Ac, full_matrices=False)
        _, _, VhB = torch.linalg.svd(Bc, full_matrices=False)
        PA = VhA[:pca_k].T
        PB = VhB[:pca_k].T
        YA = Ac @ PA
        YB = Bc @ PB
        U, S, Vh = torch.linalg.svd(YB.T @ YA, full_matrices=False)
        Q = U @ Vh
        R = PB @ Q @ PA.T
        eff_rank = int(pca_k)
        return R, S, eff_rank
    # Fast exact thin-QR SVD when N < min(dA, dB): Bc.T @ Ac = Q_B (R_B @ R_A.T) Q_A.T
    if Ac.shape[0] < min(Ac.shape[1], Bc.shape[1]):
        QA, RA = torch.linalg.qr(Ac.T, mode="reduced")  # [dA, N], [N, N]
        QB, RB = torch.linalg.qr(Bc.T, mode="reduced")  # [dB, N], [N, N]
        U_s, S, Vh_s = torch.linalg.svd(RB @ RA.T, full_matrices=False)
        pos_sv = S > (1e-4 * S[0].clamp_min(1e-12))
        U_pos = QB @ U_s[:, pos_sv]
        V_pos = QA @ Vh_s[pos_sv, :].T
        R = U_pos @ V_pos.T
        eff_rank = int(pos_sv.sum().item())
        return R, S, eff_rank
    U, S, Vh = torch.linalg.svd(Bc.T @ Ac, full_matrices=False)
    pos_sv = S > (1e-4 * S[0].clamp_min(1e-12))
    R = U[:, pos_sv] @ Vh[pos_sv, :]
    eff_rank = int(pos_sv.sum().item())
    return R, S, eff_rank


def fit_procrustes_v3(
    ZA: torch.Tensor,
    ZB: torch.Tensor,
    pca_k: int | None = None,
    outlier_ratio: float = 0.0,
    fill: str = "mean",
    stream_standardize_A: int | None = None,
    stream_standardize_B: int | None = None,
    subject_groups: list[str] | None = None,
    n_cv_folds: int = 5,
    fixed_kA: torch.Tensor | None = None,
    fixed_kB: torch.Tensor | None = None,
) -> dict:
    """Closed-form orthogonal Procrustes with zero val-leakage: fits global scale `s` via subject-disjoint inner CV."""
    assert fill in ("mean", "keep", "zero"), f"Unsupported fill={fill}"
    ZA = ZA.float()
    ZB = ZB.float()
    muA, muB, scaleA, scaleB, kA, kB, Ac, Bc = _preprocess_pair(
        ZA,
        ZB,
        stream_standardize_A=stream_standardize_A,
        stream_standardize_B=stream_standardize_B,
        outlier_ratio=outlier_ratio,
        fixed_kA=fixed_kA,
        fixed_kB=fixed_kB,
    )

    if pca_k is not None:
        max_rank = min(Ac.shape[1], Bc.shape[1], Ac.shape[0] - 1)
        assert pca_k < max_rank, (
            f"pca_k={pca_k} must be strictly < min(dA={Ac.shape[1]}, dB={Bc.shape[1]}, N-1={Ac.shape[0]-1})={max_rank}; "
            "silent fallback to full-SVD is forbidden in v3."
        )

    R, S, eff_rank = _fit_orthogonal_matrix(Ac, Bc, pca_k)

    # Strictly in-train group-CV estimation of global scale `s`
    folds = _make_group_folds(len(ZA), subject_groups, n_cv_folds=n_cv_folds, seed=0)
    if folds:
        sum_b_sq = 0.0
        sum_p_sq = 0.0
        for tr_idx, va_idx in folds:
            tr_t = torch.tensor(tr_idx, dtype=torch.long, device=ZA.device)
            va_t = torch.tensor(va_idx, dtype=torch.long, device=ZA.device)
            muA_f, muB_f, scA_f, scB_f, kA_f, kB_f, Ac_f, Bc_f = _preprocess_pair(
                ZA[tr_t],
                ZB[tr_t],
                stream_standardize_A=stream_standardize_A,
                stream_standardize_B=stream_standardize_B,
                outlier_ratio=outlier_ratio,
                fixed_kA=fixed_kA,
                fixed_kB=fixed_kB,
            )
            k_fold = pca_k
            if k_fold is not None:
                max_f = min(Ac_f.shape[1], Bc_f.shape[1], Ac_f.shape[0] - 1)
                if k_fold >= max_f:
                    k_fold = max(1, max_f - 1)
            R_f, _, _ = _fit_orthogonal_matrix(Ac_f, Bc_f, k_fold)
            Av_f = ((ZA[va_t] - muA_f) / scA_f)[:, kA_f]
            Bv_f = ((ZB[va_t] - muB_f) / scB_f)[:, kB_f]
            proj_f = Av_f @ R_f.T
            sum_b_sq += float(Bv_f.pow(2).sum().item())
            sum_p_sq += float(proj_f.pow(2).sum().item())
        s = float((sum_b_sq / max(sum_p_sq, 1e-18)) ** 0.5)
        scale_mode = f"train_cv{len(folds)}_projected"
    else:
        proj = Ac @ R.T
        s = float((Bc.norm() / proj.norm().clamp_min(1e-9)).item())
        scale_mode = "train_projected"

    return {
        "map_type": "procrustes",
        "muA": muA,
        "muB": muB,
        "scaleA": scaleA,
        "scaleB": scaleB,
        "kA": kA,
        "kB": kB,
        "R": R,
        "s": s,
        "effective_rank": eff_rank,
        "sv_top10": [round(float(x), 6) for x in S[:10].tolist()],
        "scale_mode": scale_mode,
        "fill": fill,
        "pca_k": pca_k,
        "stream_std_A": stream_standardize_A,
        "stream_std_B": stream_standardize_B,
        "n_outA": int((~kA).sum().item()),
        "n_outB": int((~kB).sum().item()),
    }


def make_random_map_v3(m: dict, ZA_tr: torch.Tensor, ZB_tr: torch.Tensor, seed: int = 0) -> dict:
    """Build rank-matched random semi-orthogonal rotation AND recalibrate scale `s` on `(ZA_tr, ZB_tr)`."""
    mat_ref = m["R"] if "R" in m else m["W"]
    dB_k, dA_k = mat_ref.shape
    rank = int(m["pca_k"]) if m.get("pca_k") is not None else int(m.get("effective_rank", min(dB_k, dA_k)))
    rank = max(1, min(rank, dB_k, dA_k))

    g = torch.Generator(device="cpu").manual_seed(seed)
    U1, _ = torch.linalg.qr(torch.randn(dB_k, rank, generator=g), mode="reduced")
    U2, _ = torch.linalg.qr(torch.randn(dA_k, rank, generator=g), mode="reduced")
    R_rnd = (U1 @ U2.T).to(device=mat_ref.device, dtype=torch.float32)

    Ac = ((ZA_tr.float().to(mat_ref.device) - m["muA"]) / m["scaleA"])[:, m["kA"]]
    Bc = ((ZB_tr.float().to(mat_ref.device) - m["muB"]) / m["scaleB"])[:, m["kB"]]
    proj = Ac @ R_rnd.T
    s_rnd = float((Bc.norm() / proj.norm().clamp_min(1e-9)).item())

    out = {**m}
    out.pop("W", None)
    out.update(
        {
            "map_type": "procrustes_random",
            "R": R_rnd,
            "s": s_rnd,
            "effective_rank": rank,
            "scale_mode": "random_recalibrated",
        }
    )
    return out


def _fast_lowrank_svdvals(C_T: torch.Tensor, Ac: torch.Tensor) -> torch.Tensor:
    """Exact nonzero singular values of W = C_T @ Ac (shape [dB, dA]) via thin QR in O(N^2 (dA + dB))."""
    _, R_A = torch.linalg.qr(Ac.T, mode="reduced")  # [N, N]
    _, R_B = torch.linalg.qr(C_T, mode="reduced")   # [N, N]
    return torch.linalg.svdvals(R_B @ R_A.T)


def fit_ridge_v3(
    ZA: torch.Tensor,
    ZB: torch.Tensor,
    alphas: tuple[float, ...] = (1.0, 10.0, 100.0, 500.0, 2000.0, 10000.0),
    stream_standardize_A: int | None = None,
    stream_standardize_B: int | None = None,
    subject_groups: list[str] | None = None,
    n_cv_folds: int = 5,
) -> dict:
    """Fast dual/Woodbury closed-form Ridge with 5-fold subject-group CV alpha selection & SV spectrum audit."""
    ZA = ZA.float()
    ZB = ZB.float()
    folds = _make_group_folds(len(ZA), subject_groups, n_cv_folds=n_cv_folds, seed=0)

    mse_acc = {float(a): 0.0 for a in alphas}
    total_elems = 0
    for tr_idx, va_idx in folds:
        tr_t = torch.tensor(tr_idx, dtype=torch.long, device=ZA.device)
        va_t = torch.tensor(va_idx, dtype=torch.long, device=ZA.device)
        muA_f, muB_f, scA_f, scB_f, _, _, Ac_tr, Bc_tr = _preprocess_pair(
            ZA[tr_t],
            ZB[tr_t],
            stream_standardize_A=stream_standardize_A,
            stream_standardize_B=stream_standardize_B,
            outlier_ratio=0.0,
        )
        Ac_va = (ZA[va_t] - muA_f) / scA_f
        ZB_va = ZB[va_t]

        K_tr = Ac_tr @ Ac_tr.T
        eigvals, Q = torch.linalg.eigh(K_tr)
        eigvals = eigvals.clamp_min(0.0)
        QtB = Q.T @ Bc_tr
        KvaQ = (Ac_va @ Ac_tr.T) @ Q
        total_elems += int(ZB_va.numel())
        for a in alphas:
            af = float(a)
            pred_std = (KvaQ / (eigvals.unsqueeze(0) + af)) @ QtB
            pred_raw = muB_f + pred_std * scB_f
            mse_acc[af] += float((pred_raw - ZB_va).pow(2).sum().item())

    cv_mse = {af: (val / max(total_elems, 1)) for af, val in mse_acc.items()}
    best_alpha = min(cv_mse.keys(), key=lambda a: cv_mse[a])

    muA, muB, scaleA, scaleB, kA, kB, Ac, Bc = _preprocess_pair(
        ZA,
        ZB,
        stream_standardize_A=stream_standardize_A,
        stream_standardize_B=stream_standardize_B,
        outlier_ratio=0.0,
    )
    N = Ac.shape[0]
    K = Ac @ Ac.T
    K_reg = K + best_alpha * torch.eye(N, dtype=torch.float32, device=ZA.device)
    C = torch.linalg.solve(K_reg, Bc)  # [N, dB]
    W = C.T @ Ac                       # [dB, dA]

    sv_all = _fast_lowrank_svdvals(C.T, Ac)
    pos = sv_all[sv_all > 1e-4 * sv_all[0].clamp_min(1e-12)]
    m_pos = len(pos)
    if m_pos >= 2:
        i10 = min(int(0.10 * m_pos), m_pos - 1)
        i90 = min(max(int(0.90 * m_pos), i10), m_pos - 1)
        p10_p90 = float((pos[i10] / pos[i90].clamp_min(1e-12)).item())
    else:
        p10_p90 = 1.0
    top20_den = sv_all[min(19, len(sv_all) - 1)].clamp_min(1e-12)
    stable_rank = float((sv_all.pow(2).sum() / sv_all[0].pow(2).clamp_min(1e-12)).item())

    return {
        "map_type": "ridge",
        "muA": muA,
        "muB": muB,
        "scaleA": scaleA,
        "scaleB": scaleB,
        "kA": kA,
        "kB": kB,
        "W": W,
        "s": 1.0,
        "best_alpha": float(best_alpha),
        "cv_mse_by_alpha": {str(a): round(v, 6) for a, v in cv_mse.items()},
        "sv_top20": [round(float(x), 6) for x in sv_all[:20].tolist()],
        "sv_top10": [round(float(x), 6) for x in sv_all[:10].tolist()],
        "sv_p10_p90_ratio": round(p10_p90, 4),
        "sv_1_over_20_ratio": round(float((sv_all[0] / top20_den).item()), 4),
        "effective_cond": round(p10_p90, 4),
        "stable_rank": round(stable_rank, 2),
        "effective_rank": int(m_pos),
        "scale_mode": "ridge_dual_exact",
        "fill": "mean",
        "pca_k": None,
        "stream_std_A": stream_standardize_A,
        "stream_std_B": stream_standardize_B,
        "n_outA": 0,
        "n_outB": 0,
    }


def fit_rrr_cca_v3(
    ZA: torch.Tensor,
    ZB: torch.Tensor,
    rank_k: int = 128,
    reg: float = 100.0,
    stream_standardize_A: int | None = None,
    stream_standardize_B: int | None = None,
    subject_groups: list[str] | None = None,
) -> dict:
    """Closed-form regularized Reduced-Rank Regression (`rank_k`) compatible with `apply_map_v3`."""
    del subject_groups  # API parity with fit_procrustes_v3 / fit_ridge_v3
    ZA = ZA.float()
    ZB = ZB.float()
    muA, muB, scaleA, scaleB, kA, kB, Ac, Bc = _preprocess_pair(
        ZA,
        ZB,
        stream_standardize_A=stream_standardize_A,
        stream_standardize_B=stream_standardize_B,
        outlier_ratio=0.0,
    )
    max_r = min(Ac.shape[0] - 1, Ac.shape[1], Bc.shape[1])
    assert 1 <= rank_k <= max_r, f"rank_k={rank_k} out of valid range [1, {max_r}]"

    N = Ac.shape[0]
    K = Ac @ Ac.T
    K_reg = K + float(reg) * torch.eye(N, dtype=torch.float32, device=ZA.device)
    C = torch.linalg.solve(K_reg, Bc)  # [N, dB]
    B_hat = K @ C                      # [N, dB]
    _, S_hat, Vh_hat = torch.linalg.svd(B_hat, full_matrices=False)
    Vk = Vh_hat[:rank_k].T             # [dB, rank_k]
    # W_rrr = Vk @ Vk.T @ (C.T @ Ac)
    W = Vk @ ((Vk.T @ C.T) @ Ac)       # [dB, dA]

    return {
        "map_type": "rrr",
        "muA": muA,
        "muB": muB,
        "scaleA": scaleA,
        "scaleB": scaleB,
        "kA": kA,
        "kB": kB,
        "W": W,
        "s": 1.0,
        "reg": float(reg),
        "effective_rank": int(rank_k),
        "sv_top10": [round(float(x), 6) for x in S_hat[:10].tolist()],
        "scale_mode": "rrr_exact",
        "fill": "mean",
        "pca_k": int(rank_k),
        "stream_std_A": stream_standardize_A,
        "stream_std_B": stream_standardize_B,
        "n_outA": 0,
        "n_outB": 0,
    }


def apply_map_v3(m: dict, X: torch.Tensor) -> torch.Tensor:
    """Uniform application for `fit_procrustes_v3`, `make_random_map_v3`, `fit_ridge_v3`, and `fit_rrr_cca_v3`."""
    X = X.float()
    kA, kB = m["kA"], m["kB"]
    Ac = ((X - m["muA"]) / m["scaleA"])[:, kA]
    mat = m["R"] if "R" in m else m["W"]
    mapped = float(m.get("s", 1.0)) * (Ac @ mat.T)
    out = m["muB"].expand(len(X), -1).clone()
    fill = m.get("fill", "mean")
    if fill == "keep":
        out[:, ~kB] = float("nan")
    elif fill == "zero":
        out[:, ~kB] = 0.0
    out[:, kB] = m["muB"][kB] + mapped * m["scaleB"][kB]
    return out


def mknn_overlap(A: torch.Tensor, B: torch.Tensor, k: int = 10) -> float:
    def topk_idx(X: torch.Tensor):
        X = F.normalize(X.float() - X.float().mean(0), dim=-1)
        S = X @ X.T
        S.fill_diagonal_(-2.0)
        return S.topk(k, dim=-1).indices

    na = topk_idx(A).cpu().tolist()
    nb = topk_idx(B).cpu().tolist()
    return sum(len(set(a) & set(b)) / k for a, b in zip(na, nb)) / max(len(na), 1)


# ------------------------------------------------------------------ Internal Hook Helpers
def _left_pad_pos_ids_1d(
    attention_mask: torch.Tensor | None,
    seq_len: int,
    batch_size: int,
    device,
    past_seen: int = 0,
) -> torch.Tensor:
    """Match HuggingFace GenerationMixin left-padding position_ids exactly."""
    if attention_mask is not None and attention_mask.ndim == 2 and past_seen == 0:
        pos = (attention_mask.long().cumsum(-1) - 1).clamp_min(0)
        return pos.masked_fill(attention_mask == 0, 1)
    if attention_mask is not None and attention_mask.ndim == 2 and past_seen > 0:
        # Decode step: last valid position is attention_mask.sum(-1) - 1
        last_pos = (attention_mask.long().sum(-1, keepdim=True) - 1).clamp_min(0)
        if seq_len == 1:
            return last_pos
        offsets = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0)
        return (last_pos - (seq_len - 1) + offsets).clamp_min(0)
    return (torch.arange(seq_len, device=device, dtype=torch.long) + past_seen).unsqueeze(0).expand(batch_size, -1)


def _apply_vec_to_state(target: torch.Tensor, val: torch.Tensor, rows: torch.Tensor, pos: torch.Tensor, mode: str = "single") -> torch.Tensor:
    vc = val.to(target.dtype)
    if mode == "single":
        tc = target.clone()
        cur = tc[rows, pos]
        tc[rows, pos] = torch.where(torch.isnan(vc), cur, vc)
        return tc
    if target.shape[-2] == 0:
        return target
    tc = target.clone()
    if mode == "last_slot":
        cur = tc[rows, pos, -1, :]
        tc[rows, pos, -1, :] = torch.where(torch.isnan(vc), cur, vc)
        return tc
    # mode == "all_slots"
    cur = tc[rows, pos]
    vb = vc.unsqueeze(-2).expand_as(cur)
    tc[rows, pos] = torch.where(torch.isnan(vb), cur, vb)
    return tc


def _apply_matched_slot(target: torch.Tensor, donor_t: torch.Tensor | None, rows: torch.Tensor, pos_y: torch.Tensor, pos_x: torch.Tensor) -> torch.Tensor:
    if donor_t is None or target is None:
        return target
    if target.ndim == 4 and target.shape[-2] == 0:
        return target
    tc = target.clone()
    dv = donor_t[rows, pos_x].to(device=tc.device, dtype=tc.dtype)
    tc[rows, pos_y] = dv
    return tc


def _mask_attention_tensor_at_spans(mask: torch.Tensor | None, subj_spans: list[list[int]], batch_size: int, seq_k: int, device, dtype) -> torch.Tensor:
    """Create or clone a 4D/2D decode attention mask masking out key positions in `subj_spans`."""
    if mask is None:
        out = torch.zeros((batch_size, 1, 1, seq_k), device=device, dtype=dtype)
        fill_val = torch.finfo(dtype).min
    else:
        out = mask.clone()
        fill_val = False if out.dtype == torch.bool else torch.finfo(out.dtype).min
    k_len = out.shape[-1]
    for r, toks in enumerate(subj_spans):
        if r >= out.shape[0]:
            break
        for t in toks:
            if 0 <= t < k_len:
                out[r, ..., t] = fill_val
    return out


def _zero_cache_values_at_spans(cache, layer_idx: int, subj_spans: list[list[int]], min_prompt_len: int) -> None:
    """Zero cached value vectors at `subj_spans` for layer `layer_idx` after prefill (no-op if non-4D/recurrent)."""
    if cache is None:
        return
    v_tensor = None
    if hasattr(cache, "layers") and layer_idx < len(cache.layers):
        lyr_c = cache.layers[layer_idx]
        if hasattr(lyr_c, "values") and isinstance(lyr_c.values, torch.Tensor):
            v_tensor = lyr_c.values
    elif hasattr(cache, "value_cache") and layer_idx < len(cache.value_cache):
        v_tensor = cache.value_cache[layer_idx]
    if v_tensor is None or v_tensor.ndim != 4 or v_tensor.shape[-2] < min_prompt_len:
        return
    for r, toks in enumerate(subj_spans):
        if r >= v_tensor.shape[0]:
            break
        for t in toks:
            if 0 <= t < v_tensor.shape[-2]:
                v_tensor[r, :, t, :] = 0


def _find_router_module(layer):
    for container_name in ("mlp", "moe", "feed_forward", "block_sparse_moe"):
        sub = getattr(layer, container_name, None)
        if sub is None:
            continue
        for gate_name in ("gate", "router"):
            g = getattr(sub, gate_name, None)
            if g is not None:
                return g
    return None


def _extract_topk_experts(out, batch_size: int, seq_len: int, default_k: int = 8) -> torch.Tensor | None:
    """Extract top-k expert indices `[B, T, k]` from any HF MoE router forward output."""
    idx_tensor = None
    logits_tensor = None
    items = out if isinstance(out, tuple) else (out,)
    for x in items:
        if not isinstance(x, torch.Tensor):
            continue
        if x.dtype in (torch.int32, torch.int64, torch.int16):
            idx_tensor = x
            break
        if x.is_floating_point() and (logits_tensor is None or x.shape[-1] > logits_tensor.shape[-1]):
            logits_tensor = x

    if idx_tensor is not None:
        k = idx_tensor.shape[-1]
        if idx_tensor.ndim == 2 and idx_tensor.shape[0] == batch_size * seq_len:
            return idx_tensor.view(batch_size, seq_len, k)
        if idx_tensor.ndim == 3 and idx_tensor.shape[0] == batch_size and idx_tensor.shape[1] == seq_len:
            return idx_tensor
        return None

    if logits_tensor is not None and logits_tensor.shape[-1] >= 2:
        k = min(default_k, logits_tensor.shape[-1])
        top_i = logits_tensor.topk(k, dim=-1).indices
        if top_i.ndim == 2 and top_i.shape[0] == batch_size * seq_len:
            return top_i.view(batch_size, seq_len, k)
        if top_i.ndim == 3 and top_i.shape[0] == batch_size and top_i.shape[1] == seq_len:
            return top_i
    return None


# ------------------------------------------------------------------ V3 Model Wrapper
@dataclass
class V3LM:
    model_id: str
    device: str = field(default_factory=pick_device)
    dtype: torch.dtype = torch.bfloat16
    prompt_mode: str = "chat_prefill"
    instruction: str = "Continue the sentence."

    def __post_init__(self):
        from transformers import AutoConfig, AutoTokenizer
        from .registry import spec

        sp = spec(self.model_id)
        self.family = sp.get("family", "unknown")
        tok_kwargs = {}
        if sp.get("tokenizer_subfolder"):
            tok_kwargs["subfolder"] = sp["tokenizer_subfolder"]
        self.tok = AutoTokenizer.from_pretrained(self.model_id, **tok_kwargs)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token or self.tok.unk_token
        self.cfg = AutoConfig.from_pretrained(self.model_id)
        self.model = None
        self.tm = None
        self._prefix_cache: dict[str, str] = {}

    def load(self):
        import transformers
        from transformers import AutoModelForCausalLM

        t0 = time.time()
        if self.family == "qwen4":
            tcfg = copy.deepcopy(self.cfg.text_config)
            if getattr(self.cfg, "quantization_config", None) is not None:
                qd = copy.deepcopy(self.cfg.quantization_config)
                qd = qd if isinstance(qd, dict) else qd.to_dict()
                qd["dequantize"] = True
                tcfg.quantization_config = qd
            self.model = transformers.Qwen4MoeForCausalLM.from_pretrained(
                self.model_id,
                config=tcfg,
                dtype=self.dtype,
                device_map=self.device,
                low_cpu_mem_usage=True,
            ).eval()
        elif self.family == "inkling":
            self.model = transformers.Inkling2LoopForCausalLM.from_pretrained(
                self.model_id,
                config=self.cfg.text_config,
                dtype=self.dtype,
                low_cpu_mem_usage=True,
            ).to(self.device).eval()
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_id, dtype=self.dtype, low_cpu_mem_usage=True
            ).to(self.device).eval()
        self.tm = text_model(self.model)
        self.load_sec = round(time.time() - t0, 1)
        return self

    def _chat_prefill_prefix(self) -> str:
        if "prefill" in self._prefix_cache:
            return self._prefix_cache["prefill"]
        sentinel = "CLOZE_SENTINEL_MARKER"
        msgs = [
            {"role": "user", "content": self.instruction},
            {"role": "assistant", "content": sentinel},
        ]
        kw = dict(tokenize=False, continue_final_message=True)
        if self.family == "qwen4":
            kw["reasoning_effort"] = "off"
        elif self.family == "inkling":
            kw["reasoning_effort"] = "none"
        rendered = self.tok.apply_chat_template(msgs, **kw)
        idx = rendered.index(sentinel)
        pre = rendered[:idx]
        self._prefix_cache["prefill"] = pre
        return pre

    def render(self, fact: dict, mode: str | None = None) -> tuple[str, int, int]:
        m = mode or self.prompt_mode
        if m == "chat_prefill":
            body = fact["prompt"]
            lo, hi = fact["subj_span"]
            pre = self._chat_prefill_prefix()
            return pre + body, len(pre) + lo, len(pre) + hi

        if m in ("natural_qa", "chat_think"):
            body, lo, hi = fact_to_qa(fact)
            if m == "natural_qa":
                if self.family == "qwen4":
                    txt = self.tok.apply_chat_template(
                        [{"role": "user", "content": body}],
                        tokenize=False,
                        add_generation_prompt=True,
                        reasoning_effort="off",
                    )
                elif self.family == "inkling":
                    pre_u = self.tok.apply_chat_template(
                        [{"role": "user", "content": body}],
                        tokenize=False,
                        add_generation_prompt=False,
                        reasoning_effort="none",
                    )
                    txt = pre_u + "<|message_model|><|content_text|>"
                else:
                    txt = self.tok.apply_chat_template(
                        [{"role": "user", "content": body}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
            else:
                # Active CoT reasoning (`chat_think`, reasoning_effort="low")
                try:
                    txt = self.tok.apply_chat_template(
                        [{"role": "user", "content": body}],
                        tokenize=False,
                        add_generation_prompt=True,
                        reasoning_effort="low",
                    )
                except TypeError:
                    txt = self.tok.apply_chat_template(
                        [{"role": "user", "content": body}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
            i = txt.rfind(body)
            i = 0 if i < 0 else i
            return txt, i + lo, i + hi

        if m == "chat_user":
            body = fact["prompt"]
            lo, hi = fact["subj_span"]
            if self.family == "qwen4":
                txt = self.tok.apply_chat_template(
                    [{"role": "user", "content": body}],
                    tokenize=False,
                    add_generation_prompt=True,
                    reasoning_effort="off",
                )
            elif self.family == "inkling":
                pre_u = self.tok.apply_chat_template(
                    [{"role": "user", "content": body}],
                    tokenize=False,
                    add_generation_prompt=False,
                    reasoning_effort="none",
                )
                txt = pre_u + "<|message_model|><|content_text|>"
            else:
                txt = self.tok.apply_chat_template(
                    [{"role": "user", "content": body}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            i = txt.rfind(body)
            i = 0 if i < 0 else i
            return txt, i + lo, i + hi

        body = fact["prompt"]
        lo, hi = fact["subj_span"]
        ids = self.tok("a")["input_ids"]
        has_bos = self.tok.bos_token_id is not None and ids and ids[0] == self.tok.bos_token_id
        pre = "" if has_bos else (self.tok.bos_token or "<|endoftext|>")
        return pre + body, len(pre) + lo, len(pre) + hi

    def encode_with_spans(self, facts: list[dict], mode: str | None = None) -> tuple[dict, torch.Tensor, list[list[int]]]:
        texts, spans = [], []
        for f in facts:
            t, s, e = self.render(f, mode=mode)
            texts.append(t)
            spans.append((s, e))
        enc = self.tok(texts, return_tensors="pt", padding=True, return_offsets_mapping=True)
        offs = enc.pop("offset_mapping")
        pos = []
        subj_tok_spans = []
        for r, (s, e) in enumerate(spans):
            row_offs = offs[r].tolist()
            idx_le = [i for i, (a, b) in enumerate(row_offs) if b > a and a < e]
            idx_span = [i for i, (a, b) in enumerate(row_offs) if b > a and b > s and a < e]
            last_i = idx_le[-1] if idx_le else 0
            pos.append(last_i)
            subj_tok_spans.append(idx_span if idx_span else [last_i])
        return enc, torch.tensor(pos, dtype=torch.long), subj_tok_spans

    def encode(self, facts: list[dict], mode: str | None = None) -> tuple[dict, torch.Tensor]:
        enc, pos, _ = self.encode_with_spans(facts, mode=mode)
        return enc, pos

    def answer_first_token_id(self, ans_str: str) -> int:
        ids = self.tok(" " + ans_str.strip(), add_special_tokens=False)["input_ids"]
        if not ids:
            ids = self.tok(ans_str.strip(), add_special_tokens=False)["input_ids"]
        return ids[0]

    def _decode_outputs(self, gen_ids: torch.Tensor, mode: str | None) -> list[str]:
        m = mode or self.prompt_mode
        if m != "chat_think":
            return self.tok.batch_decode(gen_ids, skip_special_tokens=True)
        # Preserve thought delimiters (`<think>`, `</think>`, `<|content_thought|>`, `<|content_text|>`)
        raw_texts = self.tok.batch_decode(gen_ids, skip_special_tokens=False)
        clean = []
        for txt in raw_texts:
            for st in (self.tok.eos_token, self.tok.pad_token, "<|im_end|>", "<|endoftext|>", "<|end_turn|>"):
                if st:
                    txt = txt.replace(st, "")
            clean.append(txt)
        return clean

    def _qwen4_ple_layer_ids(self) -> list[int]:
        # Note: cfg.ple_layer_ids uses 1-based numbering ([2] -> layers[1]), so always inspect live modules.
        return [k for k, lyr in enumerate(self.tm.layers) if getattr(lyr, "ple", None) is not None]

    # -------------------------------------------------------------- Full FP8 Audit
    @torch.no_grad()
    def audit_fp8_all_layers(self) -> dict:
        """Audit all 40 Qwen4 layers for FP8 dequantization scale integrity, NaN/Inf, and unscaled anomalies."""
        if self.family != "qwen4":
            return {"applicable": False, "family": self.family, "n_anomalies": 0, "anomalies": []}

        anomalies: list[dict] = []
        by_cat: dict[str, list[float]] = defaultdict(list)
        ple_audit: list[dict] = []

        def _record(cat: str, name: str, t: torch.Tensor, scale: float | None = None):
            tf = t.detach().float()
            has_nan = bool(torch.isnan(tf).any().item())
            has_inf = bool(torch.isinf(tf).any().item())
            std = float(tf.std().item()) if tf.numel() > 1 else 0.0
            eff_std = std * scale if scale is not None else std
            by_cat[cat].append(eff_std)
            if has_nan or has_inf or eff_std > 5.0:
                anomalies.append(
                    {
                        "category": cat,
                        "name": name,
                        "dtype": str(t.dtype),
                        "shape": list(t.shape),
                        "raw_std": round(std, 6),
                        "scale": scale,
                        "eff_std": round(eff_std, 6),
                        "has_nan": has_nan,
                        "has_inf": has_inf,
                    }
                )

        def _audit_module_weights(cat: str, prefix: str, mod):
            if mod is None:
                return
            for pname, p in mod.named_parameters(recurse=True):
                if p.ndim >= 2 or "weight" in pname:
                    _record(cat, f"{prefix}.{pname}", p)

        for k, layer in enumerate(self.tm.layers):
            mlp = getattr(layer, "mlp", None)
            if mlp is not None:
                _audit_module_weights("mlp_gate", f"L{k}.mlp.gate", getattr(mlp, "gate", None))
                _audit_module_weights("shared_expert", f"L{k}.mlp.shared_expert", getattr(mlp, "shared_expert", None))
                _audit_module_weights("shared_expert", f"L{k}.mlp.shared_experts", getattr(mlp, "shared_experts", None))
                experts = getattr(mlp, "experts", None)
                if experts is not None:
                    if isinstance(experts, torch.nn.ModuleList) and len(experts) > 0:
                        sample_idx = sorted({0, len(experts) // 2, len(experts) - 1})
                        for ei in sample_idx:
                            _audit_module_weights("experts", f"L{k}.mlp.experts.{ei}", experts[ei])
                    else:
                        for proj_name in ("down_proj", "up_proj", "gate_proj", "gate_up_proj"):
                            t = getattr(experts, proj_name, None)
                            if isinstance(t, torch.Tensor):
                                if t.ndim >= 3 and t.shape[0] > 4:
                                    for ei in (0, t.shape[0] // 2, t.shape[0] - 1):
                                        _record("experts", f"L{k}.mlp.experts.{proj_name}[{ei}]", t[ei])
                                else:
                                    _record("experts", f"L{k}.mlp.experts.{proj_name}", t)

            _audit_module_weights("attn_hc", f"L{k}.attn_hc", getattr(layer, "attn_hyper_connection", None))
            _audit_module_weights("mlp_hc", f"L{k}.mlp_hc", getattr(layer, "mlp_hyper_connection", None))
            for aname in ("self_attn", "linear_attn", "attn"):
                _audit_module_weights("attn_gdn", f"L{k}.{aname}", getattr(layer, aname, None))

            ple = getattr(layer, "ple", None)
            if ple is not None:
                emb = getattr(getattr(ple, "ple_embedding", None), "ngram_embedding", None)
                if emb is not None and hasattr(emb, "weight"):
                    w = emb.weight
                    sc = float(emb.weight_scale.float().mean().item()) if hasattr(emb, "weight_scale") else None
                    sample_rows = w[: min(4096, w.shape[0])]
                    _record("ple_embedding", f"L{k}.ple.ngram_embedding.weight[:4096]", sample_rows, scale=sc)
                    ple_audit.append(
                        {
                            "layer": k,
                            "class": type(emb).__name__,
                            "dtype": str(w.dtype),
                            "shape": list(w.shape),
                            "weight_scale": sc,
                            "sample_scaled_std": round(by_cat["ple_embedding"][-1], 6),
                        }
                    )
                for pname, p in ple.named_parameters(recurse=True):
                    if "ngram_embedding" not in pname:
                        _record("ple_proj", f"L{k}.ple.{pname}", p)

        _audit_module_weights("lm_head", "lm_head", getattr(self.model, "lm_head", None))
        _audit_module_weights("embed_tokens", "embed_tokens", getattr(self.tm, "embed_tokens", None))
        _audit_module_weights("final_hc_mixer", "hyper_connection_mixer", getattr(self.tm, "hyper_connection_mixer", None))

        cat_summary = {}
        for cat, vals in sorted(by_cat.items()):
            vs = sorted(vals)
            cat_summary[cat] = {
                "count": len(vs),
                "min_std": round(vs[0], 6),
                "median_std": round(vs[len(vs) // 2], 6),
                "max_std": round(vs[-1], 6),
            }

        return {
            "applicable": True,
            "num_layers_audited": len(self.tm.layers),
            "ple_layer_ids": self._qwen4_ple_layer_ids(),
            "ple_layers": ple_audit,
            "category_stats": cat_summary,
            "n_anomalies": len(anomalies),
            "anomalies": anomalies[:30],
        }

    # -------------------------------------------------------------- Custom Exact Prefill Drivers
    def _inkling_schedule(self):
        tm = self.tm
        cfg = tm.config
        ls, le = cfg.loop_layer_index_start, cfg.loop_layer_index_end
        sched = []
        k = 0
        for mi in range(0, ls):
            sched.append((k, "pre", 0, 0, mi, tm.layers[mi]))
            k += 1
        for p in range(cfg.loop_num_passes):
            for li, mi in enumerate(range(ls, le)):
                sched.append((k, "loop", p, li, mi, tm.layers[mi]))
                k += 1
        for mi in range(le, cfg.num_hidden_layers):
            sched.append((k, "post", 0, 0, mi, tm.layers[mi]))
            k += 1
        return sched, ls, le

    def _apply_inkling_patch(
        self,
        patch_mode: str,
        v: torch.Tensor | None,
        hs: torch.Tensor,
        bs: torch.Tensor,
        pre_hs: torch.Tensor | None,
        pre_bs: torch.Tensor | None,
        prev_hs: torch.Tensor | None,
        prev_bs: torch.Tensor | None,
        rows: torch.Tensor,
        pos_d: torch.Tensor,
        lyr,
        donor_state: dict | None = None,
        donor_pos: torch.Tensor | None = None,
    ):
        rh = None
        if patch_mode == "matched_bank_self":
            assert donor_state is not None and donor_pos is not None, "matched_bank_self requires donor_state and donor_pos"
            hs = _apply_matched_slot(hs, donor_state["hidden_states"], rows, pos_d, donor_pos)
            bs = _apply_matched_slot(bs, donor_state["block_states"], rows, pos_d, donor_pos)
            pre_hs = _apply_matched_slot(pre_hs, donor_state["pre_loop_hs"], rows, pos_d, donor_pos)
            pre_bs = _apply_matched_slot(pre_bs, donor_state["pre_loop_bs"], rows, pos_d, donor_pos)
            prev_hs = _apply_matched_slot(prev_hs, donor_state["prev_hs"], rows, pos_d, donor_pos)
            prev_bs = _apply_matched_slot(prev_bs, donor_state["prev_bs"], rows, pos_d, donor_pos)
            return hs, bs, pre_hs, pre_bs, prev_hs, prev_bs, rh

        assert v is not None, f"patch_mode={patch_mode} requires patch_vecs"
        if patch_mode == "hidden_only":
            hs = _apply_vec_to_state(hs, v, rows, pos_d, "single")
        elif patch_mode == "hs_and_curr_bs":
            hs = _apply_vec_to_state(hs, v, rows, pos_d, "single")
            bs = _apply_vec_to_state(bs, v, rows, pos_d, "last_slot")
        elif patch_mode == "hs_and_bs":
            hs = _apply_vec_to_state(hs, v, rows, pos_d, "single")
            bs = _apply_vec_to_state(bs, v, rows, pos_d, "all_slots")
        elif patch_mode == "pre_loop_only":
            if pre_hs is not None:
                pre_hs = _apply_vec_to_state(pre_hs, v, rows, pos_d, "single")
                pre_bs = _apply_vec_to_state(pre_bs, v, rows, pos_d, "all_slots")
        elif patch_mode == "full_state":
            hs = _apply_vec_to_state(hs, v, rows, pos_d, "single")
            bs = _apply_vec_to_state(bs, v, rows, pos_d, "all_slots")
            if pre_hs is not None:
                pre_hs = _apply_vec_to_state(pre_hs, v, rows, pos_d, "single")
                pre_bs = _apply_vec_to_state(pre_bs, v, rows, pos_d, "all_slots")
            if prev_hs is not None:
                prev_hs = _apply_vec_to_state(prev_hs, v, rows, pos_d, "single")
                prev_bs = _apply_vec_to_state(prev_bs, v, rows, pos_d, "all_slots")
        elif patch_mode in ("read_v_only", "read_only"):
            if lyr.attention_input is not None:
                only_last = patch_mode == "read_v_only"

                def _rh_fn(mod, inp, out, _v=v, _only_last=only_last):
                    po = list(out)
                    targets = [len(po) - 1] if (_only_last and len(po) > 1) else list(range(len(po)))
                    for idx_o in targets:
                        ttc = po[idx_o].clone()
                        vc = _v.to(ttc.dtype)
                        cur = ttc[rows, pos_d]
                        ttc[rows, pos_d] = torch.where(torch.isnan(vc), cur, vc)
                        po[idx_o] = ttc
                    return tuple(po)

                rh = lyr.attention_input.register_forward_hook(_rh_fn)
            else:
                hs = _apply_vec_to_state(hs, v, rows, pos_d, "single")
        else:
            raise ValueError(f"Unknown Inkling patch_mode={patch_mode}")

        return hs, bs, pre_hs, pre_bs, prev_hs, prev_bs, rh

    def _inkling_prefill(
        self,
        input_ids: torch.Tensor | None,
        attention_mask: torch.Tensor | None,
        pos: torch.Tensor | None = None,
        patch_vecs: torch.Tensor | None = None,
        patch_depth: int | None = None,
        patch_mode: str = "full_state",
        donor_state: dict | None = None,
        donor_pos: torch.Tensor | None = None,
        capture_keys: bool = False,
        use_cache: bool = False,
        stop_at_depth: int | None = None,
        resume_state: dict | None = None,
    ):
        from transformers import DynamicCache
        from transformers.models.inkling2_loop import modeling_inkling2_loop as ink_mod

        tm = self.tm
        cfg = tm.config

        if resume_state is None:
            inputs_embeds = tm.embed_tokens(input_ids)
            embed_l0_vec = inputs_embeds[torch.arange(inputs_embeds.shape[0], device=inputs_embeds.device), pos].float().cpu() if (capture_keys and pos is not None) else None
            cache = DynamicCache(config=cfg) if use_cache else None
            position_ids = _left_pad_pos_ids_1d(attention_mask, inputs_embeds.shape[1], inputs_embeds.shape[0], inputs_embeds.device, past_seen=0)
            mask_kwargs = dict(
                config=cfg,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                cache=cache,
                position_ids=position_ids,
            )
            causal_mask_mapping = {
                "full_attention": ink_mod.create_causal_mask(**mask_kwargs),
                "sliding_attention": ink_mod.create_sliding_window_causal_mask(**mask_kwargs),
                "linear_attention": ink_mod.create_recurrent_attention_mask(**mask_kwargs),
            }
            relative_distance_mapping = {
                "full_attention": ink_mod.get_relative_distance(inputs_embeds, cache, is_sliding=False),
                "sliding_attention": ink_mod.get_relative_distance(inputs_embeds, cache, is_sliding=True),
            }
            if cache is not None and len(cache.layers) == cfg.num_hidden_layers:
                loop_cache_layers = cache.layers[cfg.loop_layer_index_start : cfg.loop_layer_index_end]
                cache.layers += [copy.deepcopy(layer) for layer in loop_cache_layers * (cfg.loop_num_passes - 1)]
            hidden_states = inputs_embeds
            block_states = inputs_embeds.new_zeros(*inputs_embeds.shape[:-1], 0, inputs_embeds.shape[-1])
            pre_loop_hs = None
            pre_loop_bs = None
            prev_hs = None
            prev_bs = None
            num_pre_blocks = 1
            start_k = 0
        else:
            embed_l0_vec = None
            cache = None
            position_ids = resume_state["position_ids"]
            causal_mask_mapping = resume_state["causal_mask_mapping"]
            relative_distance_mapping = resume_state["relative_distance_mapping"]
            hidden_states = resume_state["hidden_states"].clone()
            block_states = resume_state["block_states"].clone()
            pre_loop_hs = resume_state["pre_loop_hs"].clone() if resume_state["pre_loop_hs"] is not None else None
            pre_loop_bs = resume_state["pre_loop_bs"].clone() if resume_state["pre_loop_bs"] is not None else None
            prev_hs = resume_state["prev_hs"].clone() if resume_state["prev_hs"] is not None else None
            prev_bs = resume_state["prev_bs"].clone() if resume_state["prev_bs"] is not None else None
            num_pre_blocks = resume_state["num_pre_blocks"]
            start_k = resume_state["depth"]

        schedule, loop_start, loop_end = self._inkling_schedule()
        n_loop = loop_end - loop_start

        cap_state, cap_read, cap_read_v, cap_alpha = [], [], [], []
        rows = torch.arange(hidden_states.shape[0], device=hidden_states.device)

        for k, phase, p_idx, l_idx, m_idx, layer in schedule:
            if k < start_k:
                continue

            if k == loop_start and start_k < loop_start:
                pre_loop_hs, pre_loop_bs = hidden_states, block_states
                num_pre_blocks = pre_loop_bs.shape[-2]
            elif phase == "loop" and p_idx >= 1 and l_idx == 0 and start_k < k:
                prev_bs = block_states[..., num_pre_blocks + 1 :, :]
                prev_hs = hidden_states
                hidden_states, block_states = pre_loop_hs, pre_loop_bs

            if stop_at_depth is not None and k == stop_at_depth:
                return {
                    "depth": k,
                    "hidden_states": hidden_states,
                    "block_states": block_states,
                    "pre_loop_hs": pre_loop_hs,
                    "pre_loop_bs": pre_loop_bs,
                    "prev_hs": prev_hs,
                    "prev_bs": prev_bs,
                    "num_pre_blocks": num_pre_blocks,
                    "position_ids": position_ids,
                    "causal_mask_mapping": causal_mask_mapping,
                    "relative_distance_mapping": relative_distance_mapping,
                }

            if capture_keys and pos is not None:
                st_vec = hidden_states[rows, pos].float().cpu()
                if layer.attention_input is None:
                    rd_vec = st_vec
                    rd_v_vec = st_vec
                    alpha_cur = 1.0
                else:
                    ai = layer.attention_input
                    outs = ai(block_states, hidden_states)
                    rd_t = outs[0] if len(outs) == 1 else (outs[0] + outs[1] + outs[2]) / 3.0
                    rd_v_t = outs[-1]
                    rd_vec = rd_t[rows, pos].float().cpu()
                    rd_v_vec = rd_v_t[rows, pos].float().cpu()
                    stacked = torch.cat([block_states[rows, pos], hidden_states[rows, pos].unsqueeze(-2)], dim=-2).float()
                    stacked_n = ai.norm(stacked)
                    q = ai.query.float().view(-1, stacked.shape[-1])
                    logits_a = torch.matmul(q.unsqueeze(0), stacked_n.transpose(-1, -2)) * (stacked.shape[-1] ** -0.5)
                    probs_a = torch.softmax(logits_a, dim=-1)
                    alpha_cur = float(probs_a[..., -1].mean().item())
                cap_state.append(st_vec)
                cap_read.append(rd_vec)
                cap_read_v.append(rd_v_vec)
                cap_alpha.append(alpha_cur)

            read_hook = None
            should_patch = (patch_depth == k) and (pos is not None) and (patch_vecs is not None or patch_mode == "matched_bank_self")
            if should_patch:
                v = patch_vecs.to(hidden_states.device) if patch_vecs is not None else None
                hidden_states, block_states, pre_loop_hs, pre_loop_bs, prev_hs, prev_bs, read_hook = self._apply_inkling_patch(
                    patch_mode=patch_mode,
                    v=v,
                    hs=hidden_states,
                    bs=block_states,
                    pre_hs=pre_loop_hs,
                    pre_bs=pre_loop_bs,
                    prev_hs=prev_hs,
                    prev_bs=prev_bs,
                    rows=rows,
                    pos_d=pos,
                    lyr=layer,
                    donor_state=donor_state,
                    donor_pos=donor_pos,
                )

            try:
                if phase == "loop" and p_idx >= 1:
                    cache_offset = cfg.num_hidden_layers + (p_idx - 1) * n_loop - loop_start
                    messages = tm.message_input(prev_bs, prev_hs, l_idx)
                    new_hs = layer(
                        hidden_states,
                        block_states,
                        messages,
                        attention_mask=causal_mask_mapping[layer.attention_type],
                        relative_distance=relative_distance_mapping[layer.attention_type],
                        conv_mask=causal_mask_mapping["linear_attention"],
                        cache=cache,
                        cache_offset=cache_offset,
                        position_ids=position_ids,
                    )
                else:
                    new_hs = layer(
                        hidden_states,
                        block_states,
                        attention_mask=causal_mask_mapping[layer.attention_type],
                        relative_distance=relative_distance_mapping[layer.attention_type],
                        conv_mask=causal_mask_mapping["linear_attention"],
                        cache=cache,
                        position_ids=position_ids,
                    )
            finally:
                if read_hook is not None:
                    read_hook.remove()

            if layer.is_block_boundary:
                block_states = torch.cat([block_states.to(hidden_states.device), hidden_states.unsqueeze(-2)], dim=-2)
            hidden_states = new_hs

        last_hs = tm.final_input(block_states, hidden_states)[0]
        last_hs = tm.norm(last_hs).to(self.dtype)
        logits = self.model.lm_head(last_hs[:, -1:, :]).float()
        if getattr(self.model.config, "final_logit_softcapping", None):
            cap = self.model.config.final_logit_softcapping
            logits = torch.tanh(logits / cap) * cap

        if capture_keys:
            return {
                "logits": logits[:, 0, :],
                "cache": cache,
                "state": torch.stack(cap_state, dim=1).to(torch.bfloat16),
                "read": torch.stack(cap_read, dim=1).to(torch.bfloat16),
                "read_v": torch.stack(cap_read_v, dim=1).to(torch.bfloat16),
                "embed_l0": embed_l0_vec.to(torch.bfloat16),
                "alpha": cap_alpha,
            }
        return {"logits": logits[:, 0, :], "cache": cache}

    def _qwen4_prefill(
        self,
        input_ids: torch.Tensor | None,
        attention_mask: torch.Tensor | None,
        pos: torch.Tensor | None = None,
        patch_vecs: torch.Tensor | None = None,
        patch_depth: int | None = None,
        patch_mode: str = "hyper",
        stream_scales: torch.Tensor | None = None,
        suppress_ple_on_next_tok: bool = False,
        capture_keys: bool = False,
        capture_ple_outputs: bool = False,
        use_cache: bool = False,
        stop_at_depth: int | None = None,
        resume_state: dict | None = None,
    ):
        from transformers import DynamicCache
        from transformers.models.qwen4_moe import modeling_qwen4_moe as q4_mod

        tm = self.tm
        cfg = tm.config

        if resume_state is None:
            inputs_embeds = tm.embed_tokens(input_ids)
            embed_l0_vec = inputs_embeds[torch.arange(inputs_embeds.shape[0], device=inputs_embeds.device), pos].float().cpu() if (capture_keys and pos is not None) else None
            ple_input_ids = input_ids
            cache = DynamicCache(config=cfg) if use_cache else None
            pos_1d = _left_pad_pos_ids_1d(attention_mask, inputs_embeds.shape[1], inputs_embeds.shape[0], inputs_embeds.device, past_seen=0)
            position_ids = pos_1d.unsqueeze(0).expand(3, -1, -1)
            mask_kwargs = dict(config=cfg, inputs_embeds=inputs_embeds, attention_mask=attention_mask, cache=cache)
            causal_mask_mapping = {
                "indexed_attention": q4_mod.create_compression_mask(**mask_kwargs),
                "linear_attention": q4_mod.create_recurrent_attention_mask(**mask_kwargs),
            }
            conv_mask = causal_mask_mapping.get("linear_attention")
            if cfg.ple_layer_ids and conv_mask is not None:
                eos_id = cfg.eos_token_id[0] if isinstance(cfg.eos_token_id, list) else cfg.eos_token_id
                ple_input_ids = torch.where(conv_mask.bool(), ple_input_ids, eos_id)
            position_embeddings = tm.rotary_emb(inputs_embeds, position_ids)
            hidden_states = inputs_embeds.repeat(1, 1, cfg.hc_count)
            start_k = 0
        else:
            embed_l0_vec = None
            cache = None
            ple_input_ids = resume_state["ple_input_ids"]
            causal_mask_mapping = resume_state["causal_mask_mapping"]
            conv_mask = resume_state["conv_mask"]
            position_embeddings = resume_state["position_embeddings"]
            hidden_states = resume_state["hidden_states"].clone()
            start_k = resume_state["depth"]

        cap_hyper, cap_read = [], []
        cap_ple: dict[int, torch.Tensor] = {}
        rows = torch.arange(hidden_states.shape[0], device=hidden_states.device)
        effective_pm = patch_mode
        zero_ple = suppress_ple_on_next_tok or (patch_mode == "ple_zero_pos1")
        if effective_pm == "ple_zero_pos1" and patch_vecs is not None:
            full_dim = cfg.hidden_size * cfg.hc_count
            effective_pm = "hyper" if patch_vecs.shape[-1] == full_dim else "read_bcast"

        for k, layer in enumerate(tm.layers[: cfg.num_hidden_layers]):
            if k < start_k:
                continue
            if stop_at_depth is not None and k == stop_at_depth:
                ret = {
                    "depth": k,
                    "hidden_states": hidden_states,
                    "ple_input_ids": ple_input_ids,
                    "causal_mask_mapping": causal_mask_mapping,
                    "conv_mask": conv_mask,
                    "position_embeddings": position_embeddings,
                }
                if capture_ple_outputs:
                    ret["ple_outputs"] = cap_ple
                return ret

            if capture_keys and pos is not None:
                cap_hyper.append(hidden_states[rows, pos].float().cpu())

            hooks = []
            if capture_keys and pos is not None:
                def _cap_read(mod, inp, out):
                    cap_read.append(out[0][rows, pos].float().cpu())
                hooks.append(layer.attn_hyper_connection.register_forward_hook(_cap_read))

            if capture_ple_outputs and getattr(layer, "ple", None) is not None:
                def _cap_ple(mod, inp, out, _k=k):
                    cap_ple[_k] = out.detach().clone()
                hooks.append(layer.ple.register_forward_hook(_cap_ple))

            if zero_ple and getattr(layer, "ple", None) is not None and pos is not None:
                def _ple_hook(mod, inp, out):
                    out_c = out.clone()
                    for r in range(out_c.shape[0]):
                        nxt = int(pos[r].item()) + 1
                        if 0 <= nxt < out_c.shape[1]:
                            out_c[r, nxt] = 0
                    return out_c
                hooks.append(layer.ple.register_forward_hook(_ple_hook))

            if patch_vecs is not None and patch_depth == k and pos is not None:
                v = patch_vecs.to(hidden_states.device, hidden_states.dtype)
                if effective_pm == "hyper":
                    hs_c = hidden_states.clone()
                    cur = hs_c[rows, pos]
                    hs_c[rows, pos] = torch.where(torch.isnan(v), cur, v)
                    hidden_states = hs_c
                elif effective_pm == "read_bcast":
                    if stream_scales is not None:
                        sc = stream_scales.to(v.device, v.dtype).view(1, cfg.hc_count, 1)
                        vb = (v.unsqueeze(-2) * sc).flatten(-2)
                    else:
                        vb = v.repeat(1, cfg.hc_count)
                    hs_c = hidden_states.clone()
                    cur = hs_c[rows, pos]
                    hs_c[rows, pos] = torch.where(torch.isnan(vb), cur, vb)
                    hidden_states = hs_c
                elif effective_pm in ("read_transient", "read_attn_and_mlp"):
                    def _rt_hook(mod, inp, out, _v=v):
                        if isinstance(out, tuple):
                            mixed = out[0]
                            mc = mixed.clone()
                            cur = mc[rows, pos]
                            mc[rows, pos] = torch.where(torch.isnan(_v), cur, _v)
                            return (mc,) + tuple(out[1:])
                        mc = out.clone()
                        cur = mc[rows, pos]
                        mc[rows, pos] = torch.where(torch.isnan(_v), cur, _v)
                        return mc
                    hooks.append(layer.attn_hyper_connection.register_forward_hook(_rt_hook))
                    if effective_pm == "read_attn_and_mlp" and getattr(layer, "mlp_hyper_connection", None) is not None:
                        hooks.append(layer.mlp_hyper_connection.register_forward_hook(_rt_hook))
                else:
                    raise ValueError(f"Unknown Qwen4 patch_mode={patch_mode}")

            try:
                hidden_states = layer(
                    hidden_states,
                    position_embeddings=position_embeddings,
                    attention_mask=causal_mask_mapping["indexed_attention"],
                    conv_mask=conv_mask,
                    cache=cache,
                    ple_input_ids=ple_input_ids,
                )
            finally:
                for h in hooks:
                    h.remove()

        last_hs = tm.hyper_connection_mixer(hidden_states)
        logits = self.model.lm_head(last_hs[:, -1:, :]).float()
        if capture_keys:
            return {
                "logits": logits[:, 0, :],
                "cache": cache,
                "hyper": torch.stack(cap_hyper, dim=1).to(torch.bfloat16),
                "read": torch.stack(cap_read, dim=1).to(torch.bfloat16),
                "embed_l0": embed_l0_vec.to(torch.bfloat16),
            }
        return {"logits": logits[:, 0, :], "cache": cache}

    # -------------------------------------------------------------- Key Capture
    @torch.no_grad()
    def capture_v3_keys(self, facts: list[dict], batch_size: int = 32, mode: str | None = None) -> dict:
        """Extract all v3 keys using the exact `generate`-matched forward path (bit-exact with `generate_patched`)."""
        order = sorted(range(len(facts)), key=lambda i: len(self.render(facts[i], mode=mode)[0]))
        inv = [0] * len(facts)
        for new_i, old_i in enumerate(order):
            inv[old_i] = new_i
        sorted_facts = [facts[i] for i in order]

        if self.family == "inkling":
            st_list, rd_list, rdv_list, e0_list, alphas = [], [], [], [], []
            for i in range(0, len(sorted_facts), batch_size):
                b = sorted_facts[i : i + batch_size]
                enc, pos = self.encode(b, mode=mode)
                res = self._inkling_prefill(
                    enc["input_ids"].to(self.device),
                    enc["attention_mask"].to(self.device),
                    pos=pos.to(self.device),
                    capture_keys=True,
                    use_cache=True,
                )
                st_list.append(res["state"])
                rd_list.append(res["read"])
                rdv_list.append(res["read_v"])
                e0_list.append(res["embed_l0"])
                alphas.append(res["alpha"])
                del res
            return {
                "state": torch.cat(st_list, dim=0)[inv],
                "read": torch.cat(rd_list, dim=0)[inv],
                "read_v": torch.cat(rdv_list, dim=0)[inv],
                "embed_l0": torch.cat(e0_list, dim=0)[inv],
                "alpha_profile": [sum(col) / len(col) for col in zip(*alphas)],
            }

        if self.family == "qwen4":
            # Run HF's own `generate(..., max_new_tokens=1)` with prefill-only hooks so
            # position_ids / DynamicCache / compression masks match `generate_patched` bit-for-bit!
            hy_list, rd_list, e0_list = [], [], []
            n_layers = self.tm.config.num_hidden_layers
            for i in range(0, len(sorted_facts), batch_size):
                b = sorted_facts[i : i + batch_size]
                enc, pos = self.encode(b, mode=mode)
                input_ids = enc["input_ids"].to(self.device)
                attn_mask = enc["attention_mask"].to(self.device)
                pos_d = pos.to(self.device)
                rows = torch.arange(input_ids.shape[0], device=self.device)

                b_e0: list[torch.Tensor] = []
                b_hy: list[torch.Tensor | None] = [None] * n_layers
                b_rd: list[torch.Tensor | None] = [None] * n_layers
                hooks = []

                def _e0_h(mod, inp, out):
                    if not b_e0:
                        b_e0.append(out[rows, pos_d].detach().to(torch.bfloat16).cpu())

                hooks.append(self.tm.embed_tokens.register_forward_hook(_e0_h))
                for k in range(n_layers):
                    def _hy_h(mod, args, kwargs, _k=k):
                        if b_hy[_k] is None:
                            hs = args[0] if args else kwargs["hidden_states"]
                            b_hy[_k] = hs[rows, pos_d].detach().to(torch.bfloat16).cpu()

                    def _rd_h(mod, inp, out, _k=k):
                        if b_rd[_k] is None:
                            b_rd[_k] = out[0][rows, pos_d].detach().to(torch.bfloat16).cpu()

                    hooks.append(self.tm.layers[k].register_forward_pre_hook(_hy_h, with_kwargs=True))
                    hooks.append(self.tm.layers[k].attn_hyper_connection.register_forward_hook(_rd_h))

                try:
                    self.model.generate(
                        input_ids=input_ids,
                        attention_mask=attn_mask,
                        max_new_tokens=1,
                        do_sample=False,
                        pad_token_id=self.tok.pad_token_id,
                        eos_token_id=self.tok.eos_token_id,
                    )
                finally:
                    for h in hooks:
                        h.remove()

                hy_list.append(torch.stack(b_hy, dim=1))
                rd_list.append(torch.stack(b_rd, dim=1))
                e0_list.append(b_e0[0])

            return {
                "hyper": torch.cat(hy_list, dim=0)[inv],
                "read": torch.cat(rd_list, dim=0)[inv],
                "embed_l0": torch.cat(e0_list, dim=0)[inv],
            }

        raise ValueError(f"capture_v3_keys only supports qwen4/inkling, got {self.family}")

    # -------------------------------------------------------------- Driver Identity Verification
    @torch.no_grad()
    def verify_own_key_identity(self, test_facts: list[dict]) -> dict:
        """Verify bit-exactness of custom prefill AND 4/4 own-key identity patching on bs=1 and left-padded bs=4."""
        n = len(test_facts)
        enc, pos = self.encode(test_facts, mode="chat_prefill")
        ids, mask = enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device)
        pos_ids_1d = _left_pad_pos_ids_1d(mask, ids.shape[1], ids.shape[0], self.device, past_seen=0)

        if self.family == "qwen4":
            hf_logits = self.model(input_ids=ids, attention_mask=mask, position_ids=pos_ids_1d, use_cache=True).logits[:, -1, :].float()
            c_out = self._qwen4_prefill(ids, mask, pos=pos.to(self.device), capture_keys=False, use_cache=True)
            max_diff = float((hf_logits - c_out["logits"]).abs().max().item())

            out: dict = {"family": "qwen4", "n": n, "max_logit_diff_vs_hf": round(max_diff, 6), "checks": {}}
            for bs in (1, n):
                gen_un = self.generate_patched(test_facts, batch_size=bs, max_new_tokens=6, mode="chat_prefill")
                keys = self.capture_v3_keys(test_facts, batch_size=bs, mode="chat_prefill")["hyper"]
                gen_id = self.generate_patched(
                    test_facts, patch_vecs=keys[:, 13], depth=13, patch_mode="hyper",
                    batch_size=bs, max_new_tokens=6, mode="chat_prefill",
                )
                exact = sum(a == b for a, b in zip(gen_un, gen_id))
                out["checks"][f"hyper_L13_bs{bs}"] = {
                    "match": f"{exact}/{n}",
                    "exact_count": exact,
                    "unpatched": gen_un,
                    "patched": gen_id,
                }
            out["all_true_identity_passed"] = (
                out["checks"]["hyper_L13_bs1"]["exact_count"] == n
                and out["checks"][f"hyper_L13_bs{n}"]["exact_count"] == n
            )
            return out

        if self.family == "inkling":
            hf_logits = self.model(input_ids=ids, attention_mask=mask, position_ids=pos_ids_1d, use_cache=True).logits[:, -1, :].float()
            c_out = self._inkling_prefill(ids, mask, pos=pos.to(self.device), capture_keys=False, use_cache=True)
            max_diff = float((hf_logits - c_out["logits"]).abs().max().item())

            out = {"family": "inkling", "n": n, "max_logit_diff_vs_hf": round(max_diff, 6), "checks": {}}
            for bs in (1, n):
                gen_un = self.generate_patched(test_facts, batch_size=bs, max_new_tokens=6, mode="chat_prefill")
                keys = self.capture_v3_keys(test_facts, batch_size=bs, mode="chat_prefill")["state"]
                for tag, d_chk, pm_chk, use_dx in (
                    ("hidden_only_d16", 16, "hidden_only", False),
                    ("matched_bank_self_d16", 16, "matched_bank_self", True),
                    ("hs_and_bs_d6_diag", 6, "hs_and_bs", False),
                ):
                    gen_p = self.generate_patched(
                        test_facts,
                        patch_vecs=(None if use_dx else keys[:, d_chk]),
                        depth=d_chk,
                        patch_mode=pm_chk,
                        donor_x_facts=(test_facts if use_dx else None),
                        batch_size=bs,
                        max_new_tokens=6,
                        mode="chat_prefill",
                    )
                    exact = sum(a == b for a, b in zip(gen_un, gen_p))
                    out["checks"][f"{tag}_bs{bs}"] = {
                        "match": f"{exact}/{n}",
                        "exact_count": exact,
                        "unpatched": gen_un,
                        "patched": gen_p,
                    }
            out["all_true_identity_passed"] = all(
                out["checks"][k]["exact_count"] == n
                for k in (
                    "hidden_only_d16_bs1",
                    f"hidden_only_d16_bs{n}",
                    "matched_bank_self_d16_bs1",
                    f"matched_bank_self_d16_bs{n}",
                )
            )
            return out

        raise ValueError(f"verify_own_key_identity unsupported for {self.family}")

    # -------------------------------------------------------------- Patched Generation
    @torch.no_grad()
    def generate_patched(
        self,
        y_facts: list[dict],
        patch_vecs: torch.Tensor | None = None,
        depth: int | None = None,
        patch_mode: str = "full_state",
        stream_scales: torch.Tensor | None = None,
        donor_x_facts: list[dict] | None = None,
        ple_swap_positions: tuple[int, ...] = (1, 2),
        mask_early_kv_at_subj: bool = False,
        mode: str | None = None,
        max_new_tokens: int = 16,
        batch_size: int = 64,
        return_router_jaccard_vs: torch.Tensor | None = None,
        suppress_ple_on_next_tok: bool = False,
    ) -> list[str] | tuple[list[str], dict]:
        from transformers import DynamicCache
        m_eff = mode or self.prompt_mode
        order = sorted(range(len(y_facts)), key=lambda i: len(self.render(y_facts[i], mode=m_eff)[0]))
        inv = [0] * len(y_facts)
        for new_i, old_i in enumerate(order):
            inv[old_i] = new_i
        sorted_y = [y_facts[i] for i in order]
        sorted_vecs = patch_vecs[order] if patch_vecs is not None else None
        sorted_x = [donor_x_facts[i] for i in order] if donor_x_facts is not None else None

        gens_sorted: list[str] = []
        eos_id = self.tok.eos_token_id

        for i in range(0, len(sorted_y), batch_size):
            by = sorted_y[i : i + batch_size]
            enc, pos, subj_spans = self.encode_with_spans(by, mode=m_eff)
            input_ids = enc["input_ids"].to(self.device)
            attn_mask = enc["attention_mask"].to(self.device)
            pv = sorted_vecs[i : i + batch_size] if sorted_vecs is not None else None
            bx = sorted_x[i : i + batch_size] if sorted_x is not None else None

            zero_ple = suppress_ple_on_next_tok or (patch_mode == "ple_zero_pos1")
            do_ple_swap = (self.family == "qwen4") and (bx is not None) and bool(ple_swap_positions) and (not zero_ple)
            is_unpatched = (
                pv is None
                and patch_mode != "matched_bank_self"
                and not zero_ple
                and not do_ple_swap
                and not mask_early_kv_at_subj
            )
            if is_unpatched:
                out = self.model.generate(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tok.pad_token_id,
                    eos_token_id=eos_id,
                )
                gens_sorted += self._decode_outputs(out[:, input_ids.shape[1] :], m_eff)
                continue

            pos_d = pos.to(self.device)
            rows = torch.arange(input_ids.shape[0], device=self.device)
            prompt_len = input_ids.shape[1]

            if self.family == "qwen4":
                hooks = []
                ple_ids = self._qwen4_ple_layer_ids()

                if zero_ple:
                    for pl in ple_ids:
                        def _ple_zero_h(mod, inp, out):
                            if out.shape[1] <= 1:
                                return out
                            oc = out.clone()
                            for r in range(oc.shape[0]):
                                nxt = int(pos_d[r].item()) + 1
                                if 0 <= nxt < oc.shape[1]:
                                    oc[r, nxt] = 0
                            return oc
                        hooks.append(self.tm.layers[pl].ple.register_forward_hook(_ple_zero_h))
                elif do_ple_swap and ple_ids:
                    enc_x, pos_x = self.encode(bx, mode=m_eff)
                    x_ids = enc_x["input_ids"].to(self.device)
                    x_mask = enc_x["attention_mask"].to(self.device)
                    x_pre = self._qwen4_prefill(
                        x_ids,
                        x_mask,
                        pos=pos_x.to(self.device),
                        capture_ple_outputs=True,
                        stop_at_depth=max(ple_ids) + 1,
                    )
                    donor_ple_map = x_pre["ple_outputs"]
                    x_mask_cpu = x_mask.cpu()
                    for pl in ple_ids:
                        if pl not in donor_ple_map:
                            continue
                        d_ple = donor_ple_map[pl]

                        def _ple_swap_h(mod, inp, out, _dple=d_ple, _px=pos_x, _xm=x_mask_cpu):
                            if out.shape[1] <= 1:
                                return out
                            oc = out.clone()
                            for r in range(oc.shape[0]):
                                py = int(pos_d[r].item())
                                px = int(_px[r].item())
                                for off in ple_swap_positions:
                                    ty = py + int(off)
                                    tx = px + int(off)
                                    if 0 <= ty < oc.shape[1] and 0 <= tx < _dple.shape[1] and int(_xm[r, tx].item()) == 1:
                                        oc[r, ty] = _dple[r, tx].to(device=oc.device, dtype=oc.dtype)
                            return oc

                        hooks.append(self.tm.layers[pl].ple.register_forward_hook(_ple_swap_h))

                eff_pm = patch_mode
                if eff_pm == "ple_zero_pos1" and pv is not None:
                    full_dim = self.tm.config.hidden_size * self.tm.config.hc_count
                    eff_pm = "hyper" if pv.shape[-1] == full_dim else "read_bcast"

                if pv is not None and depth is not None:
                    v = pv.to(self.device, self.dtype)
                    if eff_pm in ("hyper", "read_bcast"):
                        if eff_pm == "read_bcast":
                            if stream_scales is not None:
                                sc = stream_scales.to(v.device, v.dtype).view(1, self.tm.config.hc_count, 1)
                                vb = (v.unsqueeze(-2) * sc).flatten(-2)
                            else:
                                vb = v.repeat(1, self.tm.config.hc_count)
                        else:
                            vb = v

                        def _pre_q(mod, args, kwargs, _vb=vb):
                            hs = args[0] if args else kwargs["hidden_states"]
                            if hs.shape[1] <= 1:
                                return args, kwargs
                            hsc = hs.clone()
                            cur = hsc[rows, pos_d]
                            hsc[rows, pos_d] = torch.where(torch.isnan(_vb), cur, _vb)
                            if args:
                                return (hsc,) + tuple(args[1:]), kwargs
                            return args, {**kwargs, "hidden_states": hsc}

                        hooks.append(self.tm.layers[depth].register_forward_pre_hook(_pre_q, with_kwargs=True))
                    elif eff_pm in ("read_transient", "read_attn_and_mlp"):
                        def _rt_q(mod, inp, out, _v=v):
                            if isinstance(out, tuple):
                                mixed = out[0]
                                if mixed.shape[1] <= 1:
                                    return out
                                mc = mixed.clone()
                                cur = mc[rows, pos_d]
                                mc[rows, pos_d] = torch.where(torch.isnan(_v), cur, _v)
                                return (mc,) + tuple(out[1:])
                            if out.shape[1] <= 1:
                                return out
                            mc = out.clone()
                            cur = mc[rows, pos_d]
                            mc[rows, pos_d] = torch.where(torch.isnan(_v), cur, _v)
                            return mc

                        hooks.append(self.tm.layers[depth].attn_hyper_connection.register_forward_hook(_rt_q))
                        if eff_pm == "read_attn_and_mlp" and getattr(self.tm.layers[depth], "mlp_hyper_connection", None) is not None:
                            hooks.append(self.tm.layers[depth].mlp_hyper_connection.register_forward_hook(_rt_q))
                    else:
                        raise ValueError(f"Unknown Qwen4 patch_mode={patch_mode}")

                if mask_early_kv_at_subj and depth is not None and depth > 0:
                    for lk in range(depth):
                        def _mask_pre_q(mod, args, kwargs, _spans=subj_spans):
                            hs = args[0] if args else kwargs["hidden_states"]
                            if hs.shape[1] > 1:
                                return args, kwargs
                            am = kwargs.get("attention_mask")
                            if isinstance(am, torch.Tensor):
                                kwargs = {
                                    **kwargs,
                                    "attention_mask": _mask_attention_tensor_at_spans(
                                        am, _spans, hs.shape[0], am.shape[-1], hs.device, hs.dtype
                                    ),
                                }
                            return args, kwargs

                        def _zero_v_post_q(mod, args, kwargs, out, _lk=lk, _spans=subj_spans, _plen=prompt_len):
                            hs = args[0] if args else kwargs["hidden_states"]
                            if hs.shape[1] > 1:
                                cache_obj = kwargs.get("cache") or kwargs.get("past_key_values")
                                _zero_cache_values_at_spans(cache_obj, _lk, _spans, _plen)
                            return out

                        hooks.append(self.tm.layers[lk].register_forward_pre_hook(_mask_pre_q, with_kwargs=True))
                        hooks.append(self.tm.layers[lk].register_forward_hook(_zero_v_post_q, with_kwargs=True))

                try:
                    out = self.model.generate(
                        input_ids=input_ids,
                        attention_mask=attn_mask,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        pad_token_id=self.tok.pad_token_id,
                        eos_token_id=eos_id,
                    )
                finally:
                    for h in hooks:
                        h.remove()
                gens_sorted += self._decode_outputs(out[:, input_ids.shape[1] :], m_eff)
                continue

            if self.family == "inkling":
                donor_state_b = None
                donor_pos_b = None
                if patch_mode == "matched_bank_self":
                    src_x = bx if bx is not None else by
                    enc_x, pos_x = self.encode(src_x, mode=m_eff)
                    donor_pos_b = pos_x.to(self.device)
                    donor_state_b = self._inkling_prefill(
                        enc_x["input_ids"].to(self.device),
                        enc_x["attention_mask"].to(self.device),
                        pos=donor_pos_b,
                        use_cache=True,
                        stop_at_depth=depth,
                    )

                orig_fwd = self.tm.forward
                from transformers.modeling_outputs import MoeModelOutputWithPast
                sched, ls, le = self._inkling_schedule()
                nl = le - ls

                def _patched_tm_fwd(
                    input_ids=None,
                    attention_mask=None,
                    position_ids=None,
                    cache=None,
                    inputs_embeds=None,
                    use_cache=None,
                    **kwargs,
                ):
                    seq_len = input_ids.shape[1] if input_ids is not None else inputs_embeds.shape[1]
                    if seq_len <= 1 and not mask_early_kv_at_subj:
                        return orig_fwd(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            position_ids=position_ids,
                            cache=cache,
                            inputs_embeds=inputs_embeds,
                            use_cache=use_cache,
                            **kwargs,
                        )

                    from transformers.models.inkling2_loop import modeling_inkling2_loop as ink_mod

                    tm = self.tm
                    cfg = tm.config
                    if inputs_embeds is None:
                        inputs_embeds = tm.embed_tokens(input_ids)
                    if use_cache and cache is None:
                        cache = DynamicCache(config=cfg)
                    past_seen = cache.get_seq_length() if cache is not None else 0
                    if position_ids is None:
                        position_ids = _left_pad_pos_ids_1d(
                            attention_mask if not isinstance(attention_mask, dict) else None,
                            inputs_embeds.shape[1],
                            inputs_embeds.shape[0],
                            inputs_embeds.device,
                            past_seen=past_seen,
                        )
                    if not isinstance(causal_mask_mapping := attention_mask, dict):
                        mkw = dict(
                            config=cfg,
                            inputs_embeds=inputs_embeds,
                            attention_mask=attention_mask,
                            cache=cache,
                            position_ids=position_ids,
                        )
                        if "cache_position" in kwargs and kwargs["cache_position"] is not None:
                            mkw["cache_position"] = kwargs["cache_position"]
                        causal_mask_mapping = {
                            "full_attention": ink_mod.create_causal_mask(**mkw),
                            "sliding_attention": ink_mod.create_sliding_window_causal_mask(**mkw),
                            "linear_attention": ink_mod.create_recurrent_attention_mask(**mkw),
                        }
                    rel_dist = {
                        "full_attention": ink_mod.get_relative_distance(inputs_embeds, cache, is_sliding=False, **kwargs),
                        "sliding_attention": ink_mod.get_relative_distance(inputs_embeds, cache, is_sliding=True, **kwargs),
                    }
                    if cache is not None and len(cache.layers) == cfg.num_hidden_layers:
                        lcl = cache.layers[ls:le]
                        cache.layers += [copy.deepcopy(layer) for layer in lcl * (cfg.loop_num_passes - 1)]

                    early_mask_mapping = None
                    if seq_len <= 1 and mask_early_kv_at_subj:
                        k_tot = past_seen + seq_len
                        early_mask_mapping = dict(causal_mask_mapping)
                        for mtype in ("full_attention", "sliding_attention"):
                            base_m = causal_mask_mapping.get(mtype)
                            if base_m is None or isinstance(base_m, torch.Tensor):
                                k_len = base_m.shape[-1] if isinstance(base_m, torch.Tensor) else k_tot
                                early_mask_mapping[mtype] = _mask_attention_tensor_at_spans(
                                    base_m, subj_spans, inputs_embeds.shape[0], k_len, inputs_embeds.device, inputs_embeds.dtype
                                )

                    hs = inputs_embeds
                    bs = inputs_embeds.new_zeros(*inputs_embeds.shape[:-1], 0, inputs_embeds.shape[-1])
                    pre_hs = pre_bs = prev_hs = prev_bs = None
                    n_pre_b = 1

                    for kk, ph, pi, li, mi, lyr in sched:
                        if kk == ls:
                            pre_hs, pre_bs = hs, bs
                            n_pre_b = pre_bs.shape[-2]
                        elif ph == "loop" and pi >= 1 and li == 0:
                            prev_bs = bs[..., n_pre_b + 1 :, :]
                            prev_hs = hs
                            hs, bs = pre_hs, pre_bs

                        rh = None
                        if seq_len > 1 and depth == kk and (pv is not None or patch_mode == "matched_bank_self"):
                            v = pv.to(hs.device) if pv is not None else None
                            hs, bs, pre_hs, pre_bs, prev_hs, prev_bs, rh = self._apply_inkling_patch(
                                patch_mode=patch_mode,
                                v=v,
                                hs=hs,
                                bs=bs,
                                pre_hs=pre_hs,
                                pre_bs=pre_bs,
                                prev_hs=prev_hs,
                                prev_bs=prev_bs,
                                rows=rows,
                                pos_d=pos_d,
                                lyr=lyr,
                                donor_state=donor_state_b,
                                donor_pos=donor_pos_b,
                            )

                        use_map = early_mask_mapping if (early_mask_mapping is not None and depth is not None and kk < depth) else causal_mask_mapping
                        try:
                            if ph == "loop" and pi >= 1:
                                co = cfg.num_hidden_layers + (pi - 1) * nl - ls
                                msgs = tm.message_input(prev_bs, prev_hs, li)
                                nhs = lyr(
                                    hs,
                                    bs,
                                    msgs,
                                    attention_mask=use_map[lyr.attention_type],
                                    relative_distance=rel_dist[lyr.attention_type],
                                    conv_mask=causal_mask_mapping["linear_attention"],
                                    cache=cache,
                                    cache_offset=co,
                                    position_ids=position_ids,
                                    **kwargs,
                                )
                            else:
                                nhs = lyr(
                                    hs,
                                    bs,
                                    attention_mask=use_map[lyr.attention_type],
                                    relative_distance=rel_dist[lyr.attention_type],
                                    conv_mask=causal_mask_mapping["linear_attention"],
                                    cache=cache,
                                    position_ids=position_ids,
                                    **kwargs,
                                )
                        finally:
                            if rh is not None:
                                rh.remove()

                        if seq_len > 1 and mask_early_kv_at_subj and depth is not None and kk < depth:
                            c_idx = (cfg.num_hidden_layers + (pi - 1) * nl - ls + mi) if (ph == "loop" and pi >= 1) else mi
                            _zero_cache_values_at_spans(cache, c_idx, subj_spans, prompt_len)

                        if lyr.is_block_boundary:
                            bs = torch.cat([bs.to(hs.device), hs.unsqueeze(-2)], dim=-2)
                        hs = nhs

                    lhs = tm.final_input(bs, hs)[0]
                    lhs = tm.norm(lhs).to(inputs_embeds.dtype)
                    return MoeModelOutputWithPast(last_hidden_state=lhs, cache=cache)

                self.tm.forward = _patched_tm_fwd
                try:
                    out = self.model.generate(
                        input_ids=input_ids,
                        attention_mask=attn_mask,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        pad_token_id=self.tok.pad_token_id,
                        eos_token_id=eos_id,
                    )
                finally:
                    self.tm.forward = orig_fwd
                gens_sorted += self._decode_outputs(out[:, input_ids.shape[1] :], m_eff)
                continue

            raise ValueError(self.family)

        gens_out = [gens_sorted[i] for i in inv]
        if return_router_jaccard_vs is not None and patch_vecs is not None and depth is not None:
            jacc = self.compute_moe_router_jaccard(
                y_facts=y_facts,
                vecs_hat=patch_vecs,
                vecs_self=return_router_jaccard_vs,
                depth=depth,
                patch_mode=patch_mode,
                stream_scales=stream_scales,
                batch_size=min(batch_size, 32),
                mode=m_eff,
            )
            return gens_out, jacc
        return gens_out

    # -------------------------------------------------------------- MoE Router Jaccard Probe
    @torch.no_grad()
    def compute_moe_router_jaccard(
        self,
        y_facts: list[dict],
        vecs_hat: torch.Tensor,
        vecs_self: torch.Tensor,
        depth: int,
        patch_mode: str = "hyper",
        stream_scales: torch.Tensor | None = None,
        batch_size: int = 32,
        mode: str | None = None,
    ) -> dict:
        """Measure top-k MoE router Jaccard overlap between transferred `vecs_hat` and `vecs_self` across layers >= depth."""
        m_eff = mode or self.prompt_mode
        top_k = int(getattr(self.tm.config, "num_experts_per_tok", getattr(self.tm.config, "top_k", 8)))
        n = len(y_facts)
        order = sorted(range(n), key=lambda i: len(self.render(y_facts[i], mode=m_eff)[0]))
        inv = [0] * n
        for new_i, old_i in enumerate(order):
            inv[old_i] = new_i
        sorted_y = [y_facts[i] for i in order]
        s_hat = vecs_hat[order]
        s_self = vecs_self[order]

        per_ex_pos_all: list[float] = []
        per_ex_last_all: list[float] = []
        per_layer_pos: dict[int, list[float]] = defaultdict(list)
        per_layer_last: dict[int, list[float]] = defaultdict(list)

        def _capture_batch_routes(input_ids, attn_mask, pos_d, pv):
            B, T = input_ids.shape
            rows = torch.arange(B, device=self.device)
            captured: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            hooks = []

            if self.family == "qwen4":
                for lk in range(depth, self.tm.config.num_hidden_layers):
                    gate = _find_router_module(self.tm.layers[lk])
                    if gate is None:
                        continue

                    def _gh(mod, inp, out, _lk=lk):
                        ex = _extract_topk_experts(out, B, T, default_k=top_k)
                        if ex is not None:
                            captured[_lk] = (ex[rows, pos_d].cpu(), ex[:, -1].cpu())

                    hooks.append(gate.register_forward_hook(_gh))
                try:
                    self._qwen4_prefill(
                        input_ids, attn_mask, pos=pos_d, patch_vecs=pv, patch_depth=depth,
                        patch_mode=patch_mode, stream_scales=stream_scales, use_cache=False,
                    )
                finally:
                    for h in hooks:
                        h.remove()
            elif self.family == "inkling":
                sched, _, _ = self._inkling_schedule()
                call_counter: dict[int, list[int]] = defaultdict(list)
                for kk, _, _, _, mi, _ in sched:
                    call_counter[mi].append(kk)
                seen_calls: dict[int, int] = defaultdict(int)
                for mi, lyr in enumerate(self.tm.layers):
                    gate = _find_router_module(lyr)
                    if gate is None:
                        continue

                    def _gh_i(mod, inp, out, _mi=mi):
                        idx_c = seen_calls[_mi]
                        seen_calls[_mi] += 1
                        if idx_c < len(call_counter[_mi]):
                            kk = call_counter[_mi][idx_c]
                            if kk >= depth:
                                ex = _extract_topk_experts(out, B, T, default_k=top_k)
                                if ex is not None:
                                    captured[kk] = (ex[rows, pos_d].cpu(), ex[:, -1].cpu())

                    hooks.append(gate.register_forward_hook(_gh_i))
                try:
                    self._inkling_prefill(
                        input_ids, attn_mask, pos=pos_d, patch_vecs=pv, patch_depth=depth,
                        patch_mode=patch_mode, use_cache=False,
                    )
                finally:
                    for h in hooks:
                        h.remove()
            return captured

        def _row_jacc(a_row: list[int], b_row: list[int]) -> float:
            sa, sb = set(a_row), set(b_row)
            return len(sa & sb) / max(len(sa | sb), 1)

        for i in range(0, n, batch_size):
            by = sorted_y[i : i + batch_size]
            enc, pos = self.encode(by, mode=m_eff)
            ids = enc["input_ids"].to(self.device)
            am = enc["attention_mask"].to(self.device)
            pos_d = pos.to(self.device)
            r_hat = _capture_batch_routes(ids, am, pos_d, s_hat[i : i + batch_size])
            r_self = _capture_batch_routes(ids, am, pos_d, s_self[i : i + batch_size])

            common_layers = sorted(set(r_hat.keys()) & set(r_self.keys()))
            for bi in range(len(by)):
                p_vals, l_vals = [], []
                for lk in common_layers:
                    jp = _row_jacc(r_hat[lk][0][bi].tolist(), r_self[lk][0][bi].tolist())
                    jl = _row_jacc(r_hat[lk][1][bi].tolist(), r_self[lk][1][bi].tolist())
                    p_vals.append(jp)
                    l_vals.append(jl)
                    per_layer_pos[lk].append(jp)
                    per_layer_last[lk].append(jl)
                per_ex_pos_all.append(sum(p_vals) / max(len(p_vals), 1) if p_vals else 0.0)
                per_ex_last_all.append(sum(l_vals) / max(len(l_vals), 1) if l_vals else 0.0)

        ex_pos = [round(per_ex_pos_all[i], 4) for i in inv]
        ex_last = [round(per_ex_last_all[i], 4) for i in inv]
        return {
            "top_k": top_k,
            "layers_audited": sorted(per_layer_pos.keys()),
            "per_example_pos_jaccard": ex_pos,
            "per_example_last_jaccard": ex_last,
            "mean_pos_jaccard": round(sum(ex_pos) / max(len(ex_pos), 1), 4),
            "mean_last_jaccard": round(sum(ex_last) / max(len(ex_last), 1), 4),
            "per_layer_pos_jaccard": {str(k): round(sum(v) / len(v), 4) for k, v in sorted(per_layer_pos.items())},
            "per_layer_last_jaccard": {str(k): round(sum(v) / len(v), 4) for k, v in sorted(per_layer_last.items())},
        }

    # -------------------------------------------------------------- Stage-1 Length-Sorted Prefix Caching
    @torch.no_grad()
    def prepare_recipient_prefix_batches(
        self,
        y_facts: list[dict],
        x_facts: list[dict],
        depth: int,
        batch_size: int = 32,
        mode: str | None = None,
    ) -> list[dict]:
        """Length-sorted prefix caching with left-pad-corrected `position_ids` and original-order index mapping."""
        m_eff = mode or self.prompt_mode
        order = sorted(range(len(y_facts)), key=lambda i: len(self.render(y_facts[i], mode=m_eff)[0]))
        batches = []
        for i in range(0, len(order), batch_size):
            orig_idx = order[i : i + batch_size]
            by = [y_facts[j] for j in orig_idx]
            bx = [x_facts[j] for j in orig_idx]
            enc, pos = self.encode(by, mode=m_eff)
            input_ids = enc["input_ids"].to(self.device)
            attn_mask = enc["attention_mask"].to(self.device)
            pos_d = pos.to(self.device)
            if self.family == "inkling":
                st = self._inkling_prefill(input_ids, attn_mask, stop_at_depth=depth)
            elif self.family == "qwen4":
                st = self._qwen4_prefill(input_ids, attn_mask, stop_at_depth=depth)
            else:
                raise ValueError(self.family)
            x_tok = torch.tensor([self.answer_first_token_id(f["answer"]) for f in bx], device=self.device)
            y_tok = torch.tensor([self.answer_first_token_id(f["answer"]) for f in by], device=self.device)
            batches.append(
                {
                    "orig_indices": orig_idx,
                    "pos": pos_d,
                    "state": st,
                    "x_tok": x_tok,
                    "y_tok": y_tok,
                    "x_answers": [f["answers"] for f in bx],
                }
            )
        return batches

    @torch.no_grad()
    def eval_patched_from_prefix(
        self,
        prefix_batches: list[dict],
        patch_vecs: torch.Tensor,
        depth: int,
        patch_mode: str = "full_state",
        stream_scales: torch.Tensor | None = None,
    ) -> dict:
        top1_hits = 0
        ans_prefix_hits = 0
        logprob_x_sum = 0.0
        margin_xy_sum = 0.0
        total = 0
        for b in prefix_batches:
            pv = patch_vecs[b["orig_indices"]]
            if self.family == "inkling":
                res = self._inkling_prefill(
                    None,
                    None,
                    pos=b["pos"],
                    patch_vecs=pv,
                    patch_depth=depth,
                    patch_mode=patch_mode,
                    resume_state=b["state"],
                )
            elif self.family == "qwen4":
                res = self._qwen4_prefill(
                    None,
                    None,
                    pos=b["pos"],
                    patch_vecs=pv,
                    patch_depth=depth,
                    patch_mode=patch_mode,
                    stream_scales=stream_scales,
                    resume_state=b["state"],
                )
            else:
                raise ValueError(self.family)
            logits = res["logits"]
            lprobs = F.log_softmax(logits, dim=-1)
            rows = torch.arange(logits.shape[0], device=logits.device)
            lp_x = lprobs[rows, b["x_tok"]]
            lp_y = lprobs[rows, b["y_tok"]]
            pred_ids = logits.argmax(dim=-1)
            top1_hits += int((pred_ids == b["x_tok"]).sum().item())
            dec_toks = [self.tok.decode([pid]).strip().lower() for pid in pred_ids.tolist()]
            for dt, aliases in zip(dec_toks, b["x_answers"]):
                ndt = norm(dt)
                if ndt and any(norm(a).startswith(ndt) and len(ndt) >= 2 for a in aliases):
                    ans_prefix_hits += 1
            logprob_x_sum += float(lp_x.sum().item())
            margin_xy_sum += float((lp_x - lp_y).sum().item())
            total += logits.shape[0]
        return {
            "top1_exact_tok": top1_hits / max(total, 1),
            "top1_alias_prefix": ans_prefix_hits / max(total, 1),
            "mean_logprob_x": logprob_x_sum / max(total, 1),
            "mean_logodds_x_vs_y": margin_xy_sum / max(total, 1),
            "n": total,
        }
