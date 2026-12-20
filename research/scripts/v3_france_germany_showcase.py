"""Live held-out France <-> Germany showcase capture for strict two-model v3 (Qwen4-35B-A3B-FP8 <-> Inkling-2-Mini).
Strictly excludes both "France" and "Germany" from split["train"] before fitting pure_isometric_sR maps
at locked v3 primary layers (Q L6 read -> I d=6 state; I d=12 read -> Q L11 hyper) across both
chat_prefill and natural_qa key spaces.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from plato.facts import by_id
from plato.v3_engine import (
    V3LM,
    apply_map_v3,
    fact_to_qa,
    fit_procrustes_v3,
    is_correct_clean,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"

FRANCE_ID = 562847
GERMANY_ID = 1363778


def eval_pair_run(
    lm: V3LM,
    fx: dict,
    fy: dict,
    patch_vec: torch.Tensor | None,
    depth: int | None,
    patch_mode: str,
    mode: str,
    max_new_tokens: int,
) -> dict:
    pv = patch_vec.unsqueeze(0) if patch_vec is not None else None
    gen = lm.generate_patched(
        [fy],
        patch_vecs=pv,
        depth=depth,
        patch_mode=patch_mode,
        mode=mode,
        max_new_tokens=max_new_tokens,
        batch_size=1,
    )[0]
    sc_donor = is_correct_clean(gen, fx["answers"])
    sc_recip = is_correct_clean(gen, fy["answers"])
    qa_prompt, _, _ = fact_to_qa(fy)
    return {
        "donor_subject": fx["subject"],
        "donor_answer": fx["answer"],
        "recipient_subject": fy["subject"],
        "recipient_answer": fy["answer"],
        "prompt_cloze": fy["prompt"],
        "prompt_qa": qa_prompt,
        "mode": mode,
        "depth": depth,
        "patch_mode": patch_mode,
        "max_new_tokens": max_new_tokens,
        "generation": gen,
        "donor_score": sc_donor,
        "recipient_score": sc_recip,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--direction", choices=["q2i", "i2q"], required=True)
    ap.add_argument("--capture-only", action="store_true", help="Save recipient keys locally and exit before fitting.")
    args = ap.parse_args()

    t0 = time.time()
    facts = by_id()
    f_fr = facts[FRANCE_ID]
    f_de = facts[GERMANY_ID]
    assert f_fr["subject"] == "France" and f_fr["answer"] == "Paris"
    assert f_de["subject"] == "Germany" and f_de["answer"] == "Berlin"
    fg_facts = [f_fr, f_de]

    sp = json.loads((DATA / "splits" / "v3_two_model.json").read_text())
    tr_ids = [i for i in sp["train"] if facts[i]["subject"] not in ("France", "Germany")]
    tr_subjs = [facts[i]["subject"] for i in tr_ids]
    assert "France" not in tr_subjs and "Germany" not in tr_subjs
    print(f"[{args.direction}] Strictly held-out train count: {len(tr_ids)} (0 France/Germany overlap)", flush=True)

    is_q2i = args.direction == "q2i"
    model_id = "thinkingmachines/Inkling-2-Mini" if is_q2i else "Qwen/Qwen4-35B-A3B-FP8"
    my_tag = "inkling" if is_q2i else "qwen4"
    peer_tag = "qwen4" if is_q2i else "inkling"
    (DATA / "keys").mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    my_pt = DATA / "keys" / f"v3_fg_{my_tag}.pt"
    peer_pt = DATA / "keys" / f"v3_fg_{peer_tag}.pt"

    print(f"[{args.direction}] Loading {model_id}...", flush=True)
    lm = V3LM(model_id, prompt_mode="chat_prefill").load()

    print(f"[{args.direction}] Capturing France & Germany keys (main + natural_qa)...", flush=True)
    fg_main = lm.capture_v3_keys(fg_facts, batch_size=2, mode="chat_prefill")
    fg_qa = lm.capture_v3_keys(fg_facts, batch_size=2, mode="natural_qa")
    torch.save({"ids": [FRANCE_ID, GERMANY_ID], "main": fg_main, "natural_qa": fg_qa}, my_pt)

    if args.capture_only:
        print(f"Saved {my_pt}")
        return
    if not peer_pt.is_file():
        raise SystemExit("Run --capture-only for the opposite direction first.")

    my_fg = torch.load(my_pt, weights_only=True)
    peer_fg = torch.load(peer_pt, weights_only=True)

    # Load full v3 training keys
    q_data = torch.load(DATA / "keys" / "v3_Qwen4-35B-A3B-FP8.pt", weights_only=True)
    i_data = torch.load(DATA / "keys" / "v3_Inkling-2-Mini.pt", weights_only=True)
    q_row = {fid: r for r, fid in enumerate(q_data["ids"])}
    i_row = {fid: r for r, fid in enumerate(i_data["ids"])}
    q_qrow = {fid: r for r, fid in enumerate(q_data["qa_ids"])}
    i_qrow = {fid: r for r, fid in enumerate(i_data["qa_ids"])}

    def get_K(T, rmap, ids, d):
        return T[[rmap[i] for i in ids], d].float()

    if is_q2i:
        la, lb, pm_pri = 6, 6, "full_state"
        ZA_tr_main = get_K(q_data["main"]["read"], q_row, tr_ids, la)
        ZB_tr_main = get_K(i_data["main"]["state"], i_row, tr_ids, lb)
        ZA_tr_qa = get_K(q_data["natural_qa"]["read"], q_qrow, tr_ids, la)
        ZB_tr_qa = get_K(i_data["natural_qa"]["state"], i_qrow, tr_ids, lb)
        donor_main = peer_fg["main"]["read"][:, la].float()       # [2, 2048]
        donor_qa = peer_fg["natural_qa"]["read"][:, la].float()   # [2, 2048]
        self_main = my_fg["main"]["state"][:, lb].float()         # [2, 2304]
        self_qa = my_fg["natural_qa"]["state"][:, lb].float()     # [2, 2304]
    else:
        la, lb, pm_pri = 12, 11, "hyper"
        ZA_tr_main = get_K(i_data["main"]["read"], i_row, tr_ids, la)
        ZB_tr_main = get_K(q_data["main"]["hyper"], q_row, tr_ids, lb)
        ZA_tr_qa = get_K(i_data["natural_qa"]["read"], i_qrow, tr_ids, la)
        ZB_tr_qa = get_K(q_data["natural_qa"]["hyper"], q_qrow, tr_ids, lb)
        donor_main = peer_fg["main"]["read"][:, la].float()       # [2, 2304]
        donor_qa = peer_fg["natural_qa"]["read"][:, la].float()   # [2, 2304]
        self_main = my_fg["main"]["hyper"][:, lb].float()         # [2, 8192]
        self_qa = my_fg["natural_qa"]["hyper"][:, lb].float()     # [2, 8192]

    print(f"[{args.direction}] Fitting pure_isometric_sR maps (main + natural_qa) on {len(tr_ids)} train facts...", flush=True)
    m_main = fit_procrustes_v3(ZA_tr_main, ZB_tr_main, pca_k=None, outlier_ratio=0.0, fill="mean", subject_groups=tr_subjs, n_cv_folds=5)
    m_qa = fit_procrustes_v3(ZA_tr_qa, ZB_tr_qa, pca_k=None, outlier_ratio=0.0, fill="mean", subject_groups=tr_subjs, n_cv_folds=5)

    rot_main = apply_map_v3(m_main, donor_main)   # [2, dB] (idx 0 = France, idx 1 = Germany)
    rot_qa = apply_map_v3(m_qa, donor_qa)         # [2, dB]

    out = {
        "direction": args.direction,
        "recipient_model": model_id,
        "donor_layer": la,
        "recipient_layer": lb,
        "primary_patch_mode": pm_pri,
        "n_train": len(tr_ids),
        "held_out_verified": True,
        "map_main_meta": {"s": m_main["s"], "n_outA": m_main["n_outA"], "n_outB": m_main["n_outB"], "effective_rank": m_main["effective_rank"]},
        "map_qa_meta": {"s": m_qa["s"], "n_outA": m_qa["n_outA"], "n_outB": m_qa["n_outB"], "effective_rank": m_qa["effective_rank"]},
        "unpatched_baselines": {},
        "swaps": {},
    }

    # Unpatched baselines for France and Germany
    for tag, fact in [("France", f_fr), ("Germany", f_de)]:
        out["unpatched_baselines"][tag] = {
            "natural_qa": eval_pair_run(lm, fact, fact, None, None, pm_pri, "natural_qa", 24),
            "chat_prefill": eval_pair_run(lm, fact, fact, None, None, pm_pri, "chat_prefill", 24),
            "chat_think": eval_pair_run(lm, fact, fact, None, None, pm_pri, "chat_think", 180),
        }

    # Both swap pairs: France -> Germany (donor=0, recip=1) and Germany -> France (donor=1, recip=0)
    for swap_name, dx, dy in [("France_to_Germany", 0, 1), ("Germany_to_France", 1, 0)]:
        fx, fy = fg_facts[dx], fg_facts[dy]
        res = {
            "direct_natural_qa": eval_pair_run(lm, fx, fy, rot_qa[dx], lb, pm_pri, "natural_qa", 24),
            "direct_natural_qa_self_swap": eval_pair_run(lm, fx, fy, self_qa[dx], lb, pm_pri, "natural_qa", 24),
            "cloze_prefill": eval_pair_run(lm, fx, fy, rot_main[dx], lb, pm_pri, "chat_prefill", 24),
            "cloze_prefill_self_swap": eval_pair_run(lm, fx, fy, self_main[dx], lb, pm_pri, "chat_prefill", 24),
            "active_think_180": eval_pair_run(lm, fx, fy, rot_qa[dx], lb, pm_pri, "chat_think", 180),
            "active_think_180_self_swap": eval_pair_run(lm, fx, fy, self_qa[dx], lb, pm_pri, "chat_think", 180),
        }
        if is_q2i:
            res["anchor_off_natural_qa"] = eval_pair_run(lm, fx, fy, rot_qa[dx], lb, "hs_and_bs", "natural_qa", 24)
            res["anchor_off_cloze_prefill"] = eval_pair_run(lm, fx, fy, rot_main[dx], lb, "hs_and_bs", "chat_prefill", 24)
        out["swaps"][swap_name] = res

    out["elapsed_sec"] = round(time.time() - t0, 1)
    RESULTS.mkdir(exist_ok=True)
    out_path = RESULTS / f"v3_fg_{args.direction}.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"[{args.direction}] DONE in {out['elapsed_sec']}s -> {out_path}", flush=True)

    # The viewer consumes the two direction records under one key each.
    paths = {tag: RESULTS / f"v3_fg_{tag}.json" for tag in ("q2i", "i2q")}
    if all(p.is_file() for p in paths.values()):
        combined = {tag: json.loads(p.read_text()) for tag, p in paths.items()}
        (RESULTS / "v3_france_germany_showcase.json").write_text(json.dumps(combined, indent=2))

    # Compact console printout
    for sname, sdict in out["swaps"].items():
        print(f"\n=== [{args.direction}] {sname} ===", flush=True)
        for cname, cval in sdict.items():
            print(f"  {cname:30s}: {cval['generation']!r} | donor_hit={cval['donor_score']['relaxed']}/{cval['donor_score']['strict_noretract']} | ret={cval['donor_score']['has_retraction']} | recip_hit={cval['recipient_score']['relaxed']}", flush=True)


if __name__ == "__main__":
    main()
