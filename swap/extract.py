"""Reconstruct the viewer example from local captures and Qwen4 gate weights.

Run from research/ with Apple MPS. See "Regenerate the example" in
research/README.md for the cache layout and how to save the JSON output.
"""
import contextlib
import json
from pathlib import Path
import sys

import torch
from safetensors import safe_open
from plato.facts import by_id
from plato.v3_engine import V3LM, apply_map_v3, fit_procrustes_v3

keys = Path("data/keys")
runs = json.loads(Path("results/v3_france_germany_showcase.json").read_text())
facts = by_id()
pair = [562847, 1363778]
train = [i for i in json.loads(Path("data/splits/v3_two_model.json").read_text())["train"]
         if facts[i]["subject"] not in ("France", "Germany")]


def capture(tag, model):
    saved = torch.load(keys / f"v3_fg_{tag}.pt", weights_only=True, mmap=True)
    assert saved["ids"] == pair
    data = torch.load(keys / f'v3_{model.split("/")[-1]}.pt', weights_only=True, mmap=True)
    index = {v: i for i, v in enumerate(data["qa_ids"])}
    rows = [index[i] for i in train]
    tokenizer = V3LM(model, device="cpu")
    tokens = []
    for i in pair:
        enc, pos = tokenizer.encode([facts[i]], mode="natural_qa")
        token = int(enc["input_ids"][0, pos.item()])
        tokens.append(dict(position=pos.item(), id=token, text=tokenizer.tok.decode([token])))
    if tag == "inkling":
        cfg = tokenizer.cfg.text_config
        assert cfg.n_layers_per_attn_res_block == 6
        assert torch.equal(saved["natural_qa"]["state"][:, 0], saved["natural_qa"]["embed_l0"])
        assert torch.equal(saved["natural_qa"]["read"][:, 12], saved["natural_qa"]["read_v"][:, 12])
    return data["natural_qa"], rows, saved["natural_qa"], tokens


def gate_terms(streams, expected):
    # Only materialize the three tensors for the layer-6 read. Keep all
    # checkpoint weights on the Studio and export example activations only.
    base = next(Path(".hf/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots").iterdir())
    files = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
    def load(part):
        name = f"model.language_model.layers.6.attn_hyper_connection.{part}.weight"
        with safe_open(base / files[name], framework="pt") as f:
            return f.get_tensor(name).bfloat16().to("mps")
    raw = streams.to("mps").float().reshape(4,2048)
    norm = raw * torch.rsqrt(raw.square().mean(-1,keepdim=True)+1e-6)
    norm = (norm.flatten() * (1+load("hc_norm").float())).bfloat16()
    linear = torch.nn.functional.linear
    # Match the batched prefill kernel. Each token is gated independently.
    mixed = linear(norm.expand(80,-1).contiguous(),load("input_mix_weight_down"))
    gates = linear(torch.nn.functional.silu(mixed / 4),load("input_mix_weight_up")).sigmoid()[0]
    products = (norm*gates).reshape(4,2048)
    read = products.mean(0).cpu()
    assert torch.equal(read, expected)
    print("Recomputed gate match",int((read==expected).sum()),"of",expected.numel(), file=sys.stderr)
    return dict(norm=norm.cpu(), gates=gates.cpu(), products=products.cpu(), replayRead=read)


def verify_destinations(values, pos):
    # Exercise the generation hook at the subject position, with one saved
    # embedding and no previous pass. Include a neighboring token as a guard.
    hs = torch.zeros(1, pos + 2, 2304, dtype=torch.bfloat16)
    bs = hs.unsqueeze(-2).clone()
    hs[0, pos] = values["before"]
    bs[0, pos, 0] = values["snapshot"]
    for mode in ("full_state", "hs_and_bs"):
        patched = V3LM._apply_inkling_patch(
            None, mode, values["mapped"][None], hs, bs, hs, bs, None, None,
            torch.tensor([0]), torch.tensor([pos]), None)
        for j, tensor in enumerate(patched[:4]):
            expected = (hs, bs)[j % 2].clone()
            if j < 2 or mode == "full_state":
                expected[0, pos] = values["after"]
            assert torch.equal(tensor, expected)
        print("Verified all four hook destinations", mode, file=sys.stderr)


def replay(key, donor, recipient, field):
    run = runs[key]
    a, b = run["donor_layer"], run["recipient_layer"]
    assert len(train) == run["n_train"] == 724
    d, di, dx, dt = donor
    r, ri, rx, rt = recipient
    fit = fit_procrustes_v3(d["read"][di, a].float(), r[field][ri, b].float(),
                            pca_k=None, outlier_ratio=0., fill="mean",
                            subject_groups=[facts[i]["subject"] for i in train], n_cv_folds=5)
    meta = run["map_qa_meta"]
    print(key, meta, fit["s"], fit["effective_rank"], dt[0], rt[1], file=sys.stderr)
    assert fit["s"] == meta["s"] and fit["effective_rank"] == meta["effective_rank"]
    assert fit["kA"].all() and fit["kB"].all()
    assert (fit["scaleA"] == 1).all() and (fit["scaleB"] == 1).all()
    x = dx["read"][:, a].float()
    out = apply_map_v3(fit, x)[0]
    centered = x - fit["muA"]
    matrix = fit["R"]
    dot = (centered @ matrix.T)[0]
    assert torch.equal(fit["muB"].flatten() + fit["s"] * dot, out)
    # For each output show the largest absolute term, keeping the full dot product.
    strongest = (matrix * centered[0]).abs().argmax(dim=1)
    weights = matrix[torch.arange(out.numel()), strongest]
    values = dict(input=x[0], before=rx[field][1, b], after=out.bfloat16(),
                  mapped=out, donorMean=fit["muA"], recipientMean=fit["muB"],
                  dot=dot, weight=weights)
    terms = (matrix * centered[0]).abs().topk(3, dim=1).indices
    values["indices"] = terms
    values["coeffs"] = matrix.gather(1,terms)
    values["firstRow"] = matrix[0]
    # Each overview cell covers a contiguous block of the fitted R. No
    # subsampling. The original coefficients for row 0 remain separate.
    height, width = matrix.shape
    assert height % 64 == 0 and width % 64 == 0
    values["mapRms"] = matrix.reshape(64, height // 64, 64, width // 64).square().mean((1, 3)).sqrt()
    if key == "q2i":
        values["snapshot"] = rx["state"][1, 0]
        verify_destinations(values, rt[1]["position"])
        values["streams"] = dx["hyper"][0, a]
        values.update(gate_terms(values["streams"],x[0]))
    else:
        values["depthInputs"] = dx["state"][0, [0,6,12]]
    return dict(source=dt[0], target=rt[1], rank=meta["effective_rank"], scale=meta["s"],
                strongest=strongest.tolist(),
                **{k: v.float().flatten().tolist() for k, v in values.items()})


with contextlib.redirect_stdout(sys.stderr):
    q = capture("qwen4", "Qwen/Qwen4-35B-A3B-FP8")
    i = capture("inkling", "thinkingmachines/Inkling-2-Mini")
    result = [replay("q2i", q, i, "state"), replay("i2q", i, q, "hyper")]
json.dump(result, sys.stdout, separators=(",", ":"), allow_nan=False)
