# Reusing the two-model experiment

To verify the published numbers without installing dependencies, follow the [offline analysis guide](ANALYSIS.md).

For the commands below, start in the repository root and run `cd research` once. Use a fresh copy for each experiment. Recall resumes existing rows by model name, even if you change prompt modes. Later stages write to fixed filenames.

## Fit your own map

Run these commands in `research/`. The synthetic example and prompt tests need only PyTorch. We tested the example on CPU with PyTorch 2.8.0.

```sh
export PYTHONPATH=src
python3 example.py
python3 -B test_prompts.py
```

[example.py](example.py) makes synthetic pairs with a known scale of 2. It holds out a subject, predicts that subject’s vectors and exercises the actual Inkling write hook with reset copies on and off. The data are synthetic. The implementation is the same one used by the experiment.

Use one row per fact in each training matrix. Match rows by fact ID and keep all rows for a subject in one fold. Use only training rows for fitting. To transfer a held-out donor vector at the last subject token, pass it as a batch of one.

```python
from plato.v3_engine import fit_procrustes_v3, apply_map_v3

fitted = fit_procrustes_v3(X_train, Y_train, subject_groups=train_subjects)
mapped = apply_map_v3(fitted, x[None, :])
write = mapped.bfloat16()
```

Use CPU float tensors for fitting. For the all-channel map, the output is `muB + s * ((x - muA) @ R.T)`. The means are training column averages. Procrustes aligns the centered pairs. Five inner folds grouped by subject set the scale from the ratio of held-out recipient and projected norms. See [the actual fit and write code](src/plato/v3_engine.py). The legacy helper in `maps.py` uses a different scale rule.

| Direction | Source read | R, output × input | Destination |
| --- | --- | ---: | --- |
| q2i | Qwen4 layer 6 gated attention input | 2,304 × 2,048 | Inkling depth 6 residual and embedding, including their reload copies for steps 18 and 30 |
| i2q | Inkling depth 12 attention input after the internal depth read | 8,192 × 2,304 | Four consecutive 2,048-element slices at Qwen4 layer 11 |

Indices start at zero. Qwen4’s read averages the four gated products channelwise. The reverse fit uses Inkling’s captured attention input. Both directions have separate fits. Natural questions and sentence completions also have separate fits. The natural-question ranks are 718 and 722. The full coefficients and means must be refit from activations.

## What you can audit

[reference/](reference/) comes from the original run records. [audit.py](audit.py) checks these against the [article CSVs](tables/). To recalculate the 95% intervals, install NumPy and PyTorch and run the command below. It uses 2,000 bootstrap draws with seed 0 and keeps each subject together across both roles.

```sh
PYTHONPATH=src python3 audit.py --bootstrap
```

| File | Contents and order |
| --- | --- |
| facts-index.json | Each PopQA ID maps to a relation and an integer subject group. The group is the zero-based rank of the subject in the sorted unique subject list. |
| recalled.json | IDs marked correct in each model’s recall JSONL, among 13,065 facts. |
| split-ids.json | ID fields and counts from `data/splits/v3_two_model.json`. Pairs are [donor ID, recipient ID]. Cross-relation prompt text is omitted. |
| q2i.json, i2q.json | Selected sites, binary hits from `results/v3_full_<direction>.json` and scalar fit metadata from `results/v3_france_germany_showcase.json`. |

For each direction, `fixed` follows `test_pairs` and uses `ladder_full__pure_isometric_sR`. Each `cv5` method follows `cv5_test_pairs` concatenated in fold order. The stored run pair order was checked against that concatenation. `relaxed` means first-line and `strict` includes the retraction filter. A 1 is a hit. The original completions would be needed to apply a different text scorer. The extra stream-standardized variant is retained separately. [export_reference.py](../tools/export_reference.py) produces these five files from a completed run.

## Run the models

The published run used `chat_prefill`. If you tried `--prompt-mode chat_user` on or before commit `3c465f0`, rerun recall in a fresh copy. That option previously sent the plain sentence without the chat template.

Start in `research/`. Use a Python 3.12 environment with enough memory for one full model, its cache and the key files. The two recorded extraction files totaled about 5.2 GB, excluding checkpoints. The Qwen4 text decoder dequantizes FP8 weights during v3 loading. Reduce batch size if needed. Hardware, kernels, tokenizer versions and batching may change outcomes.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH=src
export HF_HOME="$PWD/.hf"
python -m plato.facts
python -m plato.run recall --model Qwen/Qwen4-35B-A3B-FP8 --prompt-mode chat_prefill
python -m plato.run recall --model thinkingmachines/Inkling-2-Mini --prompt-mode chat_prefill
```

[requirements.txt](requirements.txt) records direct package versions observed on the experiment host. It is not a complete environment lock. Acquire [Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8), [Inkling](https://huggingface.co/thinkingmachines/Inkling-2-Mini) and [PopQA](https://huggingface.co/datasets/akariasai/PopQA) under their own terms. The observed cache snapshots were `96ea0a8503cae69ab63ba4710bce595e50d2998e` for Qwen4 and `5703cc202c340ac1bfcaa761345d5fd4cfc1d21c` for Inkling. The run records do not pin all revisions or launch settings. The loaders use the model IDs. To freeze snapshots, provision a dedicated cache and use `HF_HUB_OFFLINE=1` after downloading. Both model classes must be supported by Transformers.

[The data builder](src/plato/facts.py) uses PopQA’s test file as the source corpus. It skips blank subjects and keeps the first record per subject and relation. The experiment makes its own splits within the 1,210 jointly recalled facts. The original 724/242/244 facts cover 702/237/239 disjoint subjects. Validation and fixed testing each yield 221 eligible swaps.

Choose **one** split command after recall. The saved IDs let you hold the sample fixed even if fresh recall differs. Extraction still needs the new recall files for auxiliary generation checks.

```sh
# New cohort from the current recall outputs
python scripts/v3_suite.py --stage split --seed 0

# OR restore the recorded cohort, checking the exact normalized facts file first
python scripts/restore_split.py
```

Run the following stages in order. The offline stage uses the recorded earlier self-swap threshold sets for geometry unless new v2 scans are present. Evaluation screens locations on validation, generates completions for finalists and tests the locked locations. It also refits maps across five subject folds at those locations. The 1,103 cross-fit pairs reuse the same fact pool. They do not form an independent replication of location selection.

```sh
python scripts/v3_suite.py --stage extract --model qwen4 --batch-size 32
python scripts/v3_suite.py --stage extract --model inkling --batch-size 32
python scripts/v3_suite.py --stage offline
python scripts/v3_suite.py --stage eval --direction q2i --batch-size 64
python scripts/v3_suite.py --stage eval --direction i2q --batch-size 64
python scripts/v3_suite.py --stage summarize
```

Read `results/v3_master_summary.json` and `results/v3_full_*.json`. The latter include generated text. Keep `data/`, `results/` and `.hf/` private. A fresh run may select different sites. The France/Germany demonstration below deliberately uses the original sites.

## View the swap

The [local viewer](../README.md#run-the-viewer-locally) opens at 24× with the same [example values](../swap/examples/france-germany.json) as the [live viewer](https://kydo.sh/writing/platos-key/swap). Use [the overview](http://127.0.0.1:8000/swap/#overview) to start with both models in full. Keep private caches outside the folder served by the local HTTP server.

The example uses direct questions and maps refitted on 724 paired facts. It includes the donor inputs, recipient baselines, fitted means and scale, row sums and reconstructed BF16 writes in both directions. The original single-prompt writes were not logged. Inkling’s attention input was captured, but its three individual depth weights are unavailable.

Each cell in the purple grid shows the root mean square of a block of coefficients. Row 0 includes every signed coefficient. Other rows retain the three largest contributions by absolute value and the full dot product. The layer drawings and timing are schematic. Run `node swap/check.mjs` from the repository root to check the bundled example.

## Regenerate the example

This optional step requires the original split and both extraction files. Run these commands in `research/` with the same environment. Each invocation loads just the recipient. The first saves the Qwen4 example for the second. The third completes the two-direction record. Unlike the original multi-host setup, the adapted script reads only local key files.

```sh
python scripts/v3_france_germany_showcase.py --direction i2q --capture-only
python scripts/v3_france_germany_showcase.py --direction q2i
python scripts/v3_france_germany_showcase.py --direction i2q
```

If you also completed both evaluation runs, use `python ../tools/export_reference.py results/portable` to export the five reference files. The output directory must be new.

The optional [viewer extractor](../swap/extract.py) targets Apple MPS with one Qwen4 snapshot in `.hf/hub`. It requires exact gate replay and checks fit rank and scale. The baseline comes from a two-question capture. The commands below write a separate, gitignored file. Use a fresh checkout to avoid replacing an earlier local run.

```sh
HF_HUB_OFFLINE=1 python ../swap/extract.py > ../swap/values.json.tmp && mv ../swap/values.json.tmp ../swap/values.json
node ../swap/check.mjs --local
```

Keep that file local. With the server running, open [your Qwen4 → Inkling capture](http://127.0.0.1:8000/swap/?data=local) or [your Inkling → Qwen4 capture](http://127.0.0.1:8000/swap/?data=local&donor=inkling). Omit `data=local` to go back to the bundled example.
