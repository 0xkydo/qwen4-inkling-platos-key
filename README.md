# Plato’s Key · Qwen4 and Inkling 2 Mini

[Read the article](https://kydo.sh/writing/platos-key) · [Try the swap](https://kydo.sh/writing/platos-key/swap) · [Explore the data](research/tables/) · [Reproduce the experiment](research/README.md)

Ask Inkling for the capital of Germany and it answers **Berlin**. Give it Qwen4’s representation of France, translated into Inkling’s coordinates, and it answers **Paris**.

The [interactive example](https://kydo.sh/writing/platos-key/swap) lets you trace that edit in both directions. It replays recorded answers and reconstructs the values written to each model. You can explore it without downloading either model.

## How often did the swap work?

The example uses direct questions. For the benchmark, we used sentence completions about facts both models could recall independently. A hit means the recipient gave the donor’s answer on the first line.

| Donor → recipient | Five-fold aligned | Five-fold ridge baseline | Fixed test aligned |
| --- | ---: | ---: | ---: |
| Qwen4 → Inkling | 376 / 1,103 (34.1%) | 280 / 1,103 (25.4%) | 61 / 221 (27.6%) |
| Inkling → Qwen4 | 292 / 1,103 (26.5%) | 149 / 1,103 (13.5%) | 46 / 221 (20.8%) |

The fixed test measures performance on subjects held out during layer selection. The five folds refit the maps at those selected layers and reuse the original pool of facts. Report the two results separately. See [scoring and layer selection](research/ANALYSIS.md).

## Run the viewer locally

Clone the repository or [download and extract the ZIP](https://github.com/0xkydo/qwen4-inkling-platos-key/archive/refs/heads/main.zip). You need Python 3 and a browser. Start the server in the repository root.

```sh
python3 -m http.server 8000 --bind 127.0.0.1
```

1. Open the [local viewer](http://127.0.0.1:8000/swap/). At 24×, follow input 1707 through row 0.
2. Uncheck **Replace reset copies**. Inkling’s recorded answer changes from Paris to Berlin.
3. Select **Reverse direction** to see how 8,192 values split across Qwen4’s four streams. Change **Row** and select **Largest term** to trace a contribution.

Press Escape to fit both models on screen. You can also open the [local article](http://127.0.0.1:8000/blog/) and launch either direction from Fig. 02. Stop the server with Ctrl+C.

## Verify the results offline

Run these commands in the repository root with Python 3.9 or newer. They use only the standard library.

```sh
python3 research/analyze.py
python3 research/audit.py
python3 -B research/test_analysis.py
```

The analysis reconstructs the results from [four CSVs](research/tables/). The audit checks the [pair outcomes and split IDs](research/reference/) and verifies that each subject stays in one partition. For counts by category, run `python3 research/analyze.py --by-category --json`.

## Run a new experiment

- [Fit a map on a CPU](research/README.md#fit-your-own-map) with synthetic tensors or your own paired activations.
- [Run both models](research/README.md#run-the-models) on PopQA to repeat the recall, layer selection, and evaluation steps.
- [Inspect the bundled example](research/README.md#view-the-swap) or [regenerate it](research/README.md#regenerate-the-example) from your own captures.

The repository includes the [France and Germany example](swap/examples/france-germany.json), code, fact IDs, binary outcomes, and aggregate results. Model weights, full activation caches, complete fitted matrices, and raw generation logs are excluded.

## Check the interactive figures

Use Node.js 20 or newer and Python 3.9 or newer. Run these commands in the repository root.

```sh
npm ci
npx playwright install chromium
npm test
```

The tests exercise the viewer, compare all four article downloads with the CSVs, and run the offline checks. After editing the data in [the article](blog/index.html), run `npm run tables` to regenerate the CSVs. Review the changes against the pair records before committing.

## Attribution and scope

To identify this work, cite *Plato’s Key works across modern architectures*, Plato’s Key contributors, December 2026, two-model v3 experiment. Record the Git commit, scoring rule, and evaluation split. Credit [Cheng and colleagues at Hazy Research](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) for the original experiment and [PopQA](https://huggingface.co/datasets/akariasai/PopQA) for the underlying facts.

The [MIT license](LICENSE) covers the original code and accompanying software documentation. It does not grant rights to third-party materials, model weights, the source dataset, or article content. The included fonts retain the [Inter](fonts/LICENSE-Inter) and [IBM Plex](fonts/LICENSE-Plex) licenses. The model drawings use code from model-visualization revision `aee0275`.
