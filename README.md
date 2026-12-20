# Plato’s Key · Qwen4 and Inkling 2 Mini

[Read the live blog post](https://kydo.sh/writing/platos-key) · [Explore the standalone viewer at 24×](https://kydo.sh/writing/platos-key/swap) · [Run it locally](#run-the-viewer-locally)

**Can one model use another model’s representation of France to answer “Paris” while it reads a question about Germany?** The examples use direct questions. The headline rates below measure sentence completions on facts both models recalled independently.

| Donor → recipient | Five-fold aligned | Ridge baseline | Fixed test aligned |
| --- | ---: | ---: | ---: |
| Qwen4 → Inkling | 376 / 1,103 (34.1%) | 280 / 1,103 | 61 / 221 |
| Inkling → Qwen4 | 292 / 1,103 (26.5%) | 149 / 1,103 | 46 / 221 |

## Run the viewer locally

Clone the repository or [download the ZIP](https://github.com/0xkydo/qwen4-inkling-platos-key/archive/refs/heads/main.zip) and extract it. The [France and Germany example](swap/examples/france-germany.json) is included. A browser and Python 3 are enough. No model downloads, GPU, API keys or npm install are needed.

From the repository root, start a local server and leave it running.

```sh
python3 -m http.server 8000 --bind 127.0.0.1
```

Open [Qwen4 → Inkling](http://127.0.0.1:8000/swap/) or [Inkling → Qwen4](http://127.0.0.1:8000/swap/?donor=inkling). The viewer loads its modules and data over HTTP, so use these links instead of opening the viewer HTML directly. Stop the server with Ctrl+C.

- **Qwen4 → Inkling.** At 24×, follow input 1707 through row 0. Uncheck **Replace reset copies** to see the recorded answer change from Paris to Berlin.
- **Inkling → Qwen4.** Select **Reverse direction** to see how the 8,192 output values split across four streams. Change **Row** and select **Largest term** to trace a contribution.
- **Explore the layers.** Drag to pan, scroll or pinch to zoom, and press Escape to fit both models. [Open the local article](http://127.0.0.1:8000/blog/) to jump into either direction from Fig. 02.

The answers were recorded. The viewer reconstructs the writes from captured activations and refitted maps. It does not run either model. See [what the example contains](research/README.md#view-the-swap).

## Start with the evidence

The [offline article](blog/index.html) includes the interactive figures and four CSV downloads. Run the following checks from the repository root with Python 3.9+ and its standard library. They work offline.

```sh
python3 research/analyze.py
python3 research/audit.py
python3 -B research/test_analysis.py
```

The first command reconstructs the tables. The second checks the original pair outcomes and verifies that subjects stayed together in each partition. To compare categories or read the results into another program, use `python3 research/analyze.py --by-category --json`. See [how scoring and selection work](research/ANALYSIS.md).

## Run a new experiment

- [Fit a map on a CPU](research/README.md#fit-your-own-map) with synthetic tensors or substitute your own paired activations.
- [Reproduce the model runs](research/README.md#run-the-models) with PopQA and the two checkpoints. The instructions separate fitting, validation, fixed testing and cross-fitting.
- [Regenerate the example](research/README.md#regenerate-the-example) from your own captures if you want to check the reconstruction.

Beyond the two example directions, the repository provides source, ID-level records, binary outcomes and aggregate results. It excludes model weights, full activation caches, complete fitted matrices and raw generation logs. The five folds reuse the pool used to select locations. The fixed test and five-fold scores answer different questions and should be reported separately.

## Check the interactive figures

Use Node.js 20 or newer and Python 3.9 or newer. These checks compare all four downloads with [the CSVs](research/tables/), exercise the swap viewer, and run the offline analysis tests.

```sh
npm ci
npx playwright install chromium
npm test
```

After editing the data in the article, run `npm run tables` to regenerate the CSVs. Review the changes against the pair records before committing.

## Attribution and scope

To identify this work, cite *Plato’s Key works across modern architectures*, Plato’s Key contributors, December 2026, two-model v3 experiment. Record the Git commit, scoring rule and evaluation split. Credit [Cheng and colleagues at Hazy Research](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) for the original experiment and [PopQA](https://huggingface.co/datasets/akariasai/PopQA) for the underlying facts.

The [MIT license](LICENSE) covers the original code and accompanying software documentation. It does not grant rights to third-party materials, model weights, the source dataset or article content. The included fonts retain the [Inter](fonts/LICENSE-Inter) and [IBM Plex](fonts/LICENSE-Plex) licenses. The model painters come from model-visualization revision `aee0275`.
