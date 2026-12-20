# Plato’s Key · Qwen4 and Inkling 2 Mini

**Can one model use another model’s representation of France to answer “Paris” while it reads a question about Germany?** Read [the interactive article](https://kydo.sh/writing/platos-key) or open [blog/index.html](blog/index.html) offline. The examples use direct questions. The headline rates below measure sentence completions on facts both models recalled independently.

| Donor → recipient | Five-fold aligned | Ridge baseline | Fixed test aligned |
| --- | ---: | ---: | ---: |
| Qwen4 → Inkling | 376 / 1,103 (34.1%) | 280 / 1,103 | 61 / 221 |
| Inkling → Qwen4 | 292 / 1,103 (26.5%) | 149 / 1,103 | 46 / 221 |

## Start with the evidence

Clone this repository or download [the ZIP](https://github.com/0xkydo/qwen4-inkling-platos-key/archive/refs/heads/main.zip) and extract it. Run the commands below from the repository root. These commands use Python 3.9+ and its standard library. They work offline.

```sh
python3 research/analyze.py
python3 research/audit.py
python3 -B research/test_analysis.py
```

The first command reconstructs the tables. The second checks the original pair outcomes and verifies that subjects stayed together in each partition. To compare categories or read the results into another program, use `python3 research/analyze.py --by-category --json`. See [how scoring and selection work](research/ANALYSIS.md).

## Run a new experiment

- [Fit a map on a CPU](research/README.md#fit-your-own-map) with synthetic tensors or substitute your own paired activations.
- [Reproduce the model runs](research/README.md#run-the-models) with PopQA and the two checkpoints. The instructions separate fitting, validation, fixed testing and cross-fitting.
- [Explore the swap](research/README.md#view-the-swap) in both directions. The standalone article preserves the figures and CSV downloads. Private activation close-ups require your own captures.

The package includes source, ID-level records, binary outcomes and aggregate results. It omits raw generations, checkpoint weights, activation caches, fitted tensors and private screenshots. The five folds reuse the pool used to select locations. The fixed test and five-fold scores answer different questions and should be reported separately.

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

The [MIT license](LICENSE) covers our original code and accompanying software documentation. It does not grant rights to third-party materials, model weights, the source dataset or article content. The included fonts retain the [Inter](fonts/LICENSE-Inter) and [IBM Plex](fonts/LICENSE-Plex) licenses. The model painters come from our model-visualization revision `aee0275`.
