# Recalculate the swap results

Run these commands from the repository root with Python 3.9 or newer. They use only the standard library. The script locates the [four CSVs](tables/) relative to its own file, so an absolute script path works from any directory.

```sh
python3 research/analyze.py
python3 research/analyze.py --by-category
python3 research/analyze.py --tables research/tables --by-category --json
python3 -B research/test_analysis.py
```

Each run checks the tables before printing results. A failed check exits with a nonzero status. JSON contains integer counts and denominators so you can calculate rates at any precision.

## Read the results

A hit means the recipient gave the donor’s answer. In the France → Germany example, Paris counts as a hit. First-line scoring accepts an answer or alias anywhere on the first nonempty line. Strict scoring requires a match in the first clause and excludes flagged alternatives and retractions.

| Donor → recipient | Five-fold aligned | Five-fold ridge | Selected Qwen4 layer / Inkling depth | Fixed test aligned |
| --- | ---: | ---: | ---: | ---: |
| Qwen4 → Inkling | 376/1,103 | 280/1,103 | 6 / 6 | 61/221 |
| Inkling → Qwen4 | 292/1,103 | 149/1,103 | 11 / 12 | 46/221 |

These are first-line hits. Keep the fixed test and five-fold totals separate. They reuse the same pool of facts and the same chosen locations.

**Five-fold evaluation.** For each method, direction and scoring rule, sum hits and pairs across categories in `category-hits.csv`. Each swap has equal weight. The script checks these totals against `paired-fold-outcomes.csv`. For example, into Inkling, both maps hit 245 times. Adding the 131 aligned-only hits gives 376. Adding the 35 ridge-only hits to 245 gives 280. JSON exposes these counts under `cross_fit.first_line.paired`.

**Location selection and fixed test.** In `layer-validation.csv`, 342 locations per direction received a first-token screen. Only some locations and additional neighbors received completion scores. A blank means unmeasured. A zero means measured with no hits. The script checks that the recorded selection leads on validation first-line hits, breaking ties by strict hits. It honors the recorded choice where both tie, as with Qwen4 layers 5 and 6 at Inkling depth 6. The CSV omits the smoothed tiebreak score.

For the selected location, the script sums first-line hits across categories in `layer-category-hits.csv`. Validation and test each contain 221 different swaps. Selection used coordinate filtering and, where applicable, stream standardization. The selected fixed-test map used all coordinates and one scale. Other reverse test rows use stream standardization, flagged in the table.

To check the counts against per-pair flags, run `python3 research/audit.py`. The [experiment guide](README.md) also shows how to recompute the intervals from the included subject groups. Rescoring text or fitting new maps requires fresh generations or activations.
