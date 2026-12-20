"""Recalculate Plato's Key results from the four article CSV exports."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


TABLES = Path(__file__).resolve().parent / "tables"
DIRECTIONS = ("Qwen4 to Inkling", "Inkling to Qwen4")
METHODS = ("Aligned key", "Ridge", "Random map", "Self-swap")
SCORES = ("first_line", "strict")
OUTCOMES = ("both_hit", "aligned_only", "ridge_only", "both_miss")
LOCATION = ("qwen4_layer", "inkling_depth")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(folder, name, headers, denominator, keys):
    """Check row keys and convert counts once, retaining unmeasured cells as None."""
    seen = set()
    groups = defaultdict(list)
    with (folder / (name + ".csv")).open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, strict=True)
        require(reader.fieldnames == headers.split(), f"{name}: unexpected header")
        for row in reader:
            where = f"{name} line {reader.line_num}"
            require(None not in row and None not in row.values(), f"{where}: wrong width")
            for field, text in row.items():
                if field in ("direction", "category", "method", "scoring"):
                    require(text.strip(), f"{where}: empty {field}")
                elif field in ("selected", "qwen_stream_standardization"):
                    require(text in ("true", "false"), f"{where}: invalid {field}")
                    row[field] = text == "true"
                elif name == "layer-validation" and field.endswith("_hits") and not text:
                    row[field] = None
                else:
                    require(text.isdecimal(), f"{where}: expected nonnegative integer for {field}")
                    row[field] = int(text)

            n = row[denominator]
            require(n > 0, f"{where}: empty denominator")
            for field, count in row.items():
                if field.endswith("hits") and count is not None:
                    require(count <= n, f"{where}: {field} exceeds {denominator}")
            key = tuple(row[k] for k in ("direction", *keys))
            require(key not in seen, f"{where}: duplicate {key}")
            seen.add(key)
            groups[row["direction"]].append(row)
    require(set(groups) == set(DIRECTIONS), f"{name}: expected both directions")
    return groups


def unique(values, label):
    values = set(values)
    require(len(values) == 1, f"Expected one {label}, got {values}")
    return values.pop()


def cross_fit(categories, folds, by_category):
    """Pool by category, then independently reconstruct aligned and ridge hits."""
    sizes = {}
    cells = defaultdict(dict)
    for r in categories:
        c, n = r["category"], r["pairs"]
        require(sizes.setdefault(c, n) == n, f"Inconsistent size for {c}")
        cells[r["scoring"], r["method"]][c] = r["hits"]
    require(set(cells) == {(s, m) for s in SCORES for m in METHODS}, "Missing or extra score/method")
    require(all(x.keys() == sizes.keys() for x in cells.values()), "Incomplete categories")
    for method in METHODS:
        for c in sizes:
            require(cells["strict", method][c] <= cells["first_line", method][c],
                    f"Strict hits exceed first-line hits for {method} in {c}")

    fold_sizes = {}
    require({r["scoring"] for r in folds} == set(SCORES), "Unexpected fold scoring")
    results = {}
    for score in SCORES:
        rows = [r for r in folds if r["scoring"] == score]
        for r in rows:
            f, n = r["fold"], r["pairs"]
            require(fold_sizes.setdefault(f, n) == n, f"Inconsistent size for fold {f}")
            require(sum(r[k] for k in OUTCOMES) == n, f"Outcomes do not sum to fold {f} size")
        pairs = sum(r["pairs"] for r in rows)
        require(pairs == sum(sizes.values()), f"{score}: fold and category sizes disagree")
        paired = {k: sum(r[k] for r in rows) for k in OUTCOMES}
        hits = {m: sum(cells[score, m].values()) for m in METHODS}
        for method, only in (("Aligned key", "aligned_only"), ("Ridge", "ridge_only")):
            require(hits[method] == paired["both_hit"] + paired[only],
                    f"{score}: fold and category hits disagree for {method}")
        results[score] = {"pairs": pairs, "hits": hits, "paired": paired}
        if by_category:
            results[score]["categories"] = {
                c: {"pairs": n, "hits": {m: cells[score, m][c] for m in METHODS}}
                for c, n in sizes.items()
            }
    require(sum(fold_sizes.values()) == sum(sizes.values()), "Missing fold for a scoring rule")
    return results, sizes, fold_sizes


def location(row):
    return tuple(row[k] for k in LOCATION)


def fixed_split(validation, tests):
    """Check the recorded selection without using test hits to choose the pair."""
    unique((r["validation_pairs"] for r in validation), "validation size")
    screened = set()
    completed = {}
    for r in validation:
        key = location(r)
        if r["first_token_hits"] is not None:
            screened.add(key)
        line, strict = r["first_line_hits"], r["strict_hits"]
        require((line is None) == (strict is None), f"Incomplete completion scores at {key}")
        if line is not None:
            require(strict <= line, f"Strict hits exceed first-line hits at {key}")
            completed[key] = (line, strict)
        require(key in screened or key in completed, f"No measurement at {key}")
    selected = [r for r in validation if r["selected"]]
    require(len(selected) == 1, "Expected one selected validation pair")
    row = selected[0]
    key = location(row)
    require(key in completed and completed[key] == max(completed.values()),
            f"Selected pair {key} does not lead on validation completions")

    sizes = {}
    groups = defaultdict(list)
    for r in tests:
        c, n = r["category"], r["test_pairs"]
        require(sizes.setdefault(c, n) == n, f"Inconsistent test size for {c}")
        require(r["selected"] == (location(r) == key), "Test and validation selections disagree")
        groups[location(r)].append(r)
    require(key in groups, f"Selected pair {key} missing from test")
    for pair, rows in groups.items():
        require({r["category"] for r in rows} == sizes.keys(), f"Incomplete test for {pair}")
        standard = unique((r["qwen_stream_standardization"] for r in rows), f"map setting at {pair}")
        require(pair != key or not standard, "Selected test uses stream standardization")
    return {
        **row,
        "screened_locations": len(screened),
        "generated_locations": len(completed),
        "test_pairs": sum(sizes.values()),
        "test_first_line_hits": sum(r["first_line_hits"] for r in groups[key]),
    }, sizes, screened


def analyze(folder=TABLES, by_category=False):
    categories = read(folder, "category-hits", "category direction scoring method pairs hits",
                      "pairs", ("scoring", "method", "category"))
    folds = read(folder, "paired-fold-outcomes", "direction scoring fold pairs " + " ".join(OUTCOMES),
                 "pairs", ("scoring", "fold"))
    validation = read(folder, "layer-validation", "direction qwen4_layer inkling_depth "
                      "validation_pairs first_token_hits first_line_hits strict_hits selected",
                      "validation_pairs", LOCATION)
    tests = read(folder, "layer-category-hits", "direction qwen4_layer inkling_depth selected "
                 "qwen_stream_standardization category test_pairs first_line_hits",
                 "test_pairs", (*LOCATION, "category"))
    results = {}
    reference = None
    for d in DIRECTIONS:
        pooled, sizes, folds_by_id = cross_fit(categories[d], folds[d], by_category)
        fixed, test_sizes, grid = fixed_split(validation[d], tests[d])
        require(sizes.keys() == test_sizes.keys(), "Test and cross-fit categories disagree")
        layout = (sizes, folds_by_id, test_sizes, grid, fixed["validation_pairs"])
        if reference is None:
            reference = layout
        require(layout == reference, "Directions disagree on categories, folds or screen")
        results[d] = {"cross_fit": pooled, "fixed_split": fixed}
    return results


def display(results):
    for direction, result in results.items():
        print(f"\n{direction}")
        print(f"{'Cross-fit':<21}{'Pairs':>6}" + "".join(f"{m:>18}" for m in METHODS))
        for score, pooled in result["cross_fit"].items():
            for label, data in [(score, pooled), *pooled.get("categories", {}).items()]:
                n = data["pairs"]
                values = [f"{h} ({h / n:.1%})" for h in data["hits"].values()]
                name = label if label == score else "  " + label
                print(f"{name:<21}{n:>6}" + "".join(f"{v:>18}" for v in values))
        s = result["fixed_split"]
        print(f"Selected Qwen4 layer {s['qwen4_layer']}, Inkling depth {s['inkling_depth']}")
        print(f"Validation ({s['validation_pairs']} swaps)   first token {s['first_token_hits']}, "
              f"first line {s['first_line_hits']}, strict {s['strict_hits']}")
        h, n = s["test_first_line_hits"], s["test_pairs"]
        print(f"Fixed test first line     {h}/{n} ({h / n:.1%})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, default=TABLES, help="directory with all four CSVs")
    parser.add_argument("--by-category", action="store_true", help="include cross-fit category counts")
    parser.add_argument("--json", action="store_true", help="print counts as JSON")
    args = parser.parse_args()
    try:
        report = analyze(args.tables, args.by_category)
    except (ValueError, OSError, csv.Error) as error:
        parser.error(str(error))
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        display(report)
