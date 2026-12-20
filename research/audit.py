"""Check recorded split membership and reaggregate the original binary outcomes."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from analyze import DIRECTIONS, TABLES, analyze, require

REF = Path(__file__).resolve().parent / "reference"
METHODS = {
    "Aligned key": "cv5_pure_isometric_sR",
    "Ridge": "cv5_ceiling_cv_ridge",
    "Random map": "cv5_control_random_rotation",
    "Self-swap": "cv5_self_swap_full",
}


def load(name):
    return json.loads((REF / (name + ".json")).read_text())


def table(name, direction):
    with (TABLES / (name + ".csv")).open(newline="") as file:
        return [row for row in csv.DictReader(file) if row["direction"] == direction]


def audit(bootstrap=False):
    analyze()
    facts = {int(k): {"relation": r, "subject": s} for k, (r, s) in load("facts-index").items()}
    split, recall = load("split-ids"), load("recalled")
    q, i = set(recall["qwen4"]), set(recall["inkling"])
    require((len(facts), len(q), len(i), len(q & i)) == (13065, 2597, 1840, 1210)
            and (q | i) <= facts.keys(), "Recall pool mismatch")

    def partition(parts):
        ids = [k for part in parts for k in part]
        require(set(ids) == q & i and len(ids) == len(set(ids)), "Partition mismatch")
        subjects = [{facts[k]["subject"] for k in part} for part in parts]
        require(sum(map(len, subjects)) == len(set.union(*subjects)) == 1178, "Subject leakage")

    def check_pairs(ids, pairs):
        for side in zip(*pairs):
            require(len(set(side)) == len(pairs) and set(side) <= set(ids), "Invalid pair membership")
        for x, y in pairs:
            require(facts[x]["relation"] == facts[y]["relation"] and
                    facts[x]["subject"] != facts[y]["subject"], "Invalid pair")

    fixed = [split[k] for k in ("train", "val", "test")]
    partition(fixed)
    require(list(map(len, fixed)) == [724, 242, 244], "Fixed split sizes changed")
    for k in ("val", "test"):
        require(len(split[k + "_pairs"]) == 221, "Fixed pair count")
        check_pairs(split[k], split[k + "_pairs"])
    partition(split["cv5_folds"])
    folds = split["cv5_test_pairs"]
    require(len(split["cv5_folds"]) == len(folds) == 5, "Invalid fold count")
    for ids, pairs in zip(split["cv5_folds"], folds):
        check_pairs(ids, pairs)
    pooled = [p for fold in folds for p in fold]
    require(len(pooled) == 1103, "Pooled pair count")
    print("Verified recall intersection, disjoint subjects, fixed split and five folds.")

    def counts(pairs, flags):
        require(len(flags) == len(pairs) and set(flags) <= {0, 1}, "Invalid hit vector")
        result = Counter()
        for (x, _), hit in zip(pairs, flags):
            result[facts[x]["relation"]] += hit
        return result

    for tag, direction in zip(("q2i", "i2q"), DIRECTIONS):
        run = load(tag)
        expected = table("category-hits", direction)
        paired = table("paired-fold-outcomes", direction)
        rows = [r for r in table("layer-category-hits", direction) if r["selected"] == "true"]
        test = counts(split["test_pairs"], run["fixed"]["relaxed"])
        require(test == {r["category"]: int(r["first_line_hits"]) for r in rows}, "Fixed hits differ")
        for score, rule in (("relaxed", "first_line"), ("strict", "strict")):
            outcomes = {}
            for method, key in METHODS.items():
                flags = outcomes[method] = run["cv5"][key][score]
                observed = counts(pooled, flags)
                target = {r["category"]: int(r["hits"]) for r in expected
                          if r["scoring"] == rule and r["method"] == method}
                require(observed == target, f"{direction} {rule} {method} counts differ")
                if bootstrap:
                    from scripts.v3_suite import two_way_dyadic_bootstrap
                    ci = two_way_dyadic_bootstrap(pooled, flags, facts)["ci95"]
                    print(direction, rule, method, sum(flags), "95% CI", ci)
            offset = 0
            for f, pairs in enumerate(folds, 1):
                row = next(r for r in paired if r["scoring"] == rule and int(r["fold"]) == f)
                span = slice(offset, offset + len(pairs))
                hits = Counter(zip(outcomes["Aligned key"][span], outcomes["Ridge"][span]))
                require([hits[k] for k in ((1, 1), (1, 0), (0, 1), (0, 0))] ==
                        [int(row[k]) for k in ("both_hit", "aligned_only", "ridge_only", "both_miss")],
                        f"{direction} {rule} fold {f} outcomes differ")
                offset += len(pairs)
        print(direction, "verified fixed first-line hits, all category hits and paired fold outcomes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", action="store_true", help="Requires PYTHONPATH=src, NumPy and PyTorch")
    audit(parser.parse_args().bootstrap)
