"""Regression checks for the bundled tables. Run with python3 research/test_analysis.py."""

import csv
import shutil
import tempfile
import unittest
from pathlib import Path

if __package__:
    from .analyze import TABLES, analyze
else:
    from analyze import TABLES, analyze


class AnalysisTests(unittest.TestCase):
    def test_article_counts(self):
        result = analyze(by_category=True)
        for direction, aligned, ridge, strict, layer, depth, validation, test in [
            ("Qwen4 to Inkling", 376, 280, 334, 6, 6, 62, 61),
            ("Inkling to Qwen4", 292, 149, 264, 11, 12, 50, 46),
        ]:
            pooled = result[direction]["cross_fit"]
            first = pooled["first_line"]
            self.assertEqual(first["pairs"], 1103)
            self.assertEqual(first["hits"]["Aligned key"], aligned)
            self.assertEqual(first["hits"]["Ridge"], ridge)
            self.assertEqual(pooled["strict"]["hits"]["Aligned key"], strict)
            self.assertEqual(first["categories"]["country"]["hits"]["Aligned key"], 104)
            fixed = result[direction]["fixed_split"]
            self.assertEqual((fixed["qwen4_layer"], fixed["inkling_depth"]), (layer, depth))
            self.assertEqual(fixed["screened_locations"], 342)
            self.assertEqual((fixed["validation_pairs"], fixed["first_line_hits"]), (221, validation))
            self.assertEqual((fixed["test_pairs"], fixed["test_first_line_hits"]), (221, test))

    def change_row(self, name, match, **updates):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = shutil.copytree(TABLES, Path(tmp.name) / "tables")
        file = folder / (name + ".csv")
        with file.open(newline="") as f:
            rows = list(csv.DictReader(f))
        next(r for r in rows if match(r)).update(updates)
        with file.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        return folder

    def test_zero_is_a_measurement(self):
        direction = "Qwen4 to Inkling"
        folder = self.change_row("layer-validation",
                                 lambda r: r["direction"] == direction and not r["first_line_hits"],
                                 first_line_hits="0", strict_hits="0")
        before = analyze()[direction]["fixed_split"]
        after = analyze(folder)[direction]["fixed_split"]
        self.assertEqual(after["generated_locations"], before["generated_locations"] + 1)

    def test_category_disagrees_with_folds(self):
        folder = self.change_row("category-hits", lambda r: r["method"] == "Aligned key"
                                 and r["scoring"] == "first_line" and r["category"] == "country",
                                 hits="105")
        with self.assertRaisesRegex(ValueError, "fold and category hits"):
            analyze(folder)

    def test_mismatched_selection(self):
        folder = self.change_row("layer-category-hits", lambda r: r["selected"] == "true",
                                 selected="false")
        with self.assertRaisesRegex(ValueError, "selections disagree"):
            analyze(folder)


if __name__ == "__main__":
    unittest.main()
