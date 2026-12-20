"""Export only ID lists, score flags and fit metadata from completed v3 results."""
import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def records(path):
    with Path(path).open() as source:
        return [json.loads(line) for line in source if line.strip()]


def flags(method, n):
    result = {}
    for score in ("relaxed", "strict"):
        values = method["hits_" + score]
        if len(values) != n or not set(values) <= {0, 1}:
            raise ValueError(f"Expected {n} binary {score} outcomes")
        result[score] = list(map(int, values))
    return result


def export(directory):
    directory.mkdir(parents=True, exist_ok=False)

    def save(name, data):
        text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        (directory / (name + ".json")).write_text(text + "\n")

    split = read("data/splits/v3_two_model.json")
    fields = ("meta train val test val_pairs test_pairs cv5_folds cv5_test_pairs "
              "dark_q_to_i dark_i_to_q needed_ids").split()
    save("split-ids", {k: split[k] for k in fields})
    facts = {x["id"]: x for x in records("data/facts.jsonl")}
    # Retain group order so the seeded subject bootstrap samples the same pairs.
    groups = sorted({v["subject"] for v in facts.values()})
    index = {s: i for i, s in enumerate(groups)}
    save("facts-index", {k: [facts[k]["relation"], index[facts[k]["subject"]]] for k in sorted(facts)})
    models = {"qwen4": "Qwen4-35B-A3B-FP8", "inkling": "Inkling-2-Mini"}
    recalled = {}
    for tag, model in models.items():
        rows = records(f"data/recall/{model}.jsonl")
        if {int(x["id"]) for x in rows} != facts.keys() or len(rows) != len(facts):
            raise ValueError(f"Incomplete or repeated recall IDs for {model}")
        recalled[tag] = sorted(int(x["id"]) for x in rows if x["correct"])
    save("recalled", recalled)

    for tag in ("q2i", "i2q"):
        run = read(f"results/v3_full_{tag}.json")
        cv = run["cv5_cross_fitting"]
        if cv["pairs"] != sum(split["cv5_test_pairs"], []):
            raise ValueError("Unexpected cross-fit pair order")
        fixed = run["test_conditions"]["ladder_full__pure_isometric_sR"]
        example = read("results/v3_france_germany_showcase.json")[tag]
        fields = ("donor_layer", "recipient_layer", "primary_patch_mode", "n_train",
                  "map_main_meta", "map_qa_meta")
        save(tag, {
            "primary": run["locked_layers"]["primary"],
            "fixed": flags(fixed, len(split["test_pairs"])),
            "cv5": {k: flags(v, len(cv["pairs"])) for k, v in cv["methods"].items()},
            "showcase": {k: example[k] for k in fields},
        })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="new output directory")
    export(parser.parse_args().directory)
