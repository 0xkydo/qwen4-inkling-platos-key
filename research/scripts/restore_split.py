"""Rebuild the original split and cross-relation prompts from the recorded IDs."""
import hashlib
import json

from v3_suite import DATA, ROOT, _make_cross_prompts, by_id


def restore():
    raw = (DATA / "facts.jsonl").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != "972be8c793f24dd02a193c0eacdf609b9f7983df0a097cde1930d62b0a7a8ce9":
        raise SystemExit("facts.jsonl differs from the recorded file. Review the dataset and use --stage split for a new run.")
    facts = by_id()
    split = json.loads((ROOT / "reference/split-ids.json").read_text())
    donors = [x for x, _ in split["test_pairs"]]
    for label in ("neutral", "typed"):
        split[label + "_cross_prompts"] = _make_cross_prompts(donors, facts, neutral=label == "neutral")
    path = DATA / "splits/v3_two_model.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as out:
        json.dump(split, out, indent=2)
    print("Restored recorded split to", path)


if __name__ == "__main__":
    restore()
