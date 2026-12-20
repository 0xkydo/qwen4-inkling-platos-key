"""The fact set: PopQA's 16 relations rendered as zero-shot cloze prompts.

PopQA has exactly 16 Wikidata relations, which matches the post's "8,800 facts, each a
subject and its answer under one of 16 relations". We dedupe on (subject, relation) so
each subject appears at most once per relation (ambiguous answers otherwise).

Output: data/facts.jsonl  (one JSON object per fact)
"""
from __future__ import annotations

import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data"

# {s} = subject. The answer should be the natural continuation.
TEMPLATES = {
    "occupation": "{s}'s occupation is",
    "place of birth": "{s} was born in the city of",
    "genre": "The genre of {s} is",
    "father": "The father of {s} is",
    "mother": "The mother of {s} is",
    "country": "{s} is located in the country of",
    "producer": "{s} was produced by",
    "director": "{s} was directed by",
    "screenwriter": "The screenplay for {s} was written by",
    "composer": "The music for {s} was composed by",
    "author": "{s} is a book written by",
    "capital of": "{s} is the capital of",
    "capital": "The capital of {s} is",
    "color": "The color of {s} is",
    "religion": "{s} follows the religion of",
    "sport": "{s} plays the sport of",
}


def build() -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("akariasai/PopQA", split="test")
    seen, facts = set(), []
    for row in ds:
        rel, subj = row["prop"], (row["subj"] or "").strip()
        if rel not in TEMPLATES or not subj or (subj, rel) in seen:
            continue
        seen.add((subj, rel))
        tmpl = TEMPLATES[rel]
        start = tmpl.index("{s}")
        answers = json.loads(row["possible_answers"]) if row["possible_answers"] else []
        facts.append({
            "id": row["id"],
            "relation": rel,
            "subject": subj,
            "answer": row["obj"],
            "answers": sorted({a for a in answers + [row["obj"]] if a and a.strip()}),
            "prompt": tmpl.format(s=subj),
            "subj_span": [start, start + len(subj)],
            "s_pop": row["s_pop"],
        })
    return facts


def load() -> list[dict]:
    with (DATA / "facts.jsonl").open() as f:
        return [json.loads(l) for l in f]


def by_id() -> dict[int, dict]:
    return {x["id"]: x for x in load()}


if __name__ == "__main__":
    from collections import Counter

    DATA.mkdir(exist_ok=True)
    facts = build()
    with (DATA / "facts.jsonl").open("w") as f:
        for x in facts:
            f.write(json.dumps(x) + "\n")
    c = Counter(x["relation"] for x in facts)
    print(f"{len(facts)} facts, {len(c)} relations -> {DATA/'facts.jsonl'}")
    for r, n in c.most_common():
        print(f"  {r:15s} {n:5d}")
