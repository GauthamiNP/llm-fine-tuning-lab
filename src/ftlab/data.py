"""Turn ViGGO into (message, JSON) pairs and sample the lab's fixed splits.

ViGGO (Juraska et al., 2019, CC BY-SA 4.0) pairs human-written sentences about video
games with a meaning representation such as `inform(name[BioShock], rating[good])`.
It was built for text generation; the lab runs it backwards, from text to structure.

    python -m ftlab.data          # writes data/{train,val,test}.jsonl
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import urllib.request
from pathlib import Path

from .schema import BOOL_FIELDS, LIST_FIELDS, GameMessage

REVISION = "c851cd5ff2ee92f0137fcf24014e37427a2d30b7"
URL = f"https://huggingface.co/datasets/GEM/viggo/resolve/{REVISION}/{{split}}.csv"
SOURCES = {"train": "train", "val": "validation", "test": "test"}
SIZES = {"train": 1200, "val": 150, "test": 300}
UNSEEN_GAMES = 20
ESRB = {
    "E (for Everyone)": "E",
    "E 10+ (for Everyone 10 and Older)": "E10+",
    "T (for Teen)": "T",
    "M (for Mature)": "M",
}


def parse_mr(mr: str) -> GameMessage:
    """Parse a ViGGO meaning representation into the schema."""
    match = re.fullmatch(r"(\w+)\((.*)\)", mr.strip(), re.S)
    if not match:
        raise ValueError(f"not a meaning representation: {mr!r}")
    record: dict = {"intent": match[1]}
    for key, value in re.findall(r"(\w+)\[(.*?)\]", match[2], re.S):
        value = value.strip()
        if not value:  # request_attribute(esrb[]) asks about a field without giving a value
            record["requested_attribute"] = key
        elif key in LIST_FIELDS:
            record[key] = [item.strip() for item in value.split(",")]
        elif key in BOOL_FIELDS:
            record[key] = {"yes": True, "no": False}[value]
        elif key == "release_year":
            record[key] = int(value)
        elif key == "esrb":
            record[key] = ESRB[value]
        else:
            record[key] = value
    return GameMessage.model_validate(record)


def download(cache: Path) -> dict[str, list[dict]]:
    cache.mkdir(parents=True, exist_ok=True)
    rows = {}
    for split, source in SOURCES.items():
        path = cache / f"{source}.csv"
        if not path.exists():
            urllib.request.urlretrieve(URL.format(split=source), path)
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows[split] = list(csv.DictReader(f))
    return rows


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def build(rows: dict[str, list[dict]], seed: int = 13) -> dict[str, list[dict]]:
    """Sample one sentence per distinct meaning, with no text or meaning shared across splits.

    ViGGO has about three paraphrases per meaning. Keeping one makes the test examples
    independent, so the confidence intervals mean what they say.

    ViGGO's own splits share games, so a model could score well by remembering titles.
    Twenty test games are therefore removed from train and val; test examples about them
    carry `"unseen_game": true` and are reported separately.
    """
    rng = random.Random(seed)
    names = {parse_mr(row["mr"]).name for row in rows["test"]} - {None}
    unseen = set(rng.sample(sorted(names), UNSEEN_GAMES))
    seen_text: set[str] = set()
    seen_meaning: set[str] = set()
    out = {}
    for split in ("test", "val", "train"):  # test picks first, so train can never claim its rows
        candidates = rows[split][:]
        rng.shuffle(candidates)
        if split == "test":  # keep every unseen-game example; there are few of them
            candidates.sort(key=lambda row: parse_mr(row["mr"]).name not in unseen)
        picked = []
        for row in candidates:
            if len(picked) == SIZES[split]:
                break
            meaning = parse_mr(row["mr"])
            if split != "test" and meaning.name in unseen:
                continue
            target = meaning.to_json()
            text = row["ref"].strip()
            if target in seen_meaning or _norm(text) in seen_text:
                continue
            seen_meaning.add(target)
            seen_text.add(_norm(text))
            example = {"id": row["gem_id"], "text": text, "target": json.loads(target)}
            if split == "test":
                example["unseen_game"] = meaning.name in unseen
            picked.append(example)
        if len(picked) < SIZES[split]:
            raise RuntimeError(f"only {len(picked)} usable rows for {split}")
        rng.shuffle(picked)
        out[split] = picked
    return out


def load(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--cache", type=Path, default=Path(".cache/viggo"))
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    splits = build(download(args.cache), args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    for split, examples in splits.items():
        with (args.out / f"{split}.jsonl").open("w", encoding="utf-8") as f:
            for example in examples:
                f.write(json.dumps(example, ensure_ascii=False) + "\n")
        names = {e["target"].get("name") for e in examples} - {None}
        print(f"{split}: {len(examples)} examples, {len(names)} distinct games")
    unseen = sum(e["unseen_game"] for e in splits["test"])
    print(f"test examples about games absent from train and val: {unseen}")


if __name__ == "__main__":
    main()
