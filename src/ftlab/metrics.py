"""Scoring: is the output valid, does it fit the schema, and is it right?"""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict

from pydantic import ValidationError

from .schema import FIELDS, GameMessage

LABELS = {"base": "Base, zero-shot", "few_shot": "Base, 5-shot", "lora": "Fine-tuned (LoRA)"}


def parse_output(raw: str) -> tuple[dict | None, bool]:
    """Return (object, strict). `strict` means the raw text was JSON with nothing around it.

    Code fences and surrounding prose are tolerated for the object itself, so a base model
    that wraps a correct answer in ```json still gets credit for its accuracy.
    """
    text = raw.strip()
    try:
        value = json.loads(text)
        return (value, True) if isinstance(value, dict) else (None, False)
    except (json.JSONDecodeError, RecursionError):
        pass
    match = re.search(r"\{.*\}", text, re.S)
    if match:
        try:
            value = json.loads(match[0])
            if isinstance(value, dict):
                return value, False
        except (json.JSONDecodeError, RecursionError):
            pass
    return None, False


def _norm(value):
    """Comparable form: case and spacing are ignored in strings, order in lists."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return " ".join(value.lower().split())
    if isinstance(value, list):
        return tuple(sorted({json.dumps(_norm(v), sort_keys=True) for v in value}))
    if isinstance(value, dict):
        return json.dumps(value, sort_keys=True)
    return value


def _same(a, b) -> bool:
    return isinstance(a, bool) == isinstance(b, bool) and _norm(a) == _norm(b)


def score_one(raw: str, gold: dict) -> dict:
    """Score one output. Fields come from the parsed JSON even if it breaks the schema."""
    pred, strict = parse_output(raw)
    errors: list[str] = []
    if pred is None:
        errors = ["not JSON"]
    else:
        try:
            GameMessage.model_validate(pred)
        except ValidationError as exc:
            for e in exc.errors():
                errors.append(f"{e['loc'][0] if e['loc'] else 'root'}: {e['type']}")
    # null and [] both mean "not mentioned", which is how the schema spells an omitted field
    found = {k: v for k, v in (pred or {}).items() if v is not None and v != []}
    fields = {}
    for field in dict.fromkeys([*gold, *found]):
        if field not in found:
            fields[field] = "missing"
        elif field not in gold:
            fields[field] = "extra"
        else:
            fields[field] = "correct" if _same(found[field], gold[field]) else "wrong"
    return {
        "pred": pred,
        "strict_json": strict,
        "json": pred is not None,
        "schema": pred is not None and not errors,
        "errors": errors,
        "fields": fields,
        "exact": pred is not None and all(v == "correct" for v in fields.values()),
    }


def _prf(counts: dict[str, int]) -> dict[str, float]:
    tp = counts["correct"]
    predicted = tp + counts["wrong"] + counts["extra"]
    actual = tp + counts["wrong"] + counts["missing"]
    precision = tp / predicted if predicted else 0.0
    recall = tp / actual if actual else 0.0
    f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "support": actual}


def _headline(scores: list[dict]) -> dict[str, float]:
    n = len(scores)
    counts: dict[str, int] = defaultdict(int)
    for s in scores:
        for status in s["fields"].values():
            counts[status] += 1
    overall = _prf(counts)
    return {
        "exact_match": sum(s["exact"] for s in scores) / n,
        "exact_match_ignoring_intent": sum(
            s["json"] and all(v == "correct" for f, v in s["fields"].items() if f != "intent") for s in scores
        )
        / n,
        "field_f1": overall["f1"],
        "field_precision": overall["precision"],
        "field_recall": overall["recall"],
        "schema_compliance": sum(s["schema"] for s in scores) / n,
        "json_valid": sum(s["json"] for s in scores) / n,
        "json_strict": sum(s["strict_json"] for s in scores) / n,
        "intent_accuracy": sum(s["fields"].get("intent") == "correct" for s in scores) / n,
    }


def summarize(scores: list[dict], resamples: int = 1000, seed: int = 0) -> dict:
    """Headline metrics with 95% bootstrap intervals over examples, plus per-field scores."""
    headline = _headline(scores)
    rng = random.Random(seed)
    draws: dict[str, list[float]] = defaultdict(list)
    for _ in range(resamples):
        for key, value in _headline(rng.choices(scores, k=len(scores))).items():
            draws[key].append(value)
    ci = {}
    for key, values in draws.items():
        values.sort()
        ci[key] = [values[int(0.025 * resamples)], values[int(0.975 * resamples) - 1]]
    per_field = {}
    for field in FIELDS:
        counts: dict[str, int] = defaultdict(int)
        for s in scores:
            if field in s["fields"]:
                counts[s["fields"][field]] += 1
        per_field[field] = {
            **_prf(counts),
            **{k: counts[k] for k in ("correct", "wrong", "missing", "extra")},
        }
    errors: dict[str, int] = defaultdict(int)
    for s in scores:
        for error in set(s["errors"]):
            errors[error] += 1
    return {
        "n": len(scores),
        **headline,
        "ci95": ci,
        "per_field": per_field,
        "schema_errors": dict(sorted(errors.items(), key=lambda kv: -kv[1])),
    }
