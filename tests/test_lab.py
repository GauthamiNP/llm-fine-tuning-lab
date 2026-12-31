import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from ftlab import data, metrics, prompts
from ftlab.schema import GameMessage

ROOT = Path(__file__).parents[1]
GOLD = {"intent": "inform", "name": "Portal 2", "genres": ["puzzle", "platformer"], "has_multiplayer": True}


def splits():
    return {s: data.load(ROOT / f"data/{s}.jsonl") for s in ("train", "val", "test")}


def test_parse_mr():
    mr = (
        "inform(name[Dirt: Showdown], release_year[2012], "
        "esrb[E 10+ (for Everyone 10 and Older)], genres[driving/racing, sport], has_mac_release[no])"
    )
    assert json.loads(data.parse_mr(mr).to_json()) == {
        "intent": "inform",
        "name": "Dirt: Showdown",
        "release_year": 2012,
        "esrb": "E10+",
        "genres": ["driving/racing", "sport"],
        "has_mac_release": False,
    }
    assert json.loads(data.parse_mr("request_attribute(esrb[])").to_json()) == {
        "intent": "request_attribute",
        "requested_attribute": "esrb",
    }


@pytest.mark.parametrize(
    "bad",
    [
        {"name": "x"},
        {"intent": "inform", "surprise": 1},
        {"intent": "inform", "rating": "awesome"},
        {"intent": "inform", "has_multiplayer": "yes"},
        {"intent": "inform", "release_year": "2012"},
        {"intent": "inform", "platforms": "PC"},
    ],
)
def test_schema_rejects(bad):
    with pytest.raises(ValidationError):
        GameMessage.model_validate(bad)


def test_committed_splits_are_clean():
    parts = splits()
    assert {k: len(v) for k, v in parts.items()} == data.SIZES
    texts = [data._norm(e["text"]) for p in parts.values() for e in p]
    meanings = [json.dumps(e["target"], sort_keys=True) for p in parts.values() for e in p]
    assert len(set(texts)) == len(texts)
    assert len(set(meanings)) == len(meanings)
    known = {e["target"].get("name") for s in ("train", "val") for e in parts[s]}
    unseen = [e for e in parts["test"] if e["unseen_game"]]
    assert unseen and not any(e["target"]["name"] in known for e in unseen)
    for part in parts.values():
        for example in part:
            GameMessage.model_validate(example["target"])


def test_perfect_answer():
    s = metrics.score_one(json.dumps(GOLD), GOLD)
    assert s["exact"] and s["schema"] and s["strict_json"]


def test_harmless_differences_are_not_errors():
    pred = {**GOLD, "name": "portal  2", "genres": ["platformer", "puzzle"], "esrb": None, "platforms": []}
    s = metrics.score_one(json.dumps(pred), GOLD)
    assert s["exact"] and s["schema"]


def test_fenced_json_counts_but_is_not_strict():
    s = metrics.score_one(f"Sure!\n```json\n{json.dumps(GOLD)}\n```", GOLD)
    assert s["exact"] and s["json"] and not s["strict_json"]


def test_exact_match_ignoring_intent():
    r = metrics.summarize([metrics.score_one(json.dumps({**GOLD, "intent": "suggest"}), GOLD)], resamples=20)
    assert r["exact_match"] == 0 and r["exact_match_ignoring_intent"] == 1


def test_field_statuses():
    s = metrics.score_one('{"intent":"inform","name":"Portal","esrb":"E","has_multiplayer":1}', GOLD)
    assert s["fields"] == {
        "intent": "correct",
        "name": "wrong",
        "genres": "missing",
        "has_multiplayer": "wrong",
        "esrb": "extra",
    }
    assert not s["exact"] and not s["schema"]
    r = metrics.summarize([s], resamples=20)
    assert r["field_precision"] == pytest.approx(1 / 4) and r["field_recall"] == pytest.approx(1 / 4)


@pytest.mark.parametrize("raw", ["", "no idea", "[1, 2]", '{"intent": "inform"', "{oops}"])
def test_garbage_scores_zero(raw):
    s = metrics.score_one(raw, GOLD)
    assert not (s["json"] or s["schema"] or s["exact"])
    assert set(s["fields"].values()) == {"missing"}


def test_few_shot_examples_come_from_train_and_differ_in_intent():
    parts = splits()
    shots = prompts.pick_shots(parts["train"], 5)
    assert len({s["target"]["intent"] for s in shots}) == 5
    assert not {s["id"] for s in shots} & {e["id"] for e in parts["test"]}


def test_prompt_names_every_field():
    for field in GameMessage.model_fields:
        assert field in prompts.SYSTEM


def test_labels_cover_only_the_answer():
    pytest.importorskip("torch")
    from ftlab.train import Collator, encode

    class FakeTokenizer:
        eos_token = "$"

        def apply_chat_template(self, messages, **_):
            return messages[-1]["content"] + ">"

        def __call__(self, text, add_special_tokens=True):
            return type("Encoding", (), {"input_ids": [ord(c) for c in text]})

    row = encode(FakeTokenizer(), {"text": "hi", "target": {"intent": "inform"}})
    learned = "".join(chr(t) for t in row["labels"] if t != -100)
    assert learned == '{"intent":"inform"}$'
    batch = Collator(0)([row, {"input_ids": [1], "labels": [-100]}])
    assert batch["attention_mask"].sum(1).tolist() == [len(row["input_ids"]), 1]


def test_dashboard_renders():
    if not (ROOT / "results/summary.json").exists():
        pytest.skip("no results yet")
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=60).run()
    assert not app.exception
    summary = json.loads((ROOT / "results/summary.json").read_text())
    shown = [m.value for m in app.metric]
    assert f"{summary['systems']['lora']['exact_match']:.0%}" in shown
