"""Prompt used by every system, so the comparison isolates the fine-tuning."""

from __future__ import annotations

import json

from .schema import Attribute, Esrb, Genre, Intent, Perspective, Platform, Rating


def _options(enum) -> str:
    return " | ".join(member.value for member in enum)


SYSTEM = f"""Extract structured data from a chat message about a video game.
Reply with one JSON object and nothing else. Include only fields the message expresses; omit the rest.

intent (required): {_options(Intent)}
name: game title, string
developer: string
release_year: integer
exp_release_date: expected release date of an unreleased game, string
esrb: {_options(Esrb)}
rating: speaker's opinion of the game, {_options(Rating)}
genres: list of {_options(Genre)}
player_perspective: list of {_options(Perspective)}
platforms: list of {_options(Platform)}
has_multiplayer, available_on_steam, has_linux_release, has_mac_release: true | false
specifier: adjective describing the kind of game asked about, string
requested_attribute: only for request_attribute, the field being asked about: {_options(Attribute)}"""


def messages(text: str, shots: list[dict] | None = None) -> list[dict]:
    chat = [{"role": "system", "content": SYSTEM}]
    for shot in shots or []:
        chat.append({"role": "user", "content": shot["text"]})
        chat.append({"role": "assistant", "content": target_json(shot["target"])})
    chat.append({"role": "user", "content": text})
    return chat


def target_json(target: dict) -> str:
    return json.dumps(target, ensure_ascii=False, separators=(",", ":"))


def render(tokenizer, text: str, shots: list[dict] | None = None) -> str:
    """Prompt string ending where the model should start writing JSON (thinking disabled)."""
    return tokenizer.apply_chat_template(
        messages(text, shots), tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def pick_shots(train: list[dict], k: int) -> list[dict]:
    """First k training examples that each show a different intent. Deterministic."""
    shots, intents = [], set()
    for example in train:
        if len(shots) == k:
            break
        if example["target"]["intent"] not in intents:
            intents.add(example["target"]["intent"])
            shots.append(example)
    return shots
