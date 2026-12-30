"""The Pydantic schema every model output is validated against."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, StrictBool


class Intent(str, Enum):
    inform = "inform"
    give_opinion = "give_opinion"
    recommend = "recommend"
    suggest = "suggest"
    confirm = "confirm"
    verify_attribute = "verify_attribute"
    request = "request"
    request_attribute = "request_attribute"
    request_explanation = "request_explanation"


class Esrb(str, Enum):
    E = "E"
    E10 = "E10+"
    T = "T"
    M = "M"


class Rating(str, Enum):
    poor = "poor"
    average = "average"
    good = "good"
    excellent = "excellent"


class Genre(str, Enum):
    action = "action"
    action_adventure = "action-adventure"
    adventure = "adventure"
    arcade = "arcade"
    driving_racing = "driving/racing"
    fighting = "fighting"
    hack_and_slash = "hack-and-slash"
    indie = "indie"
    mmorpg = "MMORPG"
    music = "music"
    pinball = "pinball"
    platformer = "platformer"
    point_and_click = "point-and-click"
    puzzle = "puzzle"
    real_time_strategy = "real-time strategy"
    role_playing = "role-playing"
    shooter = "shooter"
    simulation = "simulation"
    sport = "sport"
    strategy = "strategy"
    tactical = "tactical"
    text_adventure = "text adventure"
    trivia_board_game = "trivia/board game"
    turn_based_strategy = "turn-based strategy"
    vehicular_combat = "vehicular combat"


class Perspective(str, Enum):
    first_person = "first person"
    third_person = "third person"
    side_view = "side view"
    bird_view = "bird view"


class Platform(str, Enum):
    pc = "PC"
    playstation = "PlayStation"
    xbox = "Xbox"
    nintendo = "Nintendo"
    nintendo_switch = "Nintendo Switch"


class Attribute(str, Enum):
    """Attributes a `request_attribute` message can ask about."""

    esrb = "esrb"
    genres = "genres"
    platforms = "platforms"
    available_on_steam = "available_on_steam"
    has_linux_release = "has_linux_release"
    has_mac_release = "has_mac_release"
    has_multiplayer = "has_multiplayer"
    player_perspective = "player_perspective"
    release_year = "release_year"
    developer = "developer"


class GameMessage(BaseModel):
    """Structured content of one chat message about a video game.

    Only `intent` is required. A field the message does not mention is omitted.
    """

    model_config = ConfigDict(extra="forbid")

    intent: Intent
    name: str | None = None
    developer: str | None = None
    release_year: int | None = Field(default=None, ge=1950, le=2100, strict=True)
    exp_release_date: str | None = None
    esrb: Esrb | None = None
    rating: Rating | None = None
    genres: list[Genre] | None = None
    player_perspective: list[Perspective] | None = None
    platforms: list[Platform] | None = None
    has_multiplayer: StrictBool | None = None
    available_on_steam: StrictBool | None = None
    has_linux_release: StrictBool | None = None
    has_mac_release: StrictBool | None = None
    specifier: str | None = None
    requested_attribute: Attribute | None = None

    def to_json(self) -> str:
        return self.model_dump_json(exclude_none=True)


FIELDS = list(GameMessage.model_fields)
LIST_FIELDS = {"genres", "player_perspective", "platforms"}
BOOL_FIELDS = {"has_multiplayer", "available_on_steam", "has_linux_release", "has_mac_release"}
