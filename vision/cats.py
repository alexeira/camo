from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

GENERIC = "gato"
PROFILE_ORANGE = "orange"
PROFILE_GREY = "grey"
DEFAULT_COLOR = "#e2e8f0"

_ID_PATTERN = re.compile(r"^[a-z0-9-]{1,32}$")
_COLOR_PATTERN = re.compile(r"^#[0-9a-fA-F]{6}$")
_RESERVED_IDS = {GENERIC, "none"}


@dataclass(frozen=True)
class Cat:
    id: str
    name: str
    profile: str
    color: str = ""
    photo: str = ""


@dataclass(frozen=True)
class Cats:
    """Identified cats. The detector tells coats apart by colour profile, so
    each profile holds at most one cat."""

    cats: tuple[Cat, ...] = ()

    def __post_init__(self) -> None:
        ids: set[str] = set()
        profiles: set[str] = set()
        for cat in self.cats:
            if not _ID_PATTERN.match(cat.id) or cat.id in _RESERVED_IDS:
                raise ValueError(f"id de gato inválido: {cat.id!r}")
            if not cat.name.strip():
                raise ValueError(f"gato {cat.id!r}: falta el nombre")
            if cat.profile not in (PROFILE_ORANGE, PROFILE_GREY):
                raise ValueError(f"gato {cat.id!r}: profile debe ser {PROFILE_ORANGE!r} o {PROFILE_GREY!r}")
            if cat.color and not _COLOR_PATTERN.match(cat.color):
                raise ValueError(f"gato {cat.id!r}: color debe ser #rrggbb")
            if cat.id in ids:
                raise ValueError(f"gato {cat.id!r} repetido")
            if cat.profile in profiles:
                raise ValueError(f"dos gatos con profile {cat.profile!r}")
            ids.add(cat.id)
            profiles.add(cat.profile)

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(cat.id for cat in self.cats)

    def for_profile(self, profile: str) -> Cat | None:
        return next((cat for cat in self.cats if cat.profile == profile), None)

    def get(self, cat_id: str) -> Cat | None:
        return next((cat for cat in self.cats if cat.id == cat_id), None)

    def color(self, label: str) -> str:
        cat = self.get(label)
        return cat.color if cat and cat.color else DEFAULT_COLOR


def load_cats(path: str) -> Cats:
    """Lee el archivo de gatos. Sin archivo no hay gatos identificados y todo se
    reporta como gato genérico."""
    if not path or not Path(path).is_file():
        return Cats()
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return Cats(
        tuple(
            Cat(
                id=str(item.get("id", "")).strip().lower(),
                name=str(item.get("name", "")).strip(),
                profile=str(item.get("profile", "")),
                color=str(item.get("color", "")),
                photo=str(item.get("photo", "")),
            )
            for item in data.get("cats") or []
        )
    )
