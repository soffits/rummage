from __future__ import annotations

from dataclasses import dataclass, field
from importlib.metadata import entry_points
from pathlib import Path
from typing import Iterable

from ..store import Item, Segment

GROUP = "rummage.sources"


@dataclass
class Plan:
    upserts: Iterable[Item]
    removed: list[str] = field(default_factory=list)
    state: dict | None = None
    total: int | None = None


class Source:
    name: str
    media = False
    reader = 0

    def __init__(self, name: str, spec: dict, data_dir: Path):
        self.name = name

    def plan(self, known: dict[str, str | None], state: dict) -> Plan:
        raise NotImplementedError

    def load(self, item: Item) -> list[Segment]:
        raise NotImplementedError

    def reader_of(self, key: str) -> int | None:
        return None

    def watch_roots(self) -> list[Path]:
        return []

    @classmethod
    def detect(cls) -> dict | None:
        return None


def available() -> dict[str, str]:
    return {ep.name: ep.value for ep in entry_points(group=GROUP)}


def load_type(kind: str) -> type[Source]:
    matches = [ep for ep in entry_points(group=GROUP) if ep.name == kind]
    if not matches:
        known = ", ".join(sorted(available())) or "none"
        raise ValueError(f"no source type {kind!r} is installed (installed: {known})")
    try:
        return matches[0].load()
    except ImportError as error:
        raise ValueError(f"source type {kind!r} needs a missing package ({error.name}); "
                         f"install its extra, e.g. `rummage[{kind}]`") from error


def detected() -> dict[str, dict]:
    out = {}
    for kind in sorted(available()):
        try:
            cls = load_type(kind)
        except Exception:
            continue
        spec = cls.detect()
        if spec:
            out[kind] = spec
    return out


def found(sources: dict[str, dict]) -> dict[str, dict]:
    configured_types = {s.get("type") for s in sources.values()}
    return {k: spec for k, spec in detected().items() if k not in sources and k not in configured_types}


def build(name: str, spec: dict, data_dir: Path) -> Source:
    try:
        cls = load_type(spec.get("type"))
    except ValueError as error:
        raise ValueError(f"source {name}: {error}") from error
    return cls(name, spec, data_dir)
