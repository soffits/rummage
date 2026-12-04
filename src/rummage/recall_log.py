from __future__ import annotations

import json
import os
import time
from pathlib import Path

FILE = "recalled.jsonl"
SEEN_HOURS = 6
KEEP_HOURS = 24
HUB_SESSIONS = 3
PRUNE_BYTES = 256 * 1024


def _path(data_dir: Path) -> Path:
    return Path(data_dir) / FILE


def load(data_dir: Path, now: float | None = None) -> list[dict]:
    path = _path(data_dir)
    if not path.exists():
        return []
    since = (time.time() if now is None else now) - KEEP_HOURS * 3600
    out = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if isinstance(entry, dict) and entry.get("at", 0) >= since:
            out.append(entry)
    return out


def seen(entries: list[dict], session: str | None, now: float | None = None) -> set[str]:
    if not session:
        return set()
    since = (time.time() if now is None else now) - SEEN_HOURS * 3600
    return {i for e in entries if e.get("session") == session and e.get("at", 0) >= since for i in e.get("items", [])}


def hubs(entries: list[dict], session: str | None) -> set[str]:
    others: dict[str, set] = {}
    for e in entries:
        who = e.get("session")
        if not who or who == session:
            continue
        for item in e.get("items", []):
            others.setdefault(item, set()).add(who)
    return {item for item, who in others.items() if len(who) >= HUB_SESSIONS}


def add(data_dir: Path, session: str | None, items: list[str], now: float | None = None) -> None:
    if not session or not items:
        return
    path = _path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    now = time.time() if now is None else now
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"at": round(now, 3), "session": session, "items": items}, ensure_ascii=False) + "\n")
    if path.stat().st_size > PRUNE_BYTES:
        tmp = path.with_name(f"{FILE}.{os.getpid()}.tmp")
        tmp.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in load(data_dir, now)),
                       encoding="utf-8")
        tmp.replace(path)
