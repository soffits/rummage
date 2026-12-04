from __future__ import annotations

import json
import math

from .secrets import masked_total

SCHEMA = "rummage.search.v1"
ERROR_SCHEMA = "rummage.error.v1"

OK, FAILED, USAGE, INDEX_MISSING, INDEX_BUSY, MODEL_MISSING = 0, 1, 2, 3, 4, 5


def strong_count(scores: list[float], ratio: float = 0.5) -> int:
    if not scores or scores[0] <= 0:
        return len(scores)
    return sum(1 for s in scores if s >= scores[0] * ratio)


def next_actions(status: str) -> list[dict]:
    if status == "empty_index":
        return [{"intent": "build_index", "reason": "Nothing is indexed yet.", "command": ["rummage", "index"]}]
    return []


def show_secrets_command(argv: list[str]) -> list[str]:
    return ["rummage", *argv] + ([] if "--show-secrets" in argv else ["--show-secrets"])


def note_scope(doc: dict, scope: dict, line: str, limited: bool, argv: list[str]) -> dict:
    doc["scope"] = scope
    if scope.get("note"):
        doc.setdefault("next_actions", []).append(
            {"intent": "add_project", "reason": scope["note"][0].upper() + scope["note"][1:] + ".",
             "command": ["rummage", "project", "ensure"]})
    if limited:
        doc.setdefault("next_actions", []).append(
            {"intent": "widen_scope", "reason": line[0].upper() + line[1:] + ".", "command": ["rummage", *argv, "--all"]})
    return doc


def original_command(ref: str) -> list[str]:
    return ["rummage", "get", ref, "--original"]


def note_hidden(doc: dict, results: list[dict], show_command, original_for=original_command) -> dict:
    masked = masked_total(results)
    partial = [r for r in results if r.get("partial")]
    doc["summary"]["masked_secrets"] = masked
    doc["summary"]["partial_results"] = len(partial)
    actions = doc.setdefault("next_actions", [])
    if masked:
        actions.append({"intent": "show_secrets",
                        "reason": f"{masked} values that look like credentials were masked as [secret].",
                        "command": show_command})
    if partial:
        first = partial[0]
        setting = next((p["setting"] for h in partial for p in h["partial"] if p.get("setting")), None)
        lift = f" ({setting} and similar settings lift the limits)" if setting else ""
        actions.append({"intent": "read_original",
                        "reason": f"{len(partial)} results were indexed only in part{lift}; read the whole original.",
                        "command": original_for(first["id"])})
    return doc


def build(args, hits: list[dict], seconds: float, index_empty: bool) -> dict:
    strong = strong_count([h["score"] for h in hits])
    if hits:
        status = "ok"
    elif index_empty:
        status = "empty_index"
    else:
        status = "no_results"
    return {
        "schema": SCHEMA,
        "query": args.query,
        "status": status,
        "request": {"limit": args.limit, "sources": args.source or [], "kinds": args.kind or [],
                    "paths": getattr(args, "path", None) or [], "globs": getattr(args, "glob", None) or [],
                    "mode": "words" if args.words_only else "hybrid", "sort": args.sort},
        "summary": {"result_count": len(hits), "strong": strong, "top_score": hits[0]["score"] if hits else None,
                    "meaning_matches": sum(1 for h in hits if (h.get("z") or 0) >= 2),
                    "word_matches": sum(1 for h in hits if h.get("words")), "seconds": round(seconds, 2)},
        "results": hits,
        "next_actions": next_actions(status),
    }


def mark_degraded(doc: dict, reason: str | None) -> dict:
    if reason:
        doc["request"]["mode"] = "words"
        doc["summary"]["degraded_reason"] = reason
    return doc


def tokens(doc: dict) -> int:
    return math.ceil(len(json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode()) / 4)


_OPTIONAL_FIELDS = (("info", True), ("cosine", True), ("segment", True), ("snippet", False), ("title", False))


def fit(doc: dict, budget: int) -> dict:
    dropped: dict = {"fields": [], "results": 0}
    for field, from_top in _OPTIONAL_FIELDS:
        if tokens(doc) <= budget:
            break
        for hit in doc["results"][0 if from_top else 1:]:
            hit.pop(field, None)
        dropped["fields"].append(field)
    while tokens(doc) > budget and len(doc["results"]) > 1:
        doc["results"].pop()
        dropped["results"] += 1
    doc["summary"]["budget"] = {"requested": budget, "estimated": tokens(doc), "dropped": dropped,
                                "over_minimum": tokens(doc) > budget}
    return doc


def error(status: str, message: str, actions: list[dict] | None = None) -> dict:
    return {"schema": ERROR_SCHEMA, "status": status, "message": message, "next_actions": actions or []}
