from __future__ import annotations

import re

MASK = "[secret]"

_PATTERNS = [
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
    r"\b(?:AKIA|ASIA|AGPA|AIDA|AROA)[0-9A-Z]{16}\b",
    r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}\b",
    r"\bgithub_pat_[A-Za-z0-9_]{40,}\b",
    r"\bglpat-[A-Za-z0-9_\-]{20,}\b",
    r"\bxox[abposr]-[A-Za-z0-9\-]{10,}\b",
    r"\bsk-(?:ant-|proj-|svcacct-|or-v1-)?[A-Za-z0-9_\-]{20,}\b",
    r"\bAIza[0-9A-Za-z_\-]{35}\b",
    r"\b(?:sk|rk|pk)_live_[0-9A-Za-z]{20,}\b",
    r"\bhf_[A-Za-z0-9]{30,}\b",
    r"\b\d{8,10}:AA[0-9A-Za-z_\-]{30,}\b",
    r"\beyJ[A-Za-z0-9_\-]{10,}\.eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\b",
]
_URL_CREDENTIAL = re.compile(r"(\b[a-z][a-z0-9+.\-]*://[^\s:/@]+:)[^\s@/]+(@)", re.I)
_ASSIGNED = re.compile(
    r"""((?:pass(?:word|wd)?|secret|token|api[_\-]?key|access[_\-]?key|private[_\-]?key|client[_\-]?secret|auth)"""
    r"""["']?\s*[:=]\s*["']?)([^\s"',;]{8,})""", re.I)
_BEARER = re.compile(r"(\bBearer\s+)[A-Za-z0-9._~+/\-]{16,}=*", re.I)
_FIXED = re.compile("|".join(f"(?:{p})" for p in _PATTERNS))


def mask_count(text: str | None) -> tuple[str | None, int]:
    if not text:
        return text, 0
    text, fixed = _FIXED.subn(MASK, text)
    text, url = _URL_CREDENTIAL.subn(lambda m: m.group(1) + MASK + m.group(2), text)
    text, bearer = _BEARER.subn(lambda m: m.group(1) + MASK, text)
    assigned = 0

    def assign(m):
        nonlocal assigned
        if m.group(2) == MASK:
            return m.group(0)
        assigned += 1
        return m.group(1) + MASK

    text = _ASSIGNED.sub(assign, text)
    return text, fixed + url + bearer + assigned


def mask(text: str | None) -> str | None:
    return mask_count(text)[0]


def mask_value(value) -> tuple[object, int]:
    if isinstance(value, str):
        return mask_count(value)
    if isinstance(value, list):
        pairs = [mask_value(v) for v in value]
        return [v for v, _ in pairs], sum(n for _, n in pairs)
    if isinstance(value, dict):
        pairs = {k: mask_value(v) for k, v in value.items()}
        return {k: v for k, (v, _) in pairs.items()}, sum(n for _, n in pairs.values())
    return value, 0


def shown(value: dict, show: bool, masks) -> dict:
    if show or not masks(value.get("source", "")):
        return value
    value, count = mask_value(value)
    if count:
        value["masked"] = count
    return value


def masked_total(values) -> int:
    return sum(v.get("masked", 0) for v in values if isinstance(v, dict))
