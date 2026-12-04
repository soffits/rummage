from __future__ import annotations

from dataclasses import dataclass

BYTES = {"text": 4 << 20, "html": 8 << 20, "office": 64 << 20, "legacy-office": 64 << 20, "iwork": 256 << 20,
         "notebook": 32 << 20, "pdf": 128 << 20, "tar": 256 << 20, "image": 40 << 20,
         "rtf": 32 << 20, "epub": 64 << 20, "mail": 64 << 20}
MAX_CHARS = 400_000
MAX_PDF_PAGES = 5000
MAX_ARCHIVE_NAMES = 5000
MAX_ATTACHMENT_BYTES = 32 << 20
KEEP_CHARS = 12_000


@dataclass(frozen=True)
class Cut:
    what: str
    kept: int
    total: int | None
    unit: str
    setting: str | None
    reason: str | None = None

    def as_dict(self, source: str) -> dict:
        out = {"what": self.what, "kept": self.kept, "total": self.total, "unit": self.unit}
        out |= {"setting": f"sources.{source}.{self.setting}"} if self.setting else {}
        return out | ({"reason": self.reason} if self.reason else {})


@dataclass(frozen=True)
class Limits:
    bytes: dict
    max_chars: int = MAX_CHARS
    max_pdf_pages: int = MAX_PDF_PAGES
    max_archive_names: int = MAX_ARCHIVE_NAMES
    max_attachment_bytes: int = MAX_ATTACHMENT_BYTES

    @classmethod
    def of(cls, spec: dict) -> "Limits":
        return cls(bytes={**BYTES, **(spec.get("limits") or {})},
                   max_chars=int(spec.get("max_chars", MAX_CHARS)),
                   max_pdf_pages=int(spec.get("max_pdf_pages", MAX_PDF_PAGES)),
                   max_archive_names=int(spec.get("max_archive_names", MAX_ARCHIVE_NAMES)),
                   max_attachment_bytes=int(spec.get("max_attachment_bytes", MAX_ATTACHMENT_BYTES)))

    def too_big(self, kind: str, size: int) -> Cut | None:
        limit = self.bytes.get(kind)
        if limit is None or size <= limit:
            return None
        return Cut(f"{kind} file", 0, size, "bytes", f"limits.{kind}")

    def clip(self, text: str, what: str = "text") -> tuple[str, list[Cut]]:
        if len(text) <= self.max_chars:
            return text, []
        return text[: self.max_chars], [Cut(what, self.max_chars, len(text), "chars", "max_chars")]


UNLIMITED = Limits(bytes={}, max_chars=1 << 62, max_pdf_pages=1 << 62, max_archive_names=1 << 62,
                   max_attachment_bytes=1 << 62)


def record(item, cuts: list[Cut]) -> None:
    if cuts:
        item.info.setdefault("partial", []).extend(c.as_dict(item.source) for c in cuts)


def describe(entry: dict) -> str:
    if entry.get("reason"):
        lift = f" ({entry['setting']})" if entry.get("setting") else ""
        return f"{entry['what']} not read: {entry['reason']}{lift}"
    if entry["kept"] == 0:
        size = f" ({entry['total']} {entry['unit']})" if entry.get("total") else ""
        return f"{entry['what']} not read{size}, only its name; raise {entry['setting']} to read it"
    total = f" of {entry['total']}" if entry.get("total") is not None else ""
    return f"{entry['what']}: first {entry['kept']}{total} {entry['unit']} indexed; raise {entry['setting']}"
