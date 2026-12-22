from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from . import text as T


def _form(value: object) -> str:
    return " ".join(T.normalize(str(value)).split())


@dataclass(frozen=True)
class Aliases:
    others: dict[str, tuple[str, ...]] = field(default_factory=dict)
    notes: dict[str, tuple[int, ...]] = field(default_factory=dict)

    @classmethod
    def load(cls, table: dict | None, declared: Iterable[tuple[int, list]] = ()) -> "Aliases":
        groups = [(None, [name, *([forms] if isinstance(forms, str) else list(forms or []))])
                  for name, forms in (table or {}).items()]
        others: dict[str, dict[str, None]] = {}
        notes: dict[str, dict[int, None]] = {}
        for note, names in [*groups, *declared]:
            group = list(dict.fromkeys(f for f in (_form(v) for v in names) if f))
            for form in group:
                if note is not None:
                    notes.setdefault(form, {})[note] = None
                others.setdefault(form, {}).update(dict.fromkeys(f for f in group if f != form))
        return cls({form: tuple(rest) for form, rest in others.items() if rest},
                   {form: tuple(ids) for form, ids in notes.items()})

    def said(self, query: str) -> list[str]:
        text = _form(query)
        return [f for f in dict.fromkeys([*self.others, *self.notes]) if T.occurs(f, text)]

    def expand(self, query: str) -> dict[str, tuple[str, ...]]:
        said = self.said(query)
        found = {}
        for word in T.terms(query):
            forms = tuple(dict.fromkeys(o for f in said if word in T.terms(f) for o in self.others.get(f, ())))
            if forms:
                found[word] = forms
        return found

    def named(self, query: str) -> dict[int, str]:
        found: dict[int, str] = {}
        for form in self.said(query):
            for note in self.notes.get(form, ()):
                found.setdefault(note, form)
        return found

    def meaning_text(self, query: str) -> str:
        said = self.said(query)
        extra = list(dict.fromkeys(o for f in said for o in self.others.get(f, ()) if o not in said))
        return f"{query} {' '.join(extra)}" if extra else query
