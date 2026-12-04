from __future__ import annotations

from dataclasses import dataclass, field

from . import text as T


def _form(value: object) -> str:
    return " ".join(T.normalize(str(value)).split())


@dataclass(frozen=True)
class Aliases:
    others: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @classmethod
    def from_config(cls, table: dict | None) -> "Aliases":
        others: dict[str, list[str]] = {}
        for name, forms in (table or {}).items():
            group = list(dict.fromkeys(f for f in (_form(v) for v in [name, *([forms] if isinstance(forms, str)
                                                                              else list(forms or []))]) if f))
            if len(group) < 2:
                continue
            for form in group:
                for other in group:
                    if other != form and other not in others.setdefault(form, []):
                        others[form].append(other)
        return cls({form: tuple(rest) for form, rest in others.items()})

    def for_word(self, word: str) -> tuple[str, ...]:
        return self.others.get(word, ())

    def meaning_text(self, query: str) -> str:
        extra = [alt for word in T.terms(query) for alt in self.for_word(word)]
        extra = [a for a in dict.fromkeys(extra) if a not in T.normalize(query).split()]
        return f"{query} {' '.join(extra)}" if extra else query
