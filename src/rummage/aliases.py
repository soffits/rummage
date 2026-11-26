"""Words that mean the same thing, from the config's `[aliases]` table: a search for one finds text that only has
another ("DeepSeek route" finds a chat turn that says "ds"). Each entry is one group, written as the long form and
its other forms; every form stands for all the others, in both directions.

    [aliases]
    deepseek = ["ds"]
    kubernetes = ["k8s", "kube"]

A query word that is in a group also matches the group's other forms in the keyword index, and the query's meaning
vector is made from the query plus those forms, since a two-letter token alone carries almost no meaning. A form may
be a phrase ("deep seek"); it then only ever matches text, as a query word is one word. Groups are not chained: a
form in two groups takes both groups' forms, and their forms do not borrow each other's.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import text as T


def _form(value: object) -> str:
    return " ".join(T.normalize(str(value)).split())


@dataclass(frozen=True)
class Aliases:
    others: dict[str, tuple[str, ...]] = field(default_factory=dict)   # a normalized form -> the group's other forms

    @classmethod
    def from_config(cls, table: dict | None) -> "Aliases":
        """Reads the `[aliases]` table (`name = [forms...]`; a bare string is one form). Entries without two
        different forms are skipped."""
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
        """The other forms of a normalized query word (none when it is in no group)."""
        return self.others.get(word, ())

    def meaning_text(self, query: str) -> str:
        """`query` with the other forms of its words added, for the vector that stands for it."""
        extra = [alt for word in T.terms(query) for alt in self.for_word(word)]
        extra = [a for a in dict.fromkeys(extra) if a not in T.normalize(query).split()]
        return f"{query} {' '.join(extra)}" if extra else query
