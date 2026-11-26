
import numpy as np

from rummage import config as C
from rummage import switch
from rummage import text as T
from rummage.aliases import Aliases
from rummage.search import Searcher
from rummage.store import Item, Segment, Store
from conftest import DIM, PROFILE


def _vec(seed: int) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=DIM).astype(np.float32)
    return v / np.linalg.norm(v)


def _store(tmp_path, texts: dict[str, str]) -> Store:
    store = Store(tmp_path / "index.db")
    switch.activate(store, PROFILE)
    for n, (ref, text) in enumerate(texts.items()):
        store.put(Item("s", ref, "note", ref, ref), [Segment("text", text, loc="0", vectors={PROFILE.version: _vec(n)})])
    store.commit()
    return store


def test_groups_are_symmetric_and_normalized():
    a = Aliases.from_config({"DeepSeek": ["DS"], "kubernetes": ["k8s", "kube"], "lonely": [], "same": "same"})
    assert a.for_word("ds") == ("deepseek",)
    assert a.for_word("deepseek") == ("ds",)
    assert a.for_word("k8s") == ("kubernetes", "kube")
    assert a.for_word("lonely") == () and a.for_word("same") == () and a.for_word("cat") == ()
    assert Aliases.from_config(None).others == {}


def test_a_form_in_two_groups_takes_both_without_chaining():
    a = Aliases.from_config({"ds": ["deepseek"], "dataset": ["ds"]})
    assert set(a.for_word("ds")) == {"deepseek", "dataset"}
    assert a.for_word("deepseek") == ("ds",)


def test_meaning_text_adds_the_other_forms_once():
    a = Aliases.from_config({"deepseek": ["ds"]})
    assert a.meaning_text("ds") == "ds deepseek"
    assert a.meaning_text("DeepSeek route") == "DeepSeek route ds"
    assert a.meaning_text("ds deepseek") == "ds deepseek"
    assert a.meaning_text("route") == "route"


def test_a_query_finds_text_that_only_has_the_other_form(tmp_path):
    store = _store(tmp_path, {"short": "switched the route to ds for the night run",
                              "long": "the DeepSeek provider failed twice",
                              "other": "an unrelated note about cats"})
    a = Aliases.from_config({"deepseek": ["ds"]})
    plain = Searcher(store)
    assert [h.ref for h in plain.search("DeepSeek", None, limit=5)] == ["long"]
    searcher = Searcher(store, aliases=a)
    assert {h.ref for h in searcher.search("DeepSeek", None, limit=5)} == {"short", "long"}
    assert searcher.expanded == {"deepseek": ["ds"]}
    hits = searcher.search("ds", None, limit=5)
    assert {h.ref for h in hits} == {"short", "long"}
    assert all(h.words == 1.0 for h in hits)
    assert "ds" in next(h for h in hits if h.ref == "short").snippet
    assert searcher.search("cats", None, limit=5)[0].ref == "other" and searcher.expanded == {}
    store.close()


def test_a_phrase_form_matches_text_only(tmp_path):
    store = _store(tmp_path, {"a": "we compared deep seek and others", "b": "nothing here"})
    searcher = Searcher(store, aliases=Aliases.from_config({"deepseek": ["deep seek"]}))
    assert [h.ref for h in searcher.search("deepseek", None, limit=5)] == ["a"]
    assert searcher.search("deep seek", None, limit=5)[0].ref == "a"
    store.close()


def test_config_reads_the_aliases_table(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('[aliases]\ndeepseek = ["ds"]\n', encoding="utf-8")
    cfg = C.load(path)
    assert cfg.aliases == {"deepseek": ["ds"]}
    assert C.load(tmp_path / "none.toml").aliases == {}
    assert T.terms("ds") == ["ds"]
