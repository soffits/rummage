import json

import numpy as np

from rummage import config as C
from rummage import switch
from rummage import text as T
from rummage.aliases import Aliases
from rummage.cli import main
from rummage.search import Searcher
from rummage.sources import build
from rummage.store import Item, Segment, Store
from conftest import DIM, PROFILE, index_all
from test_recall import _NoModel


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
    a = Aliases.load({"DeepSeek": ["DS"], "kubernetes": ["k8s", "kube"], "lonely": [], "same": "same"})
    assert a.others == {"deepseek": ("ds",), "ds": ("deepseek",), "kubernetes": ("k8s", "kube"),
                        "k8s": ("kubernetes", "kube"), "kube": ("kubernetes", "k8s")}
    assert a.notes == {} and Aliases.load(None).others == {}


def test_a_form_in_two_groups_takes_both_without_chaining():
    a = Aliases.load({"ds": ["deepseek"], "dataset": ["ds"]})
    assert set(a.others["ds"]) == {"deepseek", "dataset"}
    assert a.others["deepseek"] == ("ds",)


def test_meaning_text_adds_the_other_forms_once():
    a = Aliases.load({"deepseek": ["ds"]})
    assert a.meaning_text("ds") == "ds deepseek"
    assert a.meaning_text("DeepSeek route") == "DeepSeek route ds"
    assert a.meaning_text("ds deepseek") == "ds deepseek"
    assert a.meaning_text("route") == "route"


def test_a_name_is_found_as_a_whole_word_or_inside_cjk_text():
    a = Aliases.load({"ds": ["deepseek"]}, [(7, ["Ann Lee", "小明明"])])
    assert a.expand("用ds写代码") == {"ds": ("deepseek",)}
    assert a.expand("the dsh harness") == {} and a.named("annual leave") == {}
    assert a.named("小明明的护照") == {7: "小明明"} and a.named("ann lee's passport") == {7: "ann lee"}
    assert a.expand("小明明的护照") == {"小明": ("ann lee",), "明明": ("ann lee",)}


def test_a_query_finds_text_that_only_has_the_other_form(tmp_path):
    store = _store(tmp_path, {"short": "switched the route to ds for the night run",
                              "long": "the DeepSeek provider failed twice",
                              "other": "an unrelated note about cats"})
    a = Aliases.load({"deepseek": ["ds"]})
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
    searcher = Searcher(store, aliases=Aliases.load({"deepseek": ["deep seek"]}))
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


def test_a_note_declaring_names_is_found_under_any_of_them(tmp_path, capsys, monkeypatch):
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "person.md").write_text("---\nnames: [Robin Vale, 小雀]\n---\nPrefers trains to flying.\n",
                                     encoding="utf-8")
    (notes / "visa.md").write_text("Visa checklist of Robin Vale: two photos and a bank letter.\n", encoding="utf-8")
    cfg = tmp_path / "config.toml"
    cfg.write_text(f"data_dir = '{tmp_path / 'data'}'\n[sources.notes]\ntype = \"markdown\"\nroot = '{notes}'\n",
                   encoding="utf-8")
    store = Store(tmp_path / "data" / "index.db")
    index_all(store, build("notes", {"type": "markdown", "root": str(notes)}, tmp_path), _NoModel(),
              lambda *a: None, print)
    store.close()

    def refs(command, *args):
        assert main(["--config", str(cfg), command, "--json", *args]) == 0
        return [(h["ref"], h.get("named")) for h in json.loads(capsys.readouterr().out)["results"]]

    assert refs("search", "--words-only", "小雀的visa checklist") == [("person.md", "小雀"), ("visa.md", None)]
    assert refs("search", "--words-only", "--path", "visa.md", "小雀的visa checklist") == [("visa.md", None)]
    assert refs("recall", "小雀下周几点到车站接她回家吃饭")[0] == ("person.md", "小雀")
