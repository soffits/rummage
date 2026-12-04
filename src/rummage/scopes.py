from __future__ import annotations

import fnmatch
import os
from dataclasses import dataclass
from pathlib import Path

from . import config as C
from .store import Within, folder_key

ALL = "all"


@dataclass
class Resolved:
    name: str
    kind: str
    folder: str | None
    within: Within | None
    folders: list[str]
    note: str | None = None

    def describe(self) -> dict:
        out: dict = {"name": self.name, "kind": self.kind, "folder": self.folder}
        if self.within is not None:
            out["sources"] = self.within.sources
            out["folders"] = self.folders
            out["hidden_sources"] = self.within.hidden
        if self.note:
            out["note"] = self.note
        return out

    def limited(self) -> bool:
        return self.within is not None and not (self.within.everything and not self.within.hidden)

    def worth_saying(self) -> bool:
        return self.limited() or bool(self.note)

    def line(self) -> str:
        note = f" ({self.note})" if self.note else ""
        if self.kind == "everything":
            return "scope: everything (--all)" + note
        label = {"all": "all", "scope": f"scope {self.name}", "project": f"project {self.name}"}[self.kind]
        within = self.within
        if within.everything:
            what = "everything"
        else:
            what = "items under " + ", ".join(self.folders) if self.folders else "nothing under a folder"
            if within.sources:
                what += " and the sources " + ", ".join(within.sources)
        hidden = f"; other folders' own files left out ({', '.join(within.hidden)})" if within.hidden else ""
        widen = "; --all for everything" if self.limited() else ""
        return f"scope: {label}: {what}{hidden}{widen}{note}"


def _under(path: str, folder: str) -> bool:
    return path == folder or path.startswith(folder.rstrip(os.sep) + os.sep)


def repo_folders(path: Path) -> list[Path]:
    for folder in (path, *path.parents):
        dotgit = folder / ".git"
        if dotgit.is_dir():
            common, top = dotgit, folder
            break
        if dotgit.is_file():
            try:
                line = dotgit.read_text(encoding="utf-8").strip()
            except OSError:
                return []
            if not line.startswith("gitdir:"):
                return []
            gitdir = (folder / line[len("gitdir:"):].strip()).resolve()
            try:
                common = (gitdir / (gitdir / "commondir").read_text(encoding="utf-8").strip()).resolve()
            except OSError:
                common = gitdir
            top = common.parent if common.name == ".git" and common != gitdir else folder
            break
    else:
        return []
    out = [top]
    for pointer in sorted((common / "worktrees").glob("*/gitdir")):
        try:
            other = Path(pointer.read_text(encoding="utf-8").strip()).parent
        except OSError:
            continue
        if other not in out:
            out.append(other)
    return out


def source_roots(cfg: C.Config) -> dict[str, str]:
    return {name: folder_key(spec["root"]) for name, spec in cfg.sources.items() if spec.get("root")}


def local_sources(cfg: C.Config) -> dict[str, str]:
    roots = source_roots(cfg)
    return {name: roots[name] for name, spec in cfg.sources.items() if spec.get("local") and name in roots}


def read_by_a_source(cfg: C.Config, folders: list[str]) -> bool:
    return any(_under(folder, root) or _under(root, folder) for root in source_roots(cfg).values() for folder in folders)


def within(cfg: C.Config, folders: list[str], patterns: list[str], here: str | None) -> Within:
    hidden = [name for name, root in local_sources(cfg).items() if here is None or not _under(here, root)]
    if "*" in patterns:
        return Within(everything=True, hidden=hidden)
    sources = [name for name in cfg.sources if name not in hidden and any(fnmatch.fnmatch(name, p) for p in patterns)]
    parts = []
    for name, root in source_roots(cfg).items():
        if name in hidden or name in sources:
            continue
        for folder in folders:
            if _under(folder, root):
                rel = os.path.relpath(folder, root)
                parts.append((name, "" if rel == "." else rel.replace(os.sep, "/")))
            elif _under(root, folder):
                parts.append((name, ""))
    return Within(sources=sources, parts=list(dict.fromkeys(parts)), folders=folders, hidden=hidden)


def resolve(cfg: C.Config, cwd: str | os.PathLike | None, everything: bool = False) -> Resolved:
    if everything:
        return Resolved(ALL, "everything", None, None, [])
    here = folder_key(cwd) if cwd else None
    unindexed: str | None = None
    best: tuple[int, int, str, str, str, list[str], list[str]] | None = None

    def consider(kind: str, name: str, folder: str, folders: list[str], patterns: list[str], rank: int) -> None:
        nonlocal best
        depth = len(Path(folder).parts)
        if best is None or (depth, rank) > best[:2]:
            best = (depth, rank, kind, name, folder, folders, patterns)

    if here:
        for name, spec in cfg.scopes.items():
            dirs = [folder_key(d) for d in spec.get("dirs") or []]
            for folder in dirs:
                if _under(here, folder):
                    consider("scope", name, folder, dirs, list(spec.get("sources") or []), 1)
        if cfg.project_scopes:
            repo = [folder_key(f) for f in repo_folders(Path(here))]
            if repo and read_by_a_source(cfg, repo):
                consider("project", Path(repo[0]).name, repo[0], repo, [], 0)
            elif repo:
                unindexed = repo[0]
        for name, root in local_sources(cfg).items():
            if _under(here, root):
                consider("project", Path(root).name, root, [root], [], 0)
    if best is None:
        note = (f"{unindexed} isn't indexed, so this searched the default scope; `rummage project ensure` adds it"
                if unindexed else None)
        spec = cfg.scopes.get(cfg.default_scope)
        if spec is None:
            return Resolved(ALL, "all", None, within(cfg, [], ["*"], here), [], note)
        dirs = [folder_key(d) for d in spec.get("dirs") or []]
        return Resolved(cfg.default_scope, "scope", None, within(cfg, dirs, list(spec.get("sources") or []), here),
                        dirs, note)
    _, _, kind, name, folder, folders, patterns = best
    return Resolved(name, kind, folder, within(cfg, folders, patterns, here), folders)
