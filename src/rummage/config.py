from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .models import DEFAULT as DEFAULT_MODEL


@dataclass
class Config:
    path: Path
    data_dir: Path
    threads: int = 2
    max_threads: int = 0
    background_threads: int = 1
    nice: int = 10
    llama_server: str | None = None
    embedder_url: str | None = None
    ocr_url: str | None = None
    daemon_idle_minutes: float = 20
    model: str = DEFAULT_MODEL
    models: dict[str, dict] = field(default_factory=dict)
    sources: dict[str, dict] = field(default_factory=dict)
    scopes: dict[str, dict] = field(default_factory=dict)
    default_scope: str = "all"
    project_scopes: bool = True
    aliases: dict[str, list[str]] = field(default_factory=dict)

    @property
    def index_path(self) -> Path:
        return self.data_dir / "index.db"

    @property
    def log_dir(self) -> Path:
        return self.data_dir / "logs"

    @property
    def vector_threads(self) -> int:
        return max(1, min(self.threads, self.background_threads - 1 if self.background_threads > 1 else 1))

    @property
    def vector_max_threads(self) -> int:
        return min(self.max_threads, self.background_threads)

    @property
    def reading_threads(self) -> int:
        return max(1, self.background_threads - self.vector_threads)

    @property
    def query_threads(self) -> int:
        return 1

    @property
    def picture_query_threads(self) -> int:
        return max(1, min(3, usable_cores() - 1))


def usable_cores() -> int:
    if hasattr(os, "sched_getaffinity"):
        return max(1, len(os.sched_getaffinity(0)))
    return max(1, os.cpu_count() or 1)


def _base(xdg: str, windows: str, fallback: str) -> Path:
    if os.environ.get(xdg):
        return Path(os.environ[xdg])
    if os.name == "nt" and os.environ.get(windows):
        return Path(os.environ[windows])
    return Path.home() / fallback


def _max_threads(value) -> int:
    if value == "auto":
        return max(1, (os.cpu_count() or 2) - 1)
    return int(value or 0)


def _background_threads(value) -> int:
    return _max_threads(value if value not in (None, 0) else "auto")


def default_path() -> Path:
    if os.environ.get("RUMMAGE_CONFIG"):
        return Path(os.environ["RUMMAGE_CONFIG"]).expanduser()
    return _base("XDG_CONFIG_HOME", "APPDATA", ".config") / "rummage" / "config.toml"


def load(path: Path | None = None) -> Config:
    path = path or default_path()
    data: dict = {}
    if path.exists():
        with open(path, "rb") as f:
            data = tomllib.load(f)
    default_data = _base("XDG_DATA_HOME", "LOCALAPPDATA", ".local/share") / "rummage"
    data_dir = Path(os.path.expanduser(os.environ.get("RUMMAGE_DATA_DIR") or data.get("data_dir") or default_data))
    runtime = data.get("runtime", {})
    return Config(
        path=path,
        data_dir=data_dir,
        threads=int(runtime.get("threads", 2)),
        max_threads=_max_threads(runtime.get("max_threads", 0)),
        background_threads=_background_threads(runtime.get("background_threads")),
        nice=int(runtime.get("nice", 10)),
        llama_server=os.environ.get("RUMMAGE_LLAMA_SERVER") or runtime.get("llama_server"),
        embedder_url=(data.get("embedder") or {}).get("url"),
        ocr_url=(data.get("ocr") or {}).get("url"),
        daemon_idle_minutes=float((data.get("daemon") or {}).get("idle_minutes", 20)),
        model=(data.get("embedder") or {}).get("model") or DEFAULT_MODEL,
        models=dict(data.get("models", {})),
        sources=dict(data.get("sources", {})),
        scopes=dict(data.get("scopes", {})),
        default_scope=str(data.get("default_scope", "all")),
        project_scopes=data.get("project_scopes", True) is not False,
        aliases=dict(data.get("aliases", {})),
    )


def masks_secrets(cfg: Config, source: str) -> bool:
    return (cfg.sources.get(source) or {}).get("mask_secrets", True) is not False


def enabled(cfg: Config) -> list[str]:
    return [name for name, spec in cfg.sources.items() if spec.get("enabled", True) is not False]


def set_enabled(path: Path, name: str, spec: dict, on: bool) -> None:
    import re

    text = path.read_text(encoding="utf-8") if path.exists() else ""
    header = re.compile(rf"^\[sources\.(?:{re.escape(name)}|\"{re.escape(name)}\")\]\s*$", re.M)
    found = header.search(text)
    line = f"enabled = {'true' if on else 'false'}"
    if not found:
        body = "".join(f"{k} = {_toml(v)}\n" for k, v in spec.items())
        text = text.rstrip("\n") + ("\n\n" if text.strip() else "") + f"[sources.{name}]\n{body}{line}\n"
    else:
        nxt = re.compile(r"^\[", re.M).search(text, found.end())
        end = nxt.start() if nxt else len(text)
        section = text[found.end():end]
        flag = re.compile(r"^enabled\s*=.*$", re.M)
        if flag.search(section):
            section = flag.sub(line, section, count=1)
        else:
            section = "\n" + line + section if not section.startswith("\n") else "\n" + line + section
        text = text[:found.end()] + section + text[end:]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def set_model(path: Path, name: str) -> None:
    import re

    text = path.read_text(encoding="utf-8") if path.exists() else ""
    line = f"model = {_toml(name)}"
    found = re.compile(r"^\[embedder\]\s*$", re.M).search(text)
    if not found:
        text = text.rstrip("\n") + ("\n\n" if text.strip() else "") + f"[embedder]\n{line}\n"
    else:
        nxt = re.compile(r"^\[", re.M).search(text, found.end())
        end = nxt.start() if nxt else len(text)
        section = text[found.end():end]
        setting = re.compile(r"^model\s*=.*$", re.M)
        section = setting.sub(line, section, count=1) if setting.search(section) else "\n" + line + section
        text = text[:found.end()] + section + text[end:]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _toml(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, list):
        return "[" + ", ".join(_toml(v) for v in value) + "]"
    return "'" + str(value) + "'" if "'" not in str(value) else '"' + str(value).replace('"', '\\"') + '"'
