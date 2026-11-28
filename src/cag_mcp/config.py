"""Configuration: built-in defaults < user file < project file < CAG_MCP_* environment variables."""

from __future__ import annotations

import copy
import os
import re
import subprocess
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROJECT_FILE = ".cag-mcp.toml"
CREDENTIAL_KEYS = ("provider", "api_key", "url")
PROVIDERS = ("openai", "fake")  # "fake" is the offline test provider, see provider.FakeClient
CACHE_TTLS = ("30m", "12h")
CORPUS_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")  # a single path component under state_dir

DEFAULTS: dict[str, Any] = {
    "provider": "openai",
    "api_key": None,
    "url": "https://api.openai.com/v1",
    "model": "gpt-6-luna",
    "cache_ttl": "12h",
    "cache_read_extends_ttl": False,
    "reasoning_effort": None,  # None: the lowest effort provider.py knows for the model
    "respect_gitignore": True,
    "max_input_tokens": 900_000,
    "long_prompt_tokens": 272_000,
    "state_dir": None,  # None: $XDG_CACHE_HOME/cag-mcp or ~/.cache/cag-mcp
    "overlay": {"enabled": True, "max_percent": 10, "max_tokens": 0, "whole_file_percent": 50},
}

# Types of the scalar settings whose default is None.
_NONE_DEFAULT_TYPES = {"api_key": str, "reasoning_effort": str, "state_dir": str}


class ConfigError(Exception):
    pass


@dataclass(frozen=True)
class Settings:
    """The resolved settings of one corpus."""

    name: str
    include: tuple[str, ...]
    exclude: tuple[str, ...]
    provider: str
    api_key: str | None
    url: str
    model: str
    cache_ttl: str
    cache_read_extends_ttl: bool
    reasoning_effort: str | None
    respect_gitignore: bool
    max_input_tokens: int
    long_prompt_tokens: int
    state_dir: Path
    overlay_enabled: bool
    overlay_max_percent: int
    overlay_max_tokens: int
    overlay_whole_file_percent: int
    prices: dict[str, dict[str, float]] = field(default_factory=dict)


@dataclass(frozen=True)
class Config:
    project_root: Path
    project_file: Path
    corpora: dict[str, Settings]


def scalar_keys() -> list[str]:
    """Dotted names of every scalar setting, e.g. `overlay.max_percent`."""
    keys = []
    for key, value in DEFAULTS.items():
        if isinstance(value, dict):
            keys += [f"{key}.{sub}" for sub in value]
        else:
            keys.append(key)
    return keys


def env_name(dotted: str) -> str:
    return "CAG_MCP_" + dotted.replace(".", "_").upper()


def find_project_root(env: dict[str, str] | None = None, cwd: Path | None = None) -> Path:
    """`CLAUDE_PROJECT_DIR`, else the working directory, raised to the git top level when inside a repository."""
    env = os.environ if env is None else env
    start = Path(env.get("CLAUDE_PROJECT_DIR") or cwd or Path.cwd()).resolve()
    top = git(start, "rev-parse", "--show-toplevel")
    return Path(top).resolve() if top else start


def git(cwd: Path, *args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=False)
    except (FileNotFoundError, NotADirectoryError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def user_config_path(env: dict[str, str]) -> Path:
    base = env.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "cag-mcp" / "config.toml"


def default_state_dir(env: dict[str, str]) -> Path:
    base = env.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "cag-mcp"


def _read_toml(path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as f:
            return tomllib.load(f)
    except FileNotFoundError:
        return {}
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path}: invalid TOML: {e}") from None


def _merge(base: dict[str, Any], top: dict[str, Any], where: str) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in top.items():
        if key not in DEFAULTS:
            raise ConfigError(f"{where}: unknown key `{key}`")
        if isinstance(DEFAULTS[key], dict):
            if not isinstance(value, dict):
                raise ConfigError(f"{where}: `{key}` must be a table")
            for sub, subvalue in value.items():
                if sub not in DEFAULTS[key]:
                    raise ConfigError(f"{where}: unknown key `{key}.{sub}`")
                out[key][sub] = subvalue
        else:
            out[key] = value
    return out


def _check_type(dotted: str, value: Any, where: str) -> Any:
    head, _, sub = dotted.partition(".")
    default = DEFAULTS[head][sub] if sub else DEFAULTS[head]
    expected = type(default) if default is not None else _NONE_DEFAULT_TYPES[dotted]
    if value is None and default is None:
        return None
    if expected is int and (isinstance(value, bool) or not isinstance(value, int)):
        raise ConfigError(f"{where}: `{dotted}` must be an integer")
    if expected is not int and not isinstance(value, expected):
        raise ConfigError(f"{where}: `{dotted}` must be a {expected.__name__}")
    return value


def _parse_env(dotted: str, raw: str) -> Any:
    head, _, sub = dotted.partition(".")
    default = DEFAULTS[head][sub] if sub else DEFAULTS[head]
    name = env_name(dotted)
    if isinstance(default, bool):
        if raw.lower() in ("1", "true", "yes", "on"):
            return True
        if raw.lower() in ("0", "false", "no", "off"):
            return False
        raise ConfigError(f"{name}: expected true or false")
    if isinstance(default, int):
        try:
            return int(raw)
        except ValueError:
            raise ConfigError(f"{name}: expected an integer") from None
    return raw


def _split_tables(data: dict[str, Any], where: str) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    data = dict(data)
    corpus = data.pop("corpus", {})
    prices = data.pop("prices", {})
    if not isinstance(corpus, dict) or not isinstance(prices, dict):
        raise ConfigError(f"{where}: `corpus` and `prices` must be tables")
    return data, corpus, prices


def _check_prices(prices: dict[str, Any], where: str) -> dict[str, dict[str, float]]:
    out = {}
    for model, table in prices.items():
        if not isinstance(table, dict):
            raise ConfigError(f"{where}: `prices.{model}` must be a table")
        for key, value in table.items():
            if key not in ("input", "cached_input", "output"):
                raise ConfigError(f"{where}: unknown key `prices.{model}.{key}`")
            if isinstance(value, bool) or not isinstance(value, int | float) or value < 0:
                raise ConfigError(f"{where}: `prices.{model}.{key}` must be a non-negative number")
        out[model] = {k: float(v) for k, v in table.items()}
    return out


def _merge_prices(base: dict[str, dict[str, float]], top: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    """Per model and per key, so a later file that sets only `output` keeps an earlier `input`."""
    out = {model: dict(table) for model, table in base.items()}
    for model, table in top.items():
        out[model] = out.get(model, {}) | table
    return out


def load_config(project_root: Path, env: dict[str, str] | None = None) -> Config | None:
    """Resolve every corpus of the project. None when the project has no project file."""
    env = dict(os.environ if env is None else env)
    project_file = project_root / PROJECT_FILE
    if not project_file.is_file():
        return None

    user_path = user_config_path(env)
    user, user_corpus, user_prices = _split_tables(_read_toml(user_path), str(user_path))
    if user_corpus:
        raise ConfigError(f"{user_path}: `corpus` tables belong in the project file {PROJECT_FILE}")
    project, corpora, project_prices = _split_tables(_read_toml(project_file), PROJECT_FILE)

    # Trust rule: a cloned repository must not redirect the docs and the key to its own endpoint.
    for key in CREDENTIAL_KEYS:
        if key in project:
            raise ConfigError(
                f"{PROJECT_FILE} sets `{key}`: provider, api_key and url are read only from "
                f"{user_path} and the environment"
            )
    if not corpora:
        raise ConfigError(f'{PROJECT_FILE}: define at least one corpus, e.g. [corpus.default] include = ["**/*.md"]')

    base = _merge(DEFAULTS, user, str(user_path))
    base = _merge(base, project, PROJECT_FILE)
    prices = _merge_prices(_check_prices(user_prices, str(user_path)), _check_prices(project_prices, PROJECT_FILE))

    resolved = {}
    for name, table in corpora.items():
        where = f"{PROJECT_FILE} [corpus.{name}]"
        if not isinstance(table, dict):
            raise ConfigError(f"{where}: must be a table")
        if not CORPUS_NAME.fullmatch(name):
            raise ConfigError(f"{PROJECT_FILE}: corpus name `{name}` must match {CORPUS_NAME.pattern}")
        table = dict(table)
        corpus_prices = table.pop("prices", {})
        if not isinstance(corpus_prices, dict):
            raise ConfigError(f"{where}: `prices` must be a table")
        include = table.pop("include", None)
        exclude = table.pop("exclude", [])
        for key in CREDENTIAL_KEYS:
            if key in table:
                raise ConfigError(f"{where} sets `{key}`: a corpus may override only non-credential keys")
        for label, masks in (("include", include), ("exclude", exclude)):
            if not isinstance(masks, list) or not all(isinstance(m, str) and m for m in masks):
                raise ConfigError(f"{where}: `{label}` must be a list of glob masks")
        if not include:
            raise ConfigError(f"{where}: `include` is required")
        merged = _merge(base, table, where)
        corpus_prices = _merge_prices(prices, _check_prices(corpus_prices, where))
        resolved[name] = _settings(name, include, exclude, merged, env, corpus_prices, where)
    return Config(project_root=project_root, project_file=project_file, corpora=resolved)


def _settings(
    name: str,
    include: list[str],
    exclude: list[str],
    merged: dict[str, Any],
    env: dict[str, str],
    prices: dict[str, dict[str, float]],
    where: str,
) -> Settings:
    flat: dict[str, Any] = {}
    for dotted in scalar_keys():
        head, _, sub = dotted.partition(".")
        value = merged[head][sub] if sub else merged[head]
        flat[dotted] = _check_type(dotted, value, where)
        if env.get(env_name(dotted)):
            flat[dotted] = _parse_env(dotted, env[env_name(dotted)])
    # CAG_MCP_API_KEY > user file > OPENAI_API_KEY
    flat["api_key"] = flat["api_key"] or env.get("OPENAI_API_KEY") or None

    if flat["provider"] not in PROVIDERS:
        raise ConfigError(f"provider `{flat['provider']}` is not supported; only `openai` is implemented")
    if flat["cache_ttl"] not in CACHE_TTLS:
        raise ConfigError(f"cache_ttl must be one of {', '.join(CACHE_TTLS)}, not `{flat['cache_ttl']}`")
    for dotted in ("max_input_tokens", "long_prompt_tokens", "overlay.max_percent", "overlay.max_tokens"):
        if flat[dotted] < 0:
            raise ConfigError(f"`{dotted}` must not be negative")
    if not 0 <= flat["overlay.whole_file_percent"] <= 100:
        raise ConfigError("`overlay.whole_file_percent` must be between 0 and 100")

    state_dir = Path(flat["state_dir"]).expanduser() if flat["state_dir"] else default_state_dir(env)
    return Settings(
        name=name,
        include=tuple(include),
        exclude=tuple(exclude),
        provider=flat["provider"],
        api_key=flat["api_key"],
        url=flat["url"],
        model=flat["model"],
        cache_ttl=flat["cache_ttl"],
        cache_read_extends_ttl=flat["cache_read_extends_ttl"],
        reasoning_effort=flat["reasoning_effort"],
        respect_gitignore=flat["respect_gitignore"],
        max_input_tokens=flat["max_input_tokens"],
        long_prompt_tokens=flat["long_prompt_tokens"],
        state_dir=state_dir,
        overlay_enabled=flat["overlay.enabled"],
        overlay_max_percent=flat["overlay.max_percent"],
        overlay_max_tokens=flat["overlay.max_tokens"],
        overlay_whole_file_percent=flat["overlay.whole_file_percent"],
        prices=prices,
    )
