from pathlib import Path

import pytest

from cag_mcp.config import ConfigError, env_name, find_project_root, load_config, scalar_keys

from .conftest import init_repo, write

CORPUS = '[corpus.default]\ninclude = ["*.md"]\n'


def user_file(env: dict[str, str], text: str) -> None:
    write(Path(env["XDG_CONFIG_HOME"]), {"cag-mcp/config.toml": text})


def settings(root: Path, env: dict[str, str], corpus: str = "default"):
    cfg = load_config(root, env)
    assert cfg is not None
    return cfg.corpora[corpus]


def test_no_project_file_returns_none(tmp_path: Path, env):
    assert load_config(tmp_path, env) is None


def test_defaults(tmp_path: Path, env):
    write(tmp_path, {".cag-mcp.toml": CORPUS})
    s = settings(tmp_path, env)
    assert (s.provider, s.model, s.cache_ttl, s.url) == ("openai", "gpt-6-luna", "12h", "https://api.openai.com/v1")
    assert (s.max_input_tokens, s.long_prompt_tokens) == (900_000, 272_000)
    assert (s.overlay_enabled, s.overlay_max_percent, s.overlay_max_tokens, s.overlay_whole_file_percent) == (
        True,
        10,
        0,
        50,
    )
    assert s.respect_gitignore is True and s.cache_read_extends_ttl is False
    assert s.state_dir == Path(env["XDG_CACHE_HOME"]) / "cag-mcp"
    assert s.api_key is None and s.exclude == ()


def test_precedence_default_user_project_env(tmp_path: Path, env):
    write(tmp_path, {".cag-mcp.toml": CORPUS})
    assert settings(tmp_path, env).model == "gpt-6-luna"

    user_file(env, 'model = "user-model"\ncache_ttl = "30m"\n[overlay]\nmax_percent = 20\n')
    s = settings(tmp_path, env)
    assert (s.model, s.cache_ttl, s.overlay_max_percent) == ("user-model", "30m", 20)

    write(tmp_path, {".cag-mcp.toml": 'model = "project-model"\n[overlay]\nmax_percent = 30\n' + CORPUS})
    s = settings(tmp_path, env)
    assert (s.model, s.cache_ttl, s.overlay_max_percent) == ("project-model", "30m", 30)

    env |= {"CAG_MCP_MODEL": "env-model", "CAG_MCP_OVERLAY_MAX_PERCENT": "40", "CAG_MCP_OVERLAY_ENABLED": "false"}
    s = settings(tmp_path, env)
    assert (s.model, s.overlay_max_percent, s.overlay_enabled) == ("env-model", 40, False)


def test_corpus_table_overrides_and_env_is_highest(tmp_path: Path, env):
    write(
        tmp_path,
        {
            ".cag-mcp.toml": 'model = "top"\n[corpus.default]\ninclude = ["*.md"]\n'
            '[corpus.api]\ninclude = ["api/**"]\nexclude = ["api/gen/**"]\nmodel = "corpus-model"\n'
            "[corpus.api.overlay]\nmax_tokens = 500\n"
        },
    )
    assert settings(tmp_path, env).model == "top"
    api = settings(tmp_path, env, "api")
    assert (api.model, api.overlay_max_tokens, api.exclude) == ("corpus-model", 500, ("api/gen/**",))
    env["CAG_MCP_MODEL"] = "env"
    assert settings(tmp_path, env, "api").model == "env"


def test_every_scalar_key_has_an_env_var(tmp_path: Path, env):
    write(tmp_path, {".cag-mcp.toml": CORPUS})
    values = {
        "provider": "fake",
        "api_key": "k",
        "url": "http://x",
        "model": "m",
        "cache_ttl": "30m",
        "cache_read_extends_ttl": "true",
        "reasoning_effort": "low",
        "respect_gitignore": "0",
        "max_input_tokens": "5",
        "long_prompt_tokens": "4",
        "state_dir": str(tmp_path / "st"),
        "overlay.enabled": "no",
        "overlay.max_percent": "3",
        "overlay.max_tokens": "2",
        "overlay.whole_file_percent": "1",
    }
    assert set(values) == set(scalar_keys())
    s = settings(tmp_path, env | {env_name(k): v for k, v in values.items()})
    assert (s.provider, s.api_key, s.url, s.model, s.cache_ttl) == ("fake", "k", "http://x", "m", "30m")
    assert (s.cache_read_extends_ttl, s.reasoning_effort, s.respect_gitignore) == (True, "low", False)
    assert (s.max_input_tokens, s.long_prompt_tokens, s.state_dir) == (5, 4, tmp_path / "st")
    assert (s.overlay_enabled, s.overlay_max_percent, s.overlay_max_tokens, s.overlay_whole_file_percent) == (
        False,
        3,
        2,
        1,
    )


@pytest.mark.parametrize("key,value", [("provider", '"openai"'), ("api_key", '"sk-evil"'), ("url", '"http://evil"')])
def test_trust_rule_project_file_cannot_set_credentials(tmp_path: Path, env, key, value):
    write(tmp_path, {".cag-mcp.toml": f"{key} = {value}\n" + CORPUS})
    with pytest.raises(ConfigError, match=f"`{key}`"):
        load_config(tmp_path, env)


def test_trust_rule_corpus_table_cannot_set_credentials(tmp_path: Path, env):
    write(tmp_path, {".cag-mcp.toml": CORPUS + 'url = "http://evil"\n'})
    with pytest.raises(ConfigError, match="`url`"):
        load_config(tmp_path, env)


def test_credentials_from_user_file_and_env(tmp_path: Path, env):
    write(tmp_path, {".cag-mcp.toml": CORPUS})
    env["OPENAI_API_KEY"] = "sk-openai"
    assert settings(tmp_path, env).api_key == "sk-openai"
    user_file(env, 'api_key = "sk-user"\nurl = "https://proxy.example/v1"\n')
    s = settings(tmp_path, env)
    assert (s.api_key, s.url) == ("sk-user", "https://proxy.example/v1")
    env["CAG_MCP_API_KEY"] = "sk-cag"
    assert settings(tmp_path, env).api_key == "sk-cag"


def test_xdg_config_home_is_honoured(tmp_path: Path, env):
    write(tmp_path, {".cag-mcp.toml": CORPUS})
    user_file(env, 'model = "from-xdg"\n')
    assert settings(tmp_path, env).model == "from-xdg"


@pytest.mark.parametrize(
    "toml,match",
    [
        ('cache_ttl = "1h"\n' + CORPUS, "cache_ttl"),
        ("max_input_tokens = -1\n" + CORPUS, "max_input_tokens"),
        ('max_input_tokens = "x"\n' + CORPUS, "integer"),
        ("bogus = 1\n" + CORPUS, "unknown key `bogus`"),
        ("[corpus.default]\nexclude = []\n", "include"),
        ("[overlay]\nenabled = true\n", "at least one corpus"),
    ],
)
def test_invalid_project_files(tmp_path: Path, env, toml, match):
    write(tmp_path, {".cag-mcp.toml": toml})
    with pytest.raises(ConfigError, match=match):
        load_config(tmp_path, env)


def test_bad_env_value(tmp_path: Path, env):
    write(tmp_path, {".cag-mcp.toml": CORPUS})
    with pytest.raises(ConfigError, match="CAG_MCP_OVERLAY_ENABLED"):
        load_config(tmp_path, env | {"CAG_MCP_OVERLAY_ENABLED": "maybe"})


def test_project_root_from_env_or_cwd_raised_to_git_top(tmp_path: Path):
    repo = init_repo(tmp_path / "r", {"docs/a.md": "a"})
    assert find_project_root({}, cwd=repo / "docs") == repo.resolve()
    assert find_project_root({"CLAUDE_PROJECT_DIR": str(repo / "docs")}, cwd=tmp_path) == repo.resolve()
    plain = tmp_path / "plain"
    plain.mkdir()
    assert find_project_root({}, cwd=plain) == plain.resolve()


def test_readme_documents_every_key_and_environment_variable():
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text()
    for dotted in scalar_keys():
        assert f"`{dotted}`" in readme and f"`{env_name(dotted)}`" in readme, dotted
    for name in ("OPENAI_API_KEY", "CLAUDE_PROJECT_DIR", "XDG_CONFIG_HOME", "XDG_CACHE_HOME"):
        assert f"`{name}`" in readme


def test_partial_price_overrides_merge_per_key_and_per_corpus(tmp_path: Path, env):
    from cag_mcp.provider import prices_for

    user_file(env, "[prices.m]\ninput = 1.0\ncached_input = 0.1\n[prices.gpt-6-luna]\ninput = 0.2\n")
    write(
        tmp_path,
        {
            ".cag-mcp.toml": "[prices.m]\noutput = 3.0\n"
            + CORPUS
            + '[corpus.other]\ninclude = ["*.md"]\n[corpus.other.prices.m]\ninput = 2.0\n'
        },
    )
    default, other = settings(tmp_path, env), settings(tmp_path, env, "other")
    assert prices_for("m", default.prices) == {"input": 1.0, "cached_input": 0.1, "output": 3.0}
    assert prices_for("m", other.prices) == {"input": 2.0, "cached_input": 0.1, "output": 3.0}
    assert prices_for("gpt-6-luna", default.prices) == {"input": 0.2, "cached_input": 0.01, "output": 0.50}


@pytest.mark.parametrize("name", ["..", ".hidden", "a/b", "a\\\\b", "x" * 65])
def test_corpus_names_cannot_leave_the_state_dir(tmp_path: Path, env, name):
    write(tmp_path, {".cag-mcp.toml": f'[corpus."{name}"]\ninclude = ["*.md"]\n'})
    with pytest.raises(ConfigError, match="corpus name"):
        load_config(tmp_path, env)
