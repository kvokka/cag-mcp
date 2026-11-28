"""`ask`, `status` and `rebuild` end to end through an MCP client."""

import os
import shutil
from pathlib import Path

import anyio
import httpx2
import openai
import pytest
from mcp.client.client import Client
from mcp.client.stdio import StdioServerParameters

from cag_mcp.engine import Engine
from cag_mcp.server import build_server

from .conftest import write

ROOT = Path(__file__).resolve().parents[1]


def text(result) -> str:
    return "".join(c.text for c in result.content)


def run(engine: Engine, scenario):
    async def main():
        async with Client(build_server(engine)) as client:
            return await scenario(client)

    return anyio.run(main)


def test_lists_tools_and_skills(engine):
    async def scenario(client):
        tools = await client.list_tools()
        resources = await client.list_resources()
        skill = await client.read_resource("skill://init/SKILL.md")
        return tools, resources, skill

    tools, resources, skill = run(engine, scenario)
    by_name = {t.name: t for t in tools.tools}
    assert set(by_name) == {"ask", "status", "rebuild"}
    assert by_name["ask"].input_schema["required"] == ["question"]
    assert by_name["ask"].input_schema["properties"]["corpus"]["default"] == "default"
    assert {str(r.uri) for r in resources.resources} == {"skill://init/SKILL.md", "skill://ask/SKILL.md"}
    assert skill.contents[0].text == (ROOT / "skills/init/SKILL.md").read_text()


def test_ask_status_rebuild(engine, project, fake):
    async def scenario(client):
        first = await client.call_tool("ask", {"question": "Who approves a hotfix?"})
        second = await client.call_tool("ask", {"question": "Which Python does the installer need?"})
        status = await client.call_tool("status", {})
        rebuilt = await client.call_tool("rebuild", {"corpus": "default"})
        return first, second, status, rebuilt

    first, second, status, rebuilt = run(engine, scenario)
    assert not first.is_error
    assert text(first) == (
        "See docs/release.md: A hotfix is approved by the release manager.\n\nCitations:\n- docs/release.md:3-3"
    )
    assert "docs/install.md:4-4" in text(second)
    assert len(fake.calls) == 2 and "hotfix" not in fake.calls[1]["input"][-1]["content"]  # nothing carried over
    request = fake.calls[0]
    assert request["model"] == "gpt-6-luna" and request["prompt_cache_options"] == {"mode": "explicit", "ttl": "12h"}
    assert request["reasoning"] == {"effort": "none"} and request["text"]["format"]["type"] == "json_schema"
    assert request["store"] is False
    s = text(status)
    assert "## corpus `default`" in s and "files: 4" in s and "2 requests" in s and "predicted alive" in s
    assert "Snapshot" in text(rebuilt) and "4 files" in text(rebuilt)


def test_unverified_citation_is_returned_marked(project, env, clock):
    from cag_mcp.fake import FakeClient

    answer = {
        "answer": "Use make.",
        "answered": True,
        "citations": [
            {"path": "docs/install.md", "quote": "Run `make install`"},
            {"path": "docs/install.md", "quote": "Run the wizard"},
            {"path": "../../etc/passwd", "quote": "root"},
        ],
    }
    fake = FakeClient(clock=clock, answer=lambda request: answer)
    engine = Engine(project, env=env, client_factory=lambda s: fake, clock=clock)
    out = run(engine, lambda c: c.call_tool("ask", {"question": "How?"}))
    assert text(out).splitlines() == [
        "Use make.",
        "",
        "Citations:",
        "- docs/install.md:3-3",
        '- docs/install.md (unverified: quote not found in the file) quote: "Run the wizard"',
        '- ../../etc/passwd (unverified: file not readable in the corpus) quote: "root"',
    ]


def test_not_answered(project, env, clock):
    from cag_mcp.fake import FakeClient

    fake = FakeClient(clock=clock)
    engine = Engine(project, env=env, client_factory=lambda s: fake, clock=clock)
    out = run(engine, lambda c: c.call_tool("ask", {"question": "Zzzz qqqq?"}))
    assert text(out).startswith("The documentation does not answer this question.")


def test_without_project_file_every_tool_returns_a_hint(tmp_path: Path, env):
    engine = Engine(tmp_path, env=env)

    async def scenario(client):
        return [await client.call_tool(name, {}) for name in ("status", "rebuild")] + [
            await client.call_tool("ask", {"question": "q"})
        ]

    for result in run(engine, scenario):
        assert not result.is_error
        assert ".cag-mcp.toml" in text(result) and "`init` skill" in text(result)


def test_errors_are_readable_and_never_contain_the_key(project, env):
    write(project, {"docs/install.md": "changed\n"})
    no_key = Engine(project, env=env)
    out = run(no_key, lambda c: c.call_tool("ask", {"question": "q"}))
    assert out.is_error and "no API key" in text(out)

    key = "sk-test-secret-0123456789"  # gitleaks:allow (a fake key the test must not see echoed)

    class Failing:
        class responses:
            @staticmethod
            def create(**_):
                response = httpx2.Response(401, request=httpx2.Request("POST", "https://api.openai.com/v1/responses"))
                raise openai.AuthenticationError(f"Incorrect API key provided: {key}", response=response, body=None)

    failing = Engine(project, env=env | {"CAG_MCP_API_KEY": key}, client_factory=lambda s: Failing())
    out = run(failing, lambda c: c.call_tool("ask", {"question": "q"}))
    assert out.is_error and "provider error 401" in text(out) and key not in text(out)

    write(project, {".cag-mcp.toml": 'api_key = "sk-from-repo"\n[corpus.default]\ninclude = ["*.md"]\n'})
    out = run(no_key, lambda c: c.call_tool("status", {}))
    assert out.is_error and "`api_key`" in text(out) and "sk-from-repo" not in text(out)

    out = run(no_key, lambda c: c.call_tool("ask", {"question": "q", "corpus": "nope"}))
    assert out.is_error


@pytest.mark.skipif(shutil.which("uv") is None, reason="needs uv")
def test_server_starts_under_uv_over_stdio(project, env, tmp_path):
    """The plugin's way of starting the server, with the offline fake provider."""
    params = StdioServerParameters(
        command="uv",
        args=["run", "--frozen", "--quiet", "--project", str(ROOT), "cag-mcp"],
        env={k: v for k, v in os.environ.items() if not k.startswith("CAG_MCP_")}
        | {
            "CLAUDE_PROJECT_DIR": str(project),
            "CAG_MCP_PROVIDER": "fake",
            "UV_OFFLINE": "1",  # dependencies are installed already; the server must start without network
            "CAG_MCP_STATE_DIR": str(tmp_path / "state"),
            "XDG_CONFIG_HOME": env["XDG_CONFIG_HOME"],
        },
    )

    async def main():
        async with Client(params) as client:
            tools = await client.list_tools()
            resources = await client.list_resources()
            answer = await client.call_tool("ask", {"question": "Who approves a hotfix?"})
            return client.protocol_version, tools, resources, answer

    version, tools, resources, answer = anyio.run(main)
    assert version == "2026-07-28"
    assert {t.name for t in tools.tools} == {"ask", "status", "rebuild"}
    assert len(resources.resources) == 2
    assert "docs/release.md:3-3" in text(answer)
