"""The stdio MCP server: tools `ask`, `status`, `rebuild`, and the skill files as resources."""

from __future__ import annotations

import os
from pathlib import Path

import anyio
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.mcpserver.resources import FileResource

from cag_mcp import __version__
from cag_mcp.config import find_project_root
from cag_mcp.engine import Engine, UserError
from cag_mcp.provider import redact

# shortcut: found relative to the source tree, which holds for `uv run` from the plugin root (editable install)
SKILLS_DIR = Path(__file__).resolve().parents[2] / "skills"

INSTRUCTIONS = (
    "cag-mcp answers questions about this project's documentation from a cached copy of the whole doc set. "
    "Call `ask` before searching the docs yourself; it replies briefly with file:line citations that the server "
    "has verified on disk; read those lines. Citations marked unverified need checking before you rely on them."
)


async def _run(engine: Engine, fn, *args) -> str:
    try:
        return await anyio.to_thread.run_sync(fn, *args)
    except Exception as e:  # every error becomes a readable tool error without the key
        message = str(e) if isinstance(e, UserError) else f"internal error: {type(e).__name__}: {e}"
        secrets = [os.environ.get("CAG_MCP_API_KEY"), os.environ.get("OPENAI_API_KEY"), *engine.secrets]
        raise ToolError(redact(message, *secrets)) from None


def build_server(engine: Engine | None = None) -> MCPServer:
    engine = engine or Engine(find_project_root())
    server = MCPServer("cag-mcp", version=__version__, instructions=INSTRUCTIONS)

    @server.tool()
    async def ask(question: str, corpus: str = "default") -> str:
        """Ask a question about the project's documentation.

        Returns a brief answer and citations as `path:start-end`; read the cited lines yourself. A citation the
        server could not find in the current file is marked unverified. Each question is independent.
        """
        return await _run(engine, engine.ask, question, corpus)

    @server.tool()
    async def status(corpus: str | None = None) -> str:
        """Show files, tokens, the snapshot in use, its predicted cache state, overlay size, usage and cost."""
        return await _run(engine, engine.status, corpus)

    @server.tool()
    async def rebuild(corpus: str = "default") -> str:
        """Build a new snapshot of the corpus from this checkout now."""
        return await _run(engine, engine.rebuild, corpus)

    # The installed `mcp` SDK has no Skills extension (SEP-2640); the skills are plugin skills. The same files are
    # also listed as plain resources so any MCP client can read them.
    for skill in sorted(SKILLS_DIR.glob("*/SKILL.md")) if SKILLS_DIR.is_dir() else []:
        server.add_resource(
            FileResource(
                uri=f"skill://{skill.parent.name}/SKILL.md",
                name=f"skill-{skill.parent.name}",
                mime_type="text/markdown",
                path=skill,
            )
        )

    return server


def main() -> None:
    build_server().run()


if __name__ == "__main__":
    main()
