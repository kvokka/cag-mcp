---
name: init
description: Create a .cag-mcp.toml for this project so cag-mcp can answer questions about its documentation. Use when a cag-mcp tool says the project is not configured, or when the user asks to set up cag-mcp.
---

# Set up cag-mcp for this project

cag-mcp sends the whole selected doc set to a cheap large-window model once, keeps it in the provider's prompt
cache, and answers every question against that cached copy. This skill writes the project file that selects
the docs.

## Steps

1. Look at the repository: `git ls-files` (or the file tree outside git). Find where the documentation lives:
   `README.md`, `docs/`, `*.md` next to code, ADRs, design notes, API references.
2. Propose glob masks to the user. Masks match paths relative to the project root; `**` crosses directories,
   `*` and `?` do not. Leave out generated files, changelogs that only repeat git history, vendored docs and
   anything that is not prose the user would want answered from.
3. Estimate the size before writing anything: count the bytes of the selected files and divide by 4 (about 4
   bytes per token for English prose; cag-mcp replaces this ratio by the real one after its first request).
   For example:

   ```sh
   git ls-files -z -- '*.md' 'docs/**' | xargs -0 cat | wc -c
   ```

4. Explain the limits to the user with that estimate:
   - `max_input_tokens` (default 900,000): a larger corpus is refused; split it into several corpora.
   - `long_prompt_tokens` (default 272,000): a larger corpus only triggers a warning in `status`.
   - The overlay: edits to the docs after a snapshot are sent as a diff on top of the cached copy. When the
     diff grows past `overlay.max_percent` (default 10% of the snapshot) or `overlay.max_tokens` (default off),
     the next question rebuilds the snapshot and pays one cache write.
5. Write `.cag-mcp.toml` at the project root. The conventional corpus name is `default`:

   ```toml
   [corpus.default]
   include = ["README.md", "docs/**/*.md"]
   exclude = ["docs/generated/**"]
   ```

   Never put `provider`, `api_key` or `url` in this file: cag-mcp refuses them there, because a cloned
   repository must not be able to redirect the docs and the key. They belong in
   `~/.config/cag-mcp/config.toml` or in environment variables (`CAG_MCP_API_KEY` or `OPENAI_API_KEY`).
6. Call the cag-mcp `status` tool and show the user the file count, the token estimate and any skipped files
   or warnings. Suggest committing `.cag-mcp.toml` so every clone and worktree shares it.
