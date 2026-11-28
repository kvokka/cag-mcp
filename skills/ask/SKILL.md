---
name: ask
description: How to use the cag-mcp `ask` tool to answer questions from this project's documentation instead of searching files, and how to treat its citations.
---

# Asking cag-mcp

## When to ask instead of searching

- The question is about what the project's documentation says: behaviour, configuration, conventions,
  decisions, how-tos. One `ask` reads the whole doc set at once, so it finds answers that are worded
  differently from the question or spread over several files.
- Search files yourself instead when you need code rather than docs, an exact identifier, or every
  occurrence of a string.
- If a tool replies that the project is not configured, use the `init` skill.

## How to phrase a question

- Ask one self-contained question in plain words. Nothing from an earlier question is remembered, so repeat
  the context every time ("In the release process, who approves a hotfix?").
- Name the area if you know it; do not paste file contents into the question, the docs are already there.
- Use the `corpus` argument only when the project defines several corpora (`status` lists them).

## How to treat the answer

- The answer is brief on purpose. Read the cited lines (`path:start-end`) yourself before you act on them.
- A citation marked **unverified** means the server could not find the quoted text in the current file, or
  the file is not part of the corpus. Do not trust it: open the file, search for the quote, and use only what
  you can confirm.
- When the reply says the documentation does not answer the question, believe it and fall back to reading
  code or asking the user; do not ask the same question again in other words hoping for a different result.
- `status` shows whether the cache is predicted alive and what the questions have cost so far.
