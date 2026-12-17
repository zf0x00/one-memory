<p align="center">
  <img src="assets/icon.png" alt="OneMemory" width="112" />
</p>

# OneMemory (`one-memory`)

**One shared, local persistent memory across every AI coding harness** — connecting **Google Antigravity** (IDE, 2.0, `agy` CLI), **Claude Code** (`claude` CLI & Desktop), **OpenAI / ChatGPT Codex** (`codex` CLI & App), **Cursor**, **OpenCode**, **Gemini CLI**, **Claude Desktop**, **Windsurf**, and any stdio MCP client. Built on **SQLite FTS5**, **`alibaba/zvec` (`0.8.1`)**, and local **`fastembed` MTEB ONNX embeddings** with **zero Ollama or external daemon dependencies**.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![Homebrew: zf0x00/tap](https://img.shields.io/badge/homebrew-zf0x00%2Ftap-blue?logo=homebrew&logoColor=white)](https://github.com/zf0x00/homebrew-tap)

**Install on macOS with Homebrew:**

```bash
brew install zf0x00/tap/one-memory && one-memory install
```

Then restart your harnesses. Other install options are in [Quick Start](#quick-start-1-command-setup).

---

## Why This Exists

Out of the box, opening a new chat — or switching between **Antigravity**, **Claude Code**, **ChatGPT Codex**, **Cursor**, or **OpenCode** on the same repository — starts with isolated memory. Decisions, conventions, and bug root causes made in one tool stay trapped there.

**OneMemory** gives all of your coding harnesses **one shared local brain** (`~/.gemini/memory/memory.sqlite` + `zvec_index` + warm `recall.sock`):
- **Cross-harness continuity:** Save a decision in Claude Code or Codex, and Antigravity recalls it automatically on the next prompt (and vice versa).
- **Git worktree alignment:** Automatically resolves `.git` pointer files (`gitdir:` + `commondir`) back to the main repository root so `.claude/worktrees/*` and Codex threads share memory with your main checkout.
- **Harness attribution:** Every saved memory and indexed session records its `source_app` (`antigravity`, `claude-code`, `codex`, `cursor`, `opencode`, `gemini-cli`, etc.).
- **Zero-dependency fallback:** Degrades cleanly to zero-dependency Python stdlib SQLite FTS5 if vector packages aren't installed.

---

## Homebrew install in v0.7.1

OneMemory now installs with one command: `brew install zf0x00/tap/one-memory && one-memory install`. See [Quick Start](#quick-start-1-command-setup).

## Ranking, faster vector search and a calibrated prompt hook in v0.7.0

- **Ranking by match quality.** Memories are ranked by how well they match: the share of query words found, BM25 relative to the best keyword hit, and semantic similarity. Matching filenames count as match evidence. Explicit feedback, source, category, project and freshness then act as tie-breakers, together worth at most 0.05 on a 0–1 relevance scale. They order memories that match about equally well and never outrank a clearly better match.
- **Matches by meaning alone.** Semantic search also ranks memories apart from conversation history, so a memory that matches only in meaning stays a candidate when past chats fill the top results. Prompt hooks skip that step: they inject a memory found by meaning only if it also beats those chats.
- **Faster vector search.** Writers merge the `zvec` index's segment files about every 32 writes. On a long-used index, a search through the warm server takes tens of milliseconds instead of about 0.95 s, so the prompt hook gets hybrid results before its 0.35 s wait runs out.
- **Calibrated prompt hook.** A memory that matches only some of the prompt's words is injected only with one more sign: similarity to the prompt of at least 0.62, a rank score of at least 0.50 or a BM25 of at least 6. Notes extracted automatically from chats need every word to match, or vector evidence.

### Results: 0.6.0 → 0.7.0

| Test | 0.6.0 | 0.7.0 |
|---|---:|---:|
| Ranking tests with the right memory first (`intelligence.py`, 120 checks) | 84 | **120** |
| Warm-server search on 16 real prompts, median | ~950 ms | **38–60 ms** |
| Real prompts answered within the prompt hook's 0.35 s wait | 0 / 16 | **16 / 16** |
| Prompt hook: share of injected memories that were useful | 21% | **51%** |
| Prompt hook: share of useful memories that were injected | 39% | **58%** |
| Hybrid suite, right memory first (12 queries) | 11 / 12 | 11 / 12 |
| Memories returned from another project | 0 | 0 |
| `recall_reliability.py` checks | all pass | all pass |

For example, a search for `atlas release channel` now returns the fact `atlas release channel = Z13` first. 0.6.0 ranked a long decision about documenting release-channel changes above it.

Where the numbers come from:
- **Synthetic suites:** both versions ran the 0.7.0 benchmark scripts on the same Mac.
- **0.7.0 search times:** six passes over the live database.
- **~950 ms:** measured on a copy of that database taken before its index was merged.
- **Hook percentages:** from 45 held-out real prompts labelled by one Claude subagent. Treat them as indicative.

The [0.7.0 benchmark](benchmarks/V0.7.md) has the method and per-case tables.

Restart open sessions after upgrading so the warm server runs 0.7.0. Until then `memory_health` reports a version mismatch.

## Intelligent memory management in v0.6.0

Search uses source, category, matching filenames, project, freshness and explicit feedback alongside keyword and semantic retrieval. A view or search does not count as a vote. Prompt hooks prioritize one fact and one relevant passage before filling remaining space within the character budget. Temporary phrases such as `for this chat only` are excluded from automatic facts. Historical conversations remain searchable.

| MCP tool | How to use it |
|---|---|
| `memory_explain` | Supply `query` and `memory_id` to replay a top-15 search and inspect score contributions. The rank can change with search scope, limit and index updates. |
| `memory_feedback` | Set `value` to `useful`, `irrelevant`, `incorrect` or `clear` for a `memory_id`. The latest vote replaces the previous one. Incorrect facts disappear from ordinary fact recall until cleared. |
| `memory_history` | Supply a `memory_id` to trace replacements and distinct app, conversation and source combinations. Upgrades can backfill only the source retained by the previous version. |
| `memory_conflicts` | Review possible conflicts such as two values for the same setting or opposing rules. Confirm a replacement with `memory_save` and `replaces_id`. |
| `memory_consolidate` | Preview automatically grouped prose and verification commands. Use `action=separate` with a `memory_id` to opt it out, or `action=group` to restore grouping. Preview with an ID can suggest semantic neighbors for manual review. |
| `memory_health` | Inspect SQLite, vector backlog and warm server version. Set `verify_vectors=true` for a full ID check. |

Review tools default to the current project. Pass `workspace_path` for a different project or `scope=global` for global facts. Grouping happens at read time and preserves source rows. Semantic similarity alone never merges records. Conflict detection uses limited text patterns and can miss paraphrases or flag legitimate differences.

Reload long-running MCP clients after upgrading. Running v0.6 clients retry socket ownership with backoff if the listener exits. The owner checks its listener and rebinds after a lost socket or three failed probes. Keyword fallback still works without an MCP client. Set `ONE_MEMORY_AUDIT_SECONDS=3600` for hourly background vector verification while a v0.6 server owns the socket. This optional audit records counts for `doctor` and leaves repairs manual.

See the [Claude Code and local benchmark comparison](benchmarks/V0.6.md).

## Repair missing vectors in v0.5.0

If `doctor --verify-vectors` reports missing entries even when the pending queue is empty, preview the affected counts and then repair the index from SQLite.

```bash
.venv/bin/one-memory sync-vectors --repair-missing --dry-run
.venv/bin/one-memory sync-vectors --repair-missing
```

Use `--workspace /absolute/project/path` on both commands to include only that project and shared global facts. The preview checks IDs without embedding text or changing sync flags. Repair requires an existing compatible index. It checks presence only and cannot detect outdated embedding values.

Repair queues each affected source row once, then runs the usual sync, including previously pending work. A missing chunk causes the entire turn to be embedded again. The JSON output shows missing document counts before and after, newly queued rows, and total vectors written. Repair exits with a nonzero status if any expected IDs are still missing. The default limit is 500 pending turns per run. Repeat the command to resume or add `--max-turns 0` to finish the whole queue.

## Project handovers in v0.4.0

From a project directory, run `one-memory handover` for recent progress, unfinished tasks and active decisions. Use `one-memory task` to list task IDs, `one-memory task --id TASK_ID --status completed` to close a task, and `one-memory decisions --memory-id MEMORY_ID` to trace revisions. All three accept `--workspace`.

## Recall and recovery in v0.3.0

OneMemory now filters by project before limiting keyword results. A busy project can no longer push a different project's keyword hits out of the candidate list. Hooks track the facts they actually show and reset that history when a chat is cleared or compacted. Keyword matches remain available if semantic search goes offline.

Automatic extraction skips common examples, quotes, benchmark tables and temporary instructions. Assistant suggestions alone no longer establish user preferences. Existing example-like automatic facts and duplicate verification commands are hidden from normal recall. The underlying rows and conversation history remain intact. Explicit saves take precedence. These filters use text patterns and can miss ambiguous examples.

Run these commands from the OneMemory checkout.

```bash
.venv/bin/one-memory --version
.venv/bin/one-memory doctor --verify-vectors
.venv/bin/one-memory sync-vectors --max-turns 500
```

- `doctor` checks SQLite, reports filtered rows and pending vector work, and probes the shared recall socket without searching your chats. A responding server with a null version predates version reporting. Reload long-running MCP clients after an upgrade. Hooks load the code on every invocation.
- `sync-vectors` retries unfinished writes from SQLite. It processes pending facts and summaries first, then examines up to 500 pending turns by default. Use `--workspace /absolute/project/path` for one project or `--max-turns 0` for the entire queue. Short messages and tool-only summaries stay searchable by keyword. Completed batches survive an interruption.
- A zero backlog means no eligible rows are waiting according to SQLite. Use `doctor --verify-vectors` for a slower check of every expected document ID against the live index. It reports missing IDs and exits with a nonzero status if any are absent. It does not recompute embedding values.

## Harness Support Matrix

| Harness | Auto-Installer | Lifecycle Hooks (Auto-Inject) | Background Transcript Auto-Ingest | Shared MCP Tools | Rules & Skill |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Google Antigravity** (IDE / 2.0 / `agy`) | `./scripts/install.sh` | `SessionStart`, `PreInvocation`, `Stop` | `transcript.jsonl` + artifacts | Yes (`stdio` + `recall.sock`) | `AGENTS.md` + `memory` |
| **Claude Code** (`claude` CLI / Desktop) | `./scripts/install.sh --claude` | `SessionStart`, `UserPromptSubmit`, `Stop` | `~/.claude/projects/*/*.jsonl` + `memory/*.md` | Yes (`stdio` + `recall.sock`) | `CLAUDE.md` + `one-memory` |
| **OpenAI / ChatGPT Codex** (`codex` CLI / App) | `./scripts/install.sh --codex` | `SessionStart`, `UserPromptSubmit`, `Stop` | `~/.codex/sessions/**/rollout-*.jsonl` | Yes (`stdio` + `recall.sock`) | `AGENTS.md` + `one-memory` |
| **Cursor** | Manual snippet below | `sessionStart`, `beforeSubmitPrompt`, `stop` | Via MCP `memory_save` | Yes (`~/.cursor/mcp.json`) | `~/.cursor/skills/one-memory` |
| **Gemini CLI** | Manual snippet below | `SessionStart`, `BeforeAgent`, `AfterAgent` | Via MCP `memory_save` | Yes (`~/.gemini/settings.json`) | `GEMINI.md` / skill |
| **OpenCode** | Manual snippet below | — | Via MCP `memory_save` | Yes (`~/.config/opencode/opencode.json`) | `~/.config/opencode/skills/one-memory` |
| **Claude Desktop / Windsurf / Cline / Roo / Zed** | Manual snippet below | — | Via MCP `memory_save` | Yes (any stdio `mcpServers` config) | Copy `AGENTS.md` rule |

---

## Quick Start (1-Command Setup)

### Homebrew (macOS)

```bash
brew install zf0x00/tap/one-memory && one-memory install
```

Homebrew installs the CLI with vector search included. `one-memory install` connects it to the Antigravity, Claude Code and Codex installs it finds. Then restart those harnesses. `brew upgrade one-memory` keeps the hooks working, because they point at Homebrew's stable `opt/` path. Before `brew uninstall one-memory`, run `one-memory uninstall --harness all`.

With a Homebrew install, run the commands in this README as `one-memory …` instead of `.venv/bin/one-memory …`.

### From source

```bash
git clone https://github.com/zf0x00/one-memory.git
cd one-memory
./scripts/install.sh
```

What `./scripts/install.sh` does:
1. Creates `.venv` (prefers `uv venv --python 3.12`, falls back to `python3 -m venv` + `pip`) and installs `one-memory[vector,dev]` (pass `--no-vectors` for FTS5-only mode).
2. Auto-detects installed harnesses (**Antigravity**, **Claude Code**, **OpenAI Codex**), or targets specific ones via `--all`, `--antigravity`, `--claude`, `--codex`, or `--harness=<name>`.
3. Creates timestamped `.one-memory-bak-*` backups before safely merging hooks, MCP server config, shared policy rules, and skill symlinks (and cleans up any legacy `antigravity-memory` entries).
4. Validates the Antigravity plugin via `agy plugin validate` when `agy` is installed.

### Backfill Past Conversations (Optional)

Import existing chat history across Antigravity (`~/.gemini/antigravity*`), Claude Code (`~/.claude/projects`), and OpenAI Codex (`~/.codex/sessions`):

```bash
.venv/bin/one-memory import   # Homebrew: one-memory import
```

Then **restart your harnesses once** so each tool loads the updated hooks and warm MCP server.

To cleanly reverse all changes made by the installer at any time:

```bash
.venv/bin/one-memory uninstall --harness all
```

---

## Connecting to Claude Code, Codex, and Other Harnesses

Replace `/ABS/PATH/TO/one-memory` below with the absolute path where you cloned this repository. For a Homebrew install, use `$(brew --prefix)/opt/one-memory/libexec` instead: `/opt/homebrew/opt/one-memory/libexec` on Apple Silicon, `/usr/local/opt/one-memory/libexec` on Intel. Write the full path, because config files don't expand `$(brew --prefix)`.

### 1. Claude Code (`claude` CLI & Desktop)

**Option A — Automated (recommended):**

```bash
./scripts/install.sh --claude
```

**Option B — Manual configuration:**

1. **Register the shared MCP server** (via `claude mcp add-json` or directly in `~/.claude.json`):

```bash
claude mcp add-json --scope user one-memory \
  '{"type":"stdio","command":"/bin/sh","args":["-c","exec \"/ABS/PATH/TO/one-memory/plugin/scripts/mcp-server.sh\""],"env":{"ONE_MEMORY_HARNESS":"claude-code"}}'
```

Or add under `"mcpServers"` in `~/.claude.json`:

```json
{
  "mcpServers": {
    "one-memory": {
      "type": "stdio",
      "command": "/bin/sh",
      "args": ["-c", "exec \"/ABS/PATH/TO/one-memory/plugin/scripts/mcp-server.sh\""],
      "env": {
        "ONE_MEMORY_HARNESS": "claude-code"
      }
    }
  }
}
```

2. **Add lifecycle hooks** in `~/.claude/settings.json` (merges cleanly alongside existing hooks) so Claude Code automatically injects `<ONE_MEMORY>` context on session start/prompt and indexes transcripts on `Stop`:

```json
{
  "hooks": {
    "SessionStart": [
      {
        "hooks": [
          {
            "type": "command",
            "command": "\"/ABS/PATH/TO/one-memory/plugin/scripts/hook.sh\" SessionStart claude",
            "timeout": 5
          }
        ]
      }
    ],
    "UserPromptSubmit": [
      {
        "hooks": [
          {
            "type": "command",
            "command": "\"/ABS/PATH/TO/one-memory/plugin/scripts/hook.sh\" UserPromptSubmit claude",
            "timeout": 5
          }
        ]
      }
    ],
    "Stop": [
      {
        "hooks": [
          {
            "type": "command",
            "command": "\"/ABS/PATH/TO/one-memory/plugin/scripts/hook.sh\" Stop claude",
            "timeout": 5
          }
        ]
      }
    ]
  }
}
```

3. **Link the skill & shared rules** (optional, handled automatically by Option A):

```bash
ln -sfn /ABS/PATH/TO/one-memory/plugin/skills/memory ~/.claude/skills/one-memory
```

Append the policy in [`plugin/rules/AGENTS.md`](plugin/rules/AGENTS.md) to `~/.claude/CLAUDE.md`, then verify inside Claude Code with `claude mcp list` or `/mcp`.

---

### 2. OpenAI / ChatGPT Codex (`codex` CLI & Desktop App)

**Option A — Automated (recommended):**

```bash
./scripts/install.sh --codex
```

**Option B — Manual configuration:**

1. **Register the MCP server** in `~/.codex/config.toml`:

```toml
[mcp_servers.one-memory]
command = "/bin/sh"
args = ["-c", "exec \"/ABS/PATH/TO/one-memory/plugin/scripts/mcp-server.sh\""]

[mcp_servers.one-memory.env]
ONE_MEMORY_HARNESS = "codex"
```

2. **Add lifecycle hooks** in `~/.codex/hooks.json`:

```json
{
  "hooks": {
    "SessionStart": [
      {
        "hooks": [
          {
            "type": "command",
            "command": "\"/ABS/PATH/TO/one-memory/plugin/scripts/hook.sh\" SessionStart codex",
            "timeout": 5
          }
        ]
      }
    ],
    "UserPromptSubmit": [
      {
        "hooks": [
          {
            "type": "command",
            "command": "\"/ABS/PATH/TO/one-memory/plugin/scripts/hook.sh\" UserPromptSubmit codex",
            "timeout": 5
          }
        ]
      }
    ],
    "Stop": [
      {
        "hooks": [
          {
            "type": "command",
            "command": "\"/ABS/PATH/TO/one-memory/plugin/scripts/hook.sh\" Stop codex",
            "timeout": 5
          }
        ]
      }
    ]
  }
}
```

3. **Link the skill & rules**: symlink `/ABS/PATH/TO/one-memory/plugin/skills/memory` to `~/.codex/skills/one-memory` and include [`plugin/rules/AGENTS.md`](plugin/rules/AGENTS.md) in `~/.codex/AGENTS.md`. Note that Codex's `Stop` handler automatically resolves rollouts from `~/.codex/state_5.sqlite` / `~/.codex/sessions` and skips Codex's mirrored `external_agent_session_imports.json` records to prevent duplicates.

---

### 3. Google Antigravity (IDE, 2.0, `agy` CLI)

```bash
./scripts/install.sh --antigravity
```

This symlinks [`plugin/`](plugin/) to `~/.gemini/config/plugins/one-memory`, wiring [`plugin/plugin.json`](plugin/plugin.json), [`plugin/hooks.json`](plugin/hooks.json), [`plugin/mcp_config.json`](plugin/mcp_config.json), [`plugin/rules/AGENTS.md`](plugin/rules/AGENTS.md), and [`plugin/skills/memory/SKILL.md`](plugin/skills/memory/SKILL.md) natively.

---

### 4. Cursor

1. **Add MCP** to `~/.cursor/mcp.json` (global) or `.cursor/mcp.json` (project):

```json
{
  "mcpServers": {
    "one-memory": {
      "command": "/bin/sh",
      "args": ["-c", "exec \"/ABS/PATH/TO/one-memory/plugin/scripts/mcp-server.sh\""],
      "env": {
        "ONE_MEMORY_HARNESS": "cursor"
      }
    }
  }
}
```

2. **(Optional) Add lifecycle hooks** to `~/.cursor/hooks.json` (`one-memory` natively outputs Cursor's `{"continue": true, "additional_context": "..."}` schema):

```json
{
  "version": 1,
  "hooks": {
    "sessionStart": [
      { "command": "\"/ABS/PATH/TO/one-memory/plugin/scripts/hook.sh\" sessionStart cursor" }
    ],
    "beforeSubmitPrompt": [
      { "command": "\"/ABS/PATH/TO/one-memory/plugin/scripts/hook.sh\" beforeSubmitPrompt cursor" }
    ],
    "stop": [
      { "command": "\"/ABS/PATH/TO/one-memory/plugin/scripts/hook.sh\" stop cursor" }
    ]
  }
}
```

3. **Link the skill**:

```bash
ln -sfn /ABS/PATH/TO/one-memory/plugin/skills/memory ~/.cursor/skills/one-memory
```

---

### 5. OpenCode

OpenCode uses `"mcp"` with `"type": "local"`, a unified `"command"` array, and `"environment"` (not `"mcpServers"` or `"env"`). Add to `~/.config/opencode/opencode.json` (or repo `opencode.json`):

```json
{
  "$schema": "https://opencode.ai/config.json",
  "mcp": {
    "one-memory": {
      "type": "local",
      "command": ["/bin/sh", "-c", "exec \"/ABS/PATH/TO/one-memory/plugin/scripts/mcp-server.sh\""],
      "environment": {
        "ONE_MEMORY_HARNESS": "opencode"
      },
      "enabled": true
    }
  }
}
```

Link the skill for OpenCode:

```bash
ln -sfn /ABS/PATH/TO/one-memory/plugin/skills/memory ~/.config/opencode/skills/one-memory
```

---

### 6. Gemini CLI

Add `mcpServers` and optional lifecycle hooks (`SessionStart`, `BeforeAgent`, `AfterAgent` — note Gemini CLI expects `timeout` in milliseconds) to `~/.gemini/settings.json`:

```json
{
  "mcpServers": {
    "one-memory": {
      "command": "/bin/sh",
      "args": ["-c", "exec \"/ABS/PATH/TO/one-memory/plugin/scripts/mcp-server.sh\""],
      "env": {
        "ONE_MEMORY_HARNESS": "gemini-cli"
      }
    }
  },
  "hooks": {
    "SessionStart": [
      {
        "matcher": "*",
        "hooks": [
          {
            "name": "one-memory-start",
            "type": "command",
            "command": "\"/ABS/PATH/TO/one-memory/plugin/scripts/hook.sh\" SessionStart gemini-cli",
            "timeout": 5000
          }
        ]
      }
    ],
    "BeforeAgent": [
      {
        "matcher": ".*",
        "hooks": [
          {
            "name": "one-memory-recall",
            "type": "command",
            "command": "\"/ABS/PATH/TO/one-memory/plugin/scripts/hook.sh\" BeforeAgent gemini-cli",
            "timeout": 5000
          }
        ]
      }
    ],
    "AfterAgent": [
      {
        "matcher": "*",
        "hooks": [
          {
            "name": "one-memory-stop",
            "type": "command",
            "command": "\"/ABS/PATH/TO/one-memory/plugin/scripts/hook.sh\" AfterAgent gemini-cli",
            "timeout": 5000
          }
        ]
      }
    ]
  }
}
```

---

### 7. Claude Desktop, Windsurf, Cline, Roo Code & Any MCP Client

Any client supporting standard stdio MCP servers can connect directly to `plugin/scripts/mcp-server.sh`. Set `ONE_MEMORY_HARNESS` to identify the client in saved memories (for example `claude-desktop`, `windsurf`, `cline`, `roo`, or `zed`), and pass `ONE_MEMORY_WORKSPACE_PATH` if the client spawns MCP servers outside your repo directory:

```json
{
  "mcpServers": {
    "one-memory": {
      "command": "/bin/sh",
      "args": ["-c", "exec \"/ABS/PATH/TO/one-memory/plugin/scripts/mcp-server.sh\""],
      "env": {
        "ONE_MEMORY_HARNESS": "windsurf"
      }
    }
  }
}
```

Common config file locations:
- **Claude Desktop (macOS):** `~/Library/Application Support/Claude/claude_desktop_config.json`
- **Windsurf:** `~/.codeium/windsurf/mcp_config.json`
- **Cline / Roo Code:** extension MCP settings (`cline_mcp_settings.json`)
- **Zed:** `"context_servers"` in `~/.config/zed/settings.json`

Tip: Paste [`plugin/rules/AGENTS.md`](plugin/rules/AGENTS.md) into the client's custom instructions / global rules so the agent automatically calls `memory_list` at conversation start and `memory_save` when decisions are made.

---

## Architecture

1. **Cross-Harness Lifecycle Hooks ([`src/one_memory/hooks.py`](src/one_memory/hooks.py))**
   - **`SessionStart` / `sessionStart`**: Refreshes recently modified or newly created workspace sessions across Antigravity, Claude Code, and Codex (including git worktrees), reads shared facts and recent sessions, and injects `<ONE_MEMORY>` in each harness's native schema (`injectSteps` for Antigravity, `hookSpecificOutput.additionalContext` for Claude Code / Codex / Gemini CLI, `additional_context` for Cursor).
   - **`PreInvocation` / `UserPromptSubmit` / `BeforeAgent` / `beforeSubmitPrompt`**: Runs once per unique user prompt (deduped across multi-step tool loops) and skips trivial confirmations (`"yes"`, `"continue"`, `"ok"`). Queries the shared warm `RecallSocketServer` (`AF_UNIX`) for hybrid semantic + BM25 recall without reloading ONNX weights.
   - **`Stop` / `SessionEnd` / `AfterAgent` / `stop`**: Spawns a detached background worker to incrementally parse Antigravity `transcript.jsonl`, Claude Code `~/.claude/projects/*/*.jsonl`, or Codex `~/.codex/sessions/**/rollout-*.jsonl`, extract durable decisions/conventions/bugfixes (plus pending plan/todo tasks), and sync `zvec` embeddings. Each write adds `zvec` segment files that every search must open, so about every 32 writes the writer merges them (about a second at 48k vectors). This keeps opening the index in the tens of milliseconds; an index that had collected 1,118 unmerged segments took 0.9 s to open and shrank from 5.1 GB to about 100 MB.
2. **Bounded Stdio MCP Server ([`src/one_memory/mcp_server.py`](src/one_memory/mcp_server.py))**
   - Concurrent MCP processes across multiple open harnesses coordinate via `fcntl.flock` on `recall.sock.lock` so only one warm `RecallSocketServer` holds the socket without clobbering sibling clients.
   - Exposes `memory_handover`, `memory_task`, `memory_decisions`, `memory_search`, `memory_save`, `memory_forget`, `memory_list`, `memory_session_detail` (with `offset` paging), `memory_reindex` (with optional `surfaces`), and `memory_prune` over JSON-RPC 2.0 `stdio`.
   - Enforces a strict **`7,500`-character** compact JSON payload cap across search, list, and detail tools so responses stay inline (~1.8K tokens max) and never bloat context windows.
3. **Cross-Harness Backfill & Worktree Alignment ([`src/one_memory/importer.py`](src/one_memory/importer.py))**
   - Resolves git worktree `.git` pointer files back to the main repository root so `.claude/worktrees/*` and Codex threads share memory seamlessly with main workspace checkouts.
   - Imports Antigravity logs, Claude Code transcripts + curated `~/.claude/projects/*/memory/*.md` project memories, and native Codex rollouts (skipping Codex's mirrored `external_agent_session_imports.json` duplicates).

---

## Benchmarks & Measured Results

For current results, see [Results: 0.6.0 → 0.7.0](#results-060--070) and the [0.7.0 benchmark](benchmarks/V0.7.md). The [v0.3.0 comparison](benchmarks/RESULTS.md) covers the recall stress tests. The following measurements are historical results from an earlier implementation.

Measured on **Apple Silicon (`macOS-26.6.2-arm64`, Python `3.12.13`, `zvec 0.8.1`, `fastembed 0.9.1`, `BAAI/bge-small-en-v1.5`)**:

### 1. Retrieval Quality & Search Latency (12 queries: 5 exact + 7 paraphrase, 0 cross-workspace bleed)

| Mode | Recall@1 | Exact R@1 | Paraphrase R@1 | MRR | Latency p50 | Latency p95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **FTS5 only** (SQLite BM25) | `0.667` | `1.000` | `0.429` | `0.667` | `0.42 ms` | `0.54 ms` |
| **zvec only** (`bge-small-en-v1.5`, 384d) | `0.833` | `1.000` | `0.714` | `0.896` | `8.22 ms` | `8.97 ms` |
| **Hybrid RRF (FTS5 + zvec)** | **`0.917`** | **`1.000`** | **`0.857`** | **`0.938`** | **`8.97 ms`** | **`9.45 ms`** |

### 2. Hooks, Warm Socket, MCP & Payload Caps

| Operation | Measured Result |
| :--- | :--- |
| Direct `RecallSocketServer` semantic search (`PreInvocation` backend) | **`11.71 ms` p50** (`10.58 ms` min, `12.50 ms` max) |
| Full `PreInvocation` hook subprocess via warm socket (`hook.sh`) | **`89.59 ms` p50** (`90.61 ms` mean) |
| Cold hook subprocesses (`FTS5` mode) | `SessionStart` **`85.11 ms` p50** · `PreInvocation` **`73.84 ms` p50** · `Loop dedup` **`69.65 ms` p50** · `Stop` **`67.83 ms` p50** |
| Cold MCP stdio `initialize` / 1st search (loads ONNX) | **`58.10 ms`** init / **`331.57 ms`** first search |
| Warm MCP `memory_search` (`595` sessions / `37.9 MB` SQLite / `174 MB` `zvec`) | **`57.66–60.31 ms`** (`10.41–10.96 ms` on compact synthetic index) |
| Full local history FTS5 backfill (`595` sessions, `2,783` turns) | **`2.32 s`** (`256.5 sessions/s`, `1,199.8 turns/s`) |
| Hard `7,500`-char cap under heavy stress (`30 × ~1.2 KB` turns, `limit=100`) | `memory_list`: **`7,064`** chars · `memory_search`: **`7,000`** chars · `memory_session_detail`: **`7,280`** chars |

### 3. Real IDE Chat Comparisons (Before vs. After)

- **Project implementation status check (repo WITH vs WITHOUT memory):**
  - **With `one-memory`:** **`29s`**, `28` steps, **`54.9K`** total tokens (`29.3K` conversation)
  - **Without memory:** `39s`, `32` steps, `60.0K` total tokens (`34.0K` conversation) → **`10s` faster & `5.1K` fewer tokens**
- **Conceptual recall of chat-only decisions not present on disk (`zvec` vs filename/log grep):**
  - **With `one-memory`:** **`7s`**, `8` steps, **`24.8K`** total (`3K` conversation)
  - **Without memory:** `39s`, `16` steps, `44.9K` total (`20K` conversation) → **`5.5×` faster & `6.7×` smaller conversation**
- **Multi-session workspace recap (`10` prior sessions):** **`6s`**, `8` steps, **`30.2K`** total (`5.5K` conversation)
- **Live cross-chat save → recall (`SessionStart` + `PreInvocation`):** Zero extra tool calls in Chat 2, **`4%` context (`813` conversation tokens)**

---

## Reproduce Benchmarks & Tests

Run the regression suite, including cross-harness MCP, hook and `zvec` tests.

```bash
.venv/bin/pytest -v tests
```

Run the **reproducible synthetic benchmark** (isolated temporary SQLite + `zvec`, safe for clean machines and CI):

```bash
.venv/bin/python benchmarks/recall_reliability.py
.venv/bin/python benchmarks/run_benchmark.py --synthetic-only --iterations 20
```

Run the **full local benchmark** (adds FTS5 backfill throughput, disk footprint, and warm MCP latency against your own `~/.gemini/memory` data if present):

```bash
.venv/bin/python benchmarks/run_benchmark.py --json-out benchmarks/latest_report.json
```

*(Optional Apple Silicon embedding comparison)* Benchmark `BAAI/bge-small-en-v1.5` vs `Qwen/Qwen3-Embedding-0.6B-Q` (`CoreML`/`CPU`/`MLX`, downloads ~580 MB on first run):

```bash
.venv/bin/python benchmarks/compare_qwen3_mac.py
```

---

## MCP Tools & CLI

Exposed MCP tools ([`src/one_memory/mcp_server.py`](src/one_memory/mcp_server.py)):
- `memory_list`: List active memories and recent session summaries across connected harnesses (recommended first call for recaps; `limit` default `8`, max `20`).
- `memory_handover` / `memory_task` / `memory_decisions` provide project context, task updates and decision history.
- `memory_search`: Hybrid BM25 + `zvec` search across memories (ranked by match quality, then tie-breakers), sessions and turns (fused by reciprocal rank) (`limit` default `6`, max `15`).
- `memory_session_detail`: Paginated (`limit` default `10`, max `25`, plus `offset`) turn-by-turn inspection for a single `conversation_id`.
- `memory_save` / `memory_forget`: Save or supersede (`replaces_id`) structured workspace or global facts (`fact`, `decision`, `preference`, `bugfix`, `architecture`, `convention`, `todo`), or delete stale memories.
- `memory_reindex` / `memory_prune`: Rebuild/refresh local Antigravity, Claude Code, and Codex transcripts into SQLite + `zvec`, or prune old `hook_state` and soft-deleted entries.

Useful CLI subcommands ([`src/one_memory/cli.py`](src/one_memory/cli.py)):

```bash
.venv/bin/one-memory status
.venv/bin/one-memory search "your query" --workspace /path/to/repo
.venv/bin/one-memory import --workspace /path/to/repo
.venv/bin/one-memory install --harness all
.venv/bin/one-memory prune
```

---

## Configuration

Optional settings can be passed via environment variables or `~/.gemini/memory/config.json` (all `ONE_MEMORY_*` settings also fall back cleanly to legacy `ANTIGRAVITY_MEMORY_*` environment variables):

- `ONE_MEMORY_DB`: Override SQLite path (default `~/.gemini/memory/memory.sqlite`)
- `ONE_MEMORY_ZVEC_DIR`: Override `zvec` index directory (default `~/.gemini/memory/zvec_index`)
- `ONE_MEMORY_HARNESS`: Tag saved memories by client (`antigravity`, `claude-code`, `codex`, `cursor`, `opencode`, `gemini-cli`, etc.)
- `ONE_MEMORY_EMBED_MODEL`: Embedding model (default `BAAI/bge-small-en-v1.5`; also supports `Qwen/Qwen3-Embedding-0.6B-Q` or `mlx-community/Qwen3-Embedding-0.6B-mxfp8`)
- `ONE_MEMORY_EMBED_BACKEND`: `auto`, `fastembed`, or `mlx` (Apple Silicon Metal via `mlx-embeddings`)
- `ONE_MEMORY_EMBED_DIM`: Optional Matryoshka dimension truncation (e.g. `384` or `256`)
- `ONE_MEMORY_ORT_PROVIDERS`: Optional ONNX Runtime providers (e.g. `CoreMLExecutionProvider,CPUExecutionProvider`)
- `ONE_MEMORY_ENABLE_VECTORS`: Set `false` to run SQLite FTS5-only mode
- `ONE_MEMORY_STARTUP_CHARS` / `ONE_MEMORY_PRE_CHARS`: Hook character budgets (defaults `2400` / `1200`)

> [!NOTE]
> If you update files under `src/one_memory/` while a harness is open, restart that harness (or reload its MCP server) so its long-lived `mcp-server.sh` process reloads the updated modules and schemas.

## License

[MIT](LICENSE)
