# Syndex

Syndex (formerly `code-indexing-mcp`) is a local-only codebase indexer and search engine for MCP clients and developers. It uses Tree-sitter to extract
syntax-aware chunks, a unified direct ONNX Runtime / MLX embedding pipeline for `codefuse-ai/F2LLM-v2-160M`, and LanceDB for persistent vector and full-text search.

It does not require a hosted database, embedding API, or network service. A private per-user
daemon is started on demand so all connected MCP clients and CLI sessions share one scheduler and model. The only
network access is the initial download of the default
`codefuse-ai/F2LLM-v2-160M` model (approximately 310 MB). Once cached and locally converted, indexing and
search work offline.

## Trust boundary

The MCP client is fully trusted: it can register, index, search, and remove any directory the
user running it can read. A checked-in `.ci-mcp/project.toml` is honoured as part of opening that
repository, within a fixed size ceiling on `max_file_bytes` and the id-conflict rule that stops a
known project id from silently moving to an unrelated, still-existing root. Because git is
executed inside the repositories being indexed, repository-local git configuration applies to
those invocations. The index stores chunk text and embeddings under a data directory private to
the user running the server.

## Install

- [Git](https://git-scm.com/)
- [uv](https://docs.astral.sh/uv/)
- Python 3.12 or 3.13

On macOS or Linux:

```bash
curl -fsSL https://raw.githubusercontent.com/MarcinHamiga/code-indexing-mcp/main/install.sh | sh
```

On Windows PowerShell:

```powershell
$installer = Join-Path $env:TEMP "code-indexing-mcp-install.py"
Invoke-WebRequest https://raw.githubusercontent.com/MarcinHamiga/code-indexing-mcp/main/install.py -OutFile $installer
py -3 $installer
```

The installer clones the repository to `~/.local/share/code-indexing-mcp`, creates its locked
virtual environment, and opens an interactive wizard. The wizard walks through accelerator
selection (with live hardware detection), the MCP clients to configure, and the server's
settings — indexing, embedding, memory, storage, and offline behavior — before a summary
screen runs everything. Settings you change are written into each client's MCP configuration
(an `env` block, or `environment` for OpenCode and KiloCode); anything you leave at its
default is not written anywhere.

The supported clients are Codex (CLI + Desktop, one shared configuration), Claude Code,
Kimi Code, Claude Desktop, OpenCode, KiloCode, Antigravity 2, Antigravity CLI, Muse Code,
Tabnine (IDE plugins), and Tabnine CLI. Configuration changes are
limited to the
`code-indexing-mcp` entry; an existing configuration is backed up alongside the original
with a `.bak` suffix before it changes, and unrelated keys in the entry's env block are
preserved. That `.bak` is the file as *you* wrote it and is never overwritten — later
writes roll into a `.bak.prev` beside it, so re-running `configure` cannot cost you the
original. For Codex the whole `[mcp_servers.code-indexing-mcp]` table is rewritten, so any
other key you added inside that one table is replaced rather than merged.

Later, `syndex update` updates an existing clean checkout with a fast-forward-only
pull and refreshes its environment — see [Update](#update). Re-running the install command above
does the same thing. To change settings or harnesses without updating, run
`syndex configure` — it opens the same wizard offline, prefilled from your
current configuration. Naming what to change applies it directly instead:
`syndex configure --set CODE_INDEXING_BROKER=off --unset CODE_INDEXING_INDEX_MODE`.

### The `syndex` and `code-indexing-mcp` commands

Your MCP clients launch the server by absolute path and never need it on PATH, so the
installer adds two launchers for you in `~/.local/bin` (or your configured bin directory, with `.cmd`
shims on Windows):
- `syndex`: The primary command and CLI. Bare `syndex` (or `syndex <project>`) opens the interactive Terminal User Interface (TUI) for navigating and inspecting indexed codebases directly from your terminal. Running `syndex <command>` executes any subcommand (`syndex status`, `syndex index`, `syndex configure`, ...).
- `code-indexing-mcp`: An alias that runs the exact same CLI, provided for backwards compatibility and explicit MCP invocations.

If that directory is not already on your `PATH`, the wizard offers — checked by default — to
add it to your shell profile (`~/.zshrc`, `~/.bashrc` and `~/.bash_profile` on macOS,
`~/.config/fish/config.fish`, or `~/.profile`) as a marked block:

```sh
# >>> code-indexing-mcp >>>
export PATH="$HOME/.local/bin:$PATH"
# <<< code-indexing-mcp <<<
```

The block is written once — a second install finds it and leaves the file alone, as does a
profile where you already put that directory on PATH yourself — and the original is backed up
with a `.bak` suffix first. The entry only reaches shells started afterwards; the installer
prints the `exec` line that makes it live in the session you are sitting in. Windows profiles
are not edited; add the directory yourself.

An existing file at the launcher's name that the installer did not create is moved aside to
`syndex.bak` or `code-indexing-mcp.bak` rather than overwritten. If some *other* executable sits
earlier on your PATH, the wizard says so instead of quietly losing the name.

Three flags control all of this, on both `install.py` and `configure`:

```bash
python3 install.py --bin-dir ~/bin      # put the launcher somewhere else
python3 install.py --no-modify-path     # create the launcher, never touch a shell profile
python3 install.py --no-launcher        # do not create a launcher at all
```

`CODE_INDEXING_MCP_BIN_DIR` and `XDG_BIN_HOME` set the directory too, in that order of
preference. None of these count as "scripted" flags, so passing them still opens the wizard.

On a terminal that cannot host the wizard (or with `--no-tui`), the installer falls back to
a plain text interface with the numbered harness menu. Flags that already say what to
install — `--harnesses`, `--set`, `--unset`, `--no-prompt` — skip the wizard too, so a
scripted run never waits for a keypress; pass `--tui` to open it over them anyway. For a
fully noninteractive installation, pass harness slugs and any settings:

```bash
curl -fsSL https://raw.githubusercontent.com/MarcinHamiga/code-indexing-mcp/main/install.sh |
  sh -s -- --harnesses codex,claude-code,opencode --set CODE_INDEXING_INDEX_MODE=eager
```

By default the installer detects whether this machine can be given an automatic GPU
accelerator for indexing and prepares one when it can. Experimental backends must be named
explicitly:

```bash
python3 install.py --accelerator auto      # CPU, a supported CUDA installation, or Metal via MLX
python3 install.py --accelerator mlx       # Metal on Apple Silicon through MLX
python3 install.py --accelerator webgpu   # experimental Metal, Vulkan, or D3D12 path
python3 install.py --accelerator vulkan   # experimental Dawn Vulkan path on Linux/Windows x86-64
```

An explicit installer choice also selects the backend at runtime in every configured harness;
if planning falls back, the resolved backend is what gets selected. `--accelerator auto` removes
an older runtime override. An explicit `--set CODE_INDEXING_EMBED_ACCELERATOR=...` takes precedence
when preparing one backend but selecting another is intentional.

Commands run outside a configured harness, such as `code-indexing-mcp index` from a shell, see no
such setting. When `CODE_INDEXING_EMBED_ACCELERATOR` is unset they use the experimental backend
the installer prepared, so the CLI and the harnesses index on the same device. Setting the
variable, even to `auto`, takes precedence.

Detection that finds nothing, an environment that cannot be built, and a probe that does not
pass all leave the installation on CPU and report why. Nothing here changes system drivers,
and no package is ever installed while the server is running. See
[Embedding backends](#embedding-backends).

Preparing an accelerator downloads the embedding model, because the probe that confirms it
embeds a real passage on the device. A later run reuses an environment whose accelerator,
driver, Python, and runtime-lock fingerprint all still match its record, so only the first
install — and one that finds something moved — pays for the build and the probe.
Reinstalling as `--accelerator cpu` removes the environment again.

Use `--install-dir /custom/path` or `CODE_INDEXING_MCP_INSTALL_DIR` to change the checkout
location. Run `python3 install.py --help` for all installer options.

### Update

`syndex update` updates an existing installation in place. It checks first — git on
PATH, a clean checkout on `main` whose origin is this repository, and `uv` resolvable — and
refuses with one actionable sentence before touching anything if any of that does not hold. Then
it fast-forwards to the tip of `main`, refreshes the locked environment, rebuilds the prepared
accelerator environment only when the pull moved the runtime lock it was built against, stops the
daemon so the next client starts it on the new code, and re-runs the installation checks for the
harnesses you already have configured. Two updates cannot run at once; the second refuses
immediately.

```bash
syndex update
syndex update --check              # report only, change nothing
syndex update --skip-accelerator   # defer the accelerator rebuild
```

`--check` prints a JSON report of the local and remote commits and exits `0` when you are up to
date, `10` when an update is available, and `1` when the check itself could not be made — offline,
no checkout, or an origin that is not this repository.

`--skip-accelerator` leaves a stale accelerator environment in place. Nothing retires it at
runtime, so the previously prepared accelerator keeps serving the *old* locked runtime until you
rebuild it; the command prints the exact repair command.

`update` expects `origin` to be the canonical repository. If your checkout came from a fork or
mirror, set `CODE_INDEXING_MCP_REPO_URL` to that remote so `update` and the daily check accept it.

Once a day, in the background, the CLI compares your checkout against the tip of `main` and prints
one line on stderr when an update is available. It never updates anything by itself, it is silent
on a development checkout, and `CODE_INDEXING_UPDATE_CHECK=off` turns it off entirely.

Restart your MCP clients after an update: a running server keeps the code it started with.

On Windows, an update that raises the project's required Python cannot rebuild the environment it
is running from — the sync fails and says so; re-run the installer.

### Repair and uninstall

`syndex configure --repair` re-applies the cheap steps — the launcher, the client
entries, and the skill links — for the harnesses already configured, keeping the prepared
accelerator and every setting exactly as they are. It changes no choice; it puts back what
went missing.

`syndex uninstall` removes what the installer added: the server entry
from each configured client, the bundled skill links, both launchers (`syndex` and `code-indexing-mcp`), and the PATH block. It
prints what it will do and asks before doing any of it (`--yes` skips the prompt).

Removal is evidence-based, not name-based. A launcher that does not point into *this*
checkout stays, even if it points into some other virtual environment; a skill directory
entry that does not point into this checkout stays, so a second installation keeps its own
links; a PATH block whose end marker was edited away stays, because removing to end-of-file
would take your edits with it. Client configs are restored to what they were before the
install — comments, formatting, and neighbouring servers included.

Indexes and caches are **kept** by default; they cost minutes of CPU to rebuild and an
uninstall that discards them silently is not one you can undo. The checkout is kept too:

```bash
syndex uninstall                    # entries, skills, launchers, PATH block
syndex uninstall --purge            # also delete the index and cache directories
syndex uninstall --remove-checkout  # also delete ~/.local/share/code-indexing-mcp
syndex uninstall --keep-launcher --keep-path   # leave the commands in place
```

Both deleting flags check the directory before touching it. `--purge` removes a data or
cache directory only if it is named `code-indexing-mcp` or holds a recognizable index or
model cache, and `--remove-checkout` only a directory that actually looks like a checkout.
A `CODE_INDEXING_DATA_DIR` pointing somewhere else is reported and left alone: a
confirmation prompt is not a safety net for a recursive delete you cannot undo.

### Bundled skills

The installer also symlinks five agent skills into skill-capable harnesses
(Claude Code, Kimi Code, Codex, OpenCode, Antigravity 2, Antigravity CLI, Muse Code, Tabnine CLI), pointing into the cloned repo so
they update on every re-install: `codebase-exploration` (index-first
navigation), `cross-repo-debugging` (evidence-driven debugging across related
repositories), `feature-dev` (index-grounded feature workflow), `indexed-review`
(angle-based code review), and `impact-analysis` (blast-radius mapping before a
change). Harnesses without skill support are skipped. The update command re-links
this complete set after pulling so newly bundled skills are installed as well.

## Manual setup

```bash
git clone https://github.com/MarcinHamiga/code-indexing-mcp.git
cd code-indexing-mcp
uv sync --locked --extra cpu
uv run syndex model pull
```

`--extra cpu` is required: the embedding runtime is an extra rather than a plain dependency,
because the CPU, CUDA, WebGPU, and MIGraphX runtimes conflict and cannot share one environment. See
[Embedding backends](#embedding-backends). Add `--extra tui` as well if you want the
`syndex configure` wizard; without it, scripted `configure --set` still works.

The model preparation step is optional; the first index operation downloads the model when it
is not already cached.

## MCP configuration

Run the server over stdio:

```bash
uv run syndex serve
# or if installed on PATH:
syndex serve
```

A generic MCP client configuration looks like this:

```json
{
  "mcpServers": {
    "syndex": {
      "command": "uv",
      "args": [
        "--directory",
        "/absolute/path/to/code-indexing-mcp",
        "run",
        "syndex",
        "serve"
      ]
    }
  }
}
```

> [!NOTE]
> When installed to your PATH, you can simplify the configuration to `"command": "syndex"`, `"args": ["serve"]`. The server name can be `"syndex"` or `"code-indexing-mcp"`.

The server exposes twenty-one tools. Only `list_projects` and `get_chunk` are annotated `readOnlyHint`,
so hosts may auto-approve them. The other query tools are not: on a root the server has not seen
before they register it first, which writes a `.ci-mcp/project.toml` marker, and code
queries also build its initial index. `remove_project` is annotated `destructiveHint`;
`init_project` carries the same hint and is non-idempotent because `force_new_id=true` can
overwrite a marker and orphan the previous index.

| Tool | Kind | Purpose |
| --- | --- | --- |
| `init_project` | destructive write | Register a directory and write its `.ci-mcp/project.toml` marker. |
| `index_project` | write | Incrementally scan, parse, embed, and commit changed files. |
| `remove_project` | destructive | Delete a registration and its whole index partition. |
| `project_status` | read, registers | Index state plus file and chunk counts. |
| `index_history` | read, registers | One page of a project's durable indexing history (runs, triggers, timings, counts, skip reasons). |
| `inspect_scan` | read, registers | Stat-only dry-run scan of candidate files and skip reasons without embedding or writing. |
| `index_storage_status` | read, registers | Storage statistics, retained slot details, and advisory warnings for overlapping roots or worktrees. |
| `index_storage_maintenance` | read, registers | Compact tables and remove verified old Lance versions (dry-run by default; explicit `dry_run=false` cleans up). |
| `list_projects` | read only | Every registered project, sorted by name. |
| `search_code` | read, registers and indexes | Hybrid semantic and keyword search returning ranked snippets. |
| `search_by_example` | read, registers and indexes | Find indexed chunks most similar to a pasted code snippet. |
| `search_across_projects` | read, registers and indexes | Globally ranked search across at least two explicitly selected projects. |
| `find_symbol` | read, registers and indexes | Exact, prefix, or substring lookup of declaration names. |
| `find_references` | read, registers and indexes | Structural references to one selected C, C#, C++, GDScript, Godot Shader, Go, Java, JavaScript, Kotlin, Lua, Python, Rust, SQL, Swift, Terraform, TSX, TypeScript, or Zig declaration. |
| `dead_code_report` | read, registers and indexes | Review exported declarations with no exact references in one project. |
| `impact_radius` | read, registers and indexes | Bounded, layered transitive dependents of one selected declaration. |
| `analyze_refactor` | read, registers and indexes | Read-only rename or signature-change impact analysis for one selected declaration. |
| `emit_refactor_patch` | read, registers and indexes | Emit a `git apply`-able unified diff from the deterministic subset of a rename analysis; never edits source. |
| `file_outline` | read, registers and indexes | One file's declared symbols, metadata only. |
| `changed_symbols` | read, registers and indexes | Files that differ from a base commit and the declarations each change touches, metadata only. |
| `get_chunk` | read only | Full stored text for one `chunk_id`. |

Search `limit` values are capped at 50 and `match` accepts only `exact`, `prefix`, or `contains`;
both are enforced by the tool schema, so an out-of-range value is rejected rather than silently
clamped.

`get_chunk` returns one chunk's full stored text with its path, symbol, line range, byte range, and
content hash. It deliberately excludes the embedding vector and the derived `embedding_text` and
`search_text` columns, which exist for ranking and are not useful to a caller.

### Reference and refactor workflows

Use `find_symbol` to select one declaration, then pass its `chunk_id` to `find_references` (or use
the explicit `project`, `path`, and `qualified_symbol` selector). Reference results are paged with
an opaque cursor that stays bound to the original structural-table snapshot. They distinguish
`exact` bindings from `likely` and `unresolved` evidence; callers must review the latter and the
reported limitations rather than treating them as safe edits.

`dead_code_report(project=...)` returns a complete batch `review` list of exported declarations
with zero exact references, plus `exported_symbols`, `snapshot_version`, `completeness`, and
`limitations`. Each finding is labelled `possibly_dead`, includes its source location and
likely/unresolved reference counts, and requires review before removal. The declaration's own
export syntax is not a use; references in other files, including imports and re-exports, retain
the resolver's exact/likely/unresolved classification. This is a zero-reference report, not a
reachability analysis: mutually recursive or otherwise unreachable groups are not detected.

Python candidates include public module-level declarations and literal `__all__` names (a
restrictive or dynamic `__all__` is not evaluated). For other structural languages, candidates
follow captured local export records; uncaptured members and exports are outside this report.
External consumers, entry points, reflection, excluded files and dynamic uses remain unknown.
Unsupported, unparseable or stale indexed files make the report incomplete, even if `review`
is empty. No finding is a definitive claim of dead code, and the report never deletes source.

For batch runs, use `syndex dead-code-report [project]` (or `code-indexing-mcp dead-code-report`).
Omitting the project selects the current project. Output is one JSON report without pagination;
exit status 0 means the report succeeded, even when it contains review findings. Like reference
queries, it refreshes stale indexes and backfills structural rows when needed.

### Reviewing changes

`changed_symbols(project=..., since=..., since_time=..., include_untracked=true, limit=100)`
compares the working tree with a base commit and names the indexed declarations each change
touches. The base defaults to `HEAD`, so the default answer covers staged, unstaged, and untracked
work in progress; `since` accepts any commit-ish (`main`, a tag, `HEAD~3`) to review a branch, and
`since_time` (`2026-09-01`, `2 days ago`) picks the last commit on `HEAD` before that time; text
Git cannot read as a time is rejected rather than taken as now. Only Git checkouts are supported,
and a project registered in a subdirectory sees only its own subtree.

Each returned file carries its `change` kind (`added`, `modified`, `deleted`, or `untracked`), the
current-file `changed_lines`, and the touched `symbols` as outline entries; `get_chunk` or
`find_symbol` expand them to code. A declaration counts as touched when a changed line falls in its
span or lines were removed from inside it, including the tail of an indentation-scoped body such as
a Python function's. Split declarations are matched across all of their parts, while overloads and
other same-named declarations are matched one by one. Added and untracked files touch every
declaration they contain; deleted files are listed with no symbols. Files are returned in path order up to `limit` (at most 500), with `total_files`
and `truncated` reporting the rest.

Line ranges come from the index, so `index_current` says whether the indexed content still matches
the file on disk: the MCP tool refreshes a stale index first in lazy mode, while
`syndex changed-symbols [project] [--since REV | --since-time TIME] [--no-untracked]` reads the
index as it is, so run `syndex index` first when it reports `index_current: false`.

`impact_radius` expands those structural references breadth-first and groups dependents by hop
depth. Exact edges are traversed by default; `include_likely=true` also traverses possible edges
and marks every downstream edge reached through one as `tainted`. Unresolved references and uses
that cannot be attributed uniquely to an enclosing declaration remain in each layer's `review`
list. `max_nodes` bounds resolver work and reports `budget_exhaustion` explicitly instead of
silently truncating the graph. Results are paged with a cursor bound to the selector, filters,
depth, budget, structural snapshot, and active slot epoch.

Structural references are extracted during the normal parse and are backfilled parse-only for an
older semantic index—no second embedding pass is needed. The first reference query may therefore
write structural coverage while it refreshes its index, which is why both tools carry the
registering-read annotation. C, C#, C++, GDScript, Godot Shader, Go, Java, JavaScript,
Kotlin, Lua, Python, Rust, SQL, Swift, Terraform, TSX, TypeScript, and Zig are
supported; selecting a
declaration in any other language returns `UNSUPPORTED_LANGUAGE` rather than an empty result that
would read as "no callers". Runtime imports, wildcard and on-demand imports, inferred receiver
types, TypeScript
path aliases, and other dynamic dispatch stay conservative and are reported as limitations.

Because this is a syntax-only index, a repository usually contains files it cannot analyze — other
languages, or files that failed to parse. Those are reported as `limitations` with the codes
`unsupported_language`, `parse_error`, and `stale_file`, and any of them makes `completeness.state`
`incomplete`. A single unparseable file degrades the result; it does not disable the tools.

JavaScript, TypeScript, and TSX scopes carry no standing extraction cap: class/interface
heritage, generic and union/intersection type references, `export *` re-exports, member accesses
and writes, decorators, and JSX component tag references are fully captured.

`analyze_refactor` accepts a discriminated `operation`: `{"kind":"rename","new_name":"..."}`
or `{"kind":"signature_change","parameters":[...]}`. It never edits source. Its
`must_change` items are deterministic, `likely_change` and `review` require inspection, and
`evidence` includes, for a rename, exact aliases that identify the target but need no spelling
change; for a signature change, the same bucket holds compatible call sites that need no argument
edit. Signature analysis reports spread arguments and ambiguous declaration shapes for review
instead of guessing.

`completeness.state` is `complete` only when every indexed file was analyzed and every candidate was
proven; a result carrying `likely_change` or `review` entries reports
`complete_with_dynamic_limitations` instead. Apply renames at `edit_start_byte`/`edit_end_byte`,
which cover just the identifier — a finding's `start_byte`/`end_byte` span the whole reference, so
they include the receiver in `auth.authorize` and the alias in `authorize as check`. When the
identifier could not be located unambiguously both edit offsets are null and the edit has to be made
by hand.

For the deterministic subset, `emit_refactor_patch` takes the same selector and rename operation and
returns a byte-exact unified diff ready for `git apply`, plus a structured `edits` list. The
workflow is: run `analyze_refactor`, review `likely_change` and `review` (and the `limitations`
list), then call `emit_refactor_patch` for the findings that were proven. The tool never edits
source files — producing a patch is analysis, and applying it stays with the caller's tooling.
Findings that were not proven current (including files that changed on disk after indexing) never
enter the patch: they come back in `unapplied` and `conflicted`, and `completeness` degrades so a
partial patch can never read as a finished rename. Signature changes are refused with
`UNSUPPORTED_OPERATION`, because synthesized argument lists are language-specific and easy to get
silently wrong.

Rename safety also depends on lexical bindings. Python parameters, assignments, and local imports
are checked before a reference is eligible for an automatic edit. A destination binding collision
withholds the whole rename with `rename_collision`. Scopes that cannot be established safely,
including scoped uses in languages without a lexical binding resolver, return `unsupported_binding`
and withhold automatic edits. Declaration/import-only cases remain available where safety can be
established. Review these diagnostics before applying a patch.

Source reads reject symlink components and nonregular files, validate the opened descriptor, and
bound the number of bytes read. An unsafe live path makes reference analysis fail with a structured
path/reason diagnostic before patch generation proceeds.

## Terminal User Interface (TUI)

Syndex includes a terminal-native user interface for searching and inspecting codebases directly from your shell without opening an AI assistant or MCP client:

```bash
syndex
# or explicitly:
syndex tui
```

`syndex` is the full CLI, not only the TUI: `syndex status`, `syndex index`, and every
other subcommand work the same directly under `syndex` (or under the `code-indexing-mcp` alias) — run `syndex --help`
for the complete list. If a project name matches a subcommand (`status`, `index`, ...),
the command wins over the shorthand: open that project with `syndex tui <project>`.

`syndex` connects directly to your local index data and honors your configured broker, daemon, and storage settings:

- **Project selection**: Select a registered project in the top row. The header shows index state and branch; hover over its title for the repository path and project ID.
- **Describe code**: Ask a natural-language question such as “where are expired tokens rejected?” and press Enter.
- **Find symbol**: Search declaration names with **Exact**, **Starts with**, or **Contains** matching. Searches return up to 20 matches; refine the query to narrow them.
- **Responsive layout**: Search keeps a full-width row. At fewer than 100 columns, Results, Details, and Activity share one pane; use their buttons or Enter/Escape to switch. Wider terminals show Results and Details side by side, with more space for source. The supported minimum is 80×24.
- **Source navigation**: Arrow through search results for automatic previews. Enter opens Details. The Code, Outline, References, and Impact tabs expose structural exploration. Select an outline symbol, reference, or dependent declaration and press Enter to follow it. Escape restores previous views, including selection and scroll position, then returns to Results.
- **Source freshness**: **Preview** displays indexed source. **Working tree** displays bounded context from the current file, which can differ from the index. Working-tree previews are capped at 400 lines and 2 MiB per file. Use F5 to refresh the index after edits.
- **Real-time indexing and process visibility**: Press `a` (or `F5` when refreshing) to open the **Activity** view, which displays a live 4-stage indexing pipeline (Scan & Parse, Embed, References, Commit), progress bar, file/chunk/cache-reuse counters, I/O throughput, skip reasons, file errors, daemon/backend process state, and the durable run audit trail. Background daemon or watcher runs on the active project also surface automatically in the bottom progress strip. Errors remain readable until dismissed and offer Retry for retryable actions. References and impact display returned limitations and incomplete-result notices; impact explores up to two levels.

| Key | Action |
| --- | --- |
| `/` | Focus search |
| `Enter` | Submit query or open selected entry |
| `Tab` / `Shift+Tab` | Move focus between controls and panes |
| `o` / `r` / `i` | Outline / References / Impact |
| `a` | Toggle Indexing & Process Activity view |
| `Esc` | Previous detail view, then Results, then search |
| `y` | Copy the selected relative `path:line` (requires terminal clipboard support) |
| `e` | Open the selected location using `VISUAL`, falling back to `EDITOR` |
| `F5` | Incrementally refresh the selected project’s index |
| `c` | Open the configure wizard (requires the `tui` extra) |
| `?` / `Ctrl+H` | Help (`Ctrl+H` also works in the search field) |
| `q` / `Ctrl+Q` | Quit (`Ctrl+Q` also works in the search field) |

Editor commands accept quoted executable paths and arguments and run without a shell. Common editors (VS Code, Cursor, Vim, Neovim, Nano, Emacs) receive the selected line; other editors receive the file path. Set, for example, `EDITOR='nvim'` or `VISUAL='code --wait'` before launching Syndex. The TUI suspends while the editor runs.

The TUI does not edit source files itself. Indexing updates local index data; the editor shortcut hands the selected file to your configured editor.

## Project workflow

When installed on your PATH:

```bash
cd /path/to/project
syndex init
syndex index
syndex status
syndex history
syndex scan --outcome skipped
syndex dead-code-report
syndex changed-symbols --since main
syndex storage status
syndex storage vacuum --execute
syndex projects list
syndex projects remove <project>
```

*(From a repository checkout without installing launchers, prefix commands with `uv run syndex ...`)*

When run interactively in a terminal with the `tui` extra installed, `syndex index` opens a live
Textual progress dashboard showing the phase pipeline, progress bar, file/chunk/cache counters,
throughput, and any file errors, then prints the JSON report on stdout when finished (pass `--hold`
or press `p` while running to keep the panel open afterwards, or `--no-tui` to use plain stderr
progress). When stdout or stderr is piped or redirected, `index` automatically uses single-line or
periodic stderr status updates and keeps the JSON report alone on stdout, so piping is unaffected.
The same numbers reach an MCP client as tool progress notifications, whether the work runs in this
process or in the shared daemon.

History, scan dry-runs, and storage maintenance are also accessible from the CLI: `history` pages
through durable indexing run records, `scan` inspects what would be indexed or skipped without
touching storage (a `history` cursor that does not match a stored run is rejected with
`INVALID_CURSOR`), `storage status` reports logical/physical bytes and slot states, and `storage vacuum`
estimates or (`--execute`) executes table compaction and version pruning.

Indexing also keeps a bounded passage embedding cache at
`<cache-directory>/passage-embeddings.sqlite3`. It reuses complete token-window results for
unchanged candidates inside changed files, while parsing and staging current source metadata on
every run. The cache is capped at 256 MiB of logical payload and 64 KiB per entry, uses only
verified CPU float32 or MLX float16 model identities, and is disposable: delete it while no index
run is active to clear the reuse history. A report's `embedding_cache_status` is `active`,
`disabled`, `bypassed`, or `error`; `reused_candidates` and `reused_segments` count replayed
results, while `embedded_segments` and `embedded_tokens` count work sent to the embedding worker.
Forced indexing and strict accelerator mode bypass passage reuse. The first nonempty lookup
resolves the model identity and opens the cache. An ordinary run with no candidates reports
`disabled`. Unused and bypassed caches leave the artifact and tokenizer digests unset.
Reports and run history record identity resolution and cache opening in `embedding_cache_setup_ms`.
This time counts toward total run duration and is excluded from embedding, lookup and write times.
Live progress exposes it under `phase_durations_ms.cache_setup`.
A cache hit can avoid worker startup. Writes require a verified tokenizer and producer. MLX
identities include the locally resolved converted weights and conversion version; reuse stays
disabled until that conversion exists.

Benchmark the CPU indexing pipeline with a generated, deterministic corpus:

```bash
syndex benchmark index \
  --files 128 --functions-per-file 2 --batch-size 8
```

The command writes one JSON document to stdout with `cold_start`, `warm_index`,
`incremental_index`, and `forced_reindex` results, including phase timings, peak memory, and
chunks per second. Each result includes the resolved backend, batch size, model identity, cache
state, cache timings, reuse counters, and actual worker counters. It reuses the configured model
cache but isolates index data in a temporary workspace. Pass `--work-dir /fresh/path` to retain the
corpus and index for inspection.

Benchmark hybrid search across multiple project scopes:

```bash
syndex benchmark search \
  --projects 50 --iterations 3
```

The command generates synthetic repositories and measures end-to-end hybrid-search latencies,
result counts, and deterministic global ordering across 1-, 8-, and 50-project scopes. Pass
`--work-dir /fresh/path` to retain the corpora for inspection.

Compare vector-storage precisions on a deterministic, judged retrieval corpus:

```bash
syndex benchmark precision \
  --passages 240 --iterations 5
```

The experiment builds standalone tables mirroring the production chunk schema, FTS
configuration, and SQ8-quantized HNSW index, then reports recall and Kendall rank correlation
against a float32-exact reference, hybrid-search latency samples, index-build time, and physical
bytes before and after compaction for `float32` and `float16` storage under both exact and
HNSW search. The JSON report records the corpus digest, model, LanceDB version, and the
adoption-gate thresholds with their evaluated booleans.

Those gates passed for `float16` storage with exact search at both 40 and 20,000 passages —
no measurable recall or rank loss, roughly half the vector bytes — so chunk vectors are now
stored as `float16` by default. Set `CODE_INDEXING_VECTOR_STORAGE=float32` to restore the
previous layout; either change marks existing partitions for an automatic rebuild. Approximate
vector indexing remains opt-in via `CODE_INDEXING_VECTOR_INDEX=hnsw`: the measured flat scan is
cheap enough that no size argued for it by default, and when it is on the store queries the index
with settings that keep recall@10 at 0.999.

Initialization creates `.ci-mcp/project.toml` and a self-ignoring `.ci-mcp/.gitignore`. The
marker carries the project's shared UUID and scanning configuration. It is not intended to be
committed. Markers created by earlier releases under `.code-indexing-mcp` remain readable, but all new
markers use `.ci-mcp`. To prevent indexing the same sources twice under separate project IDs,
initialization rejects registering a directory whose root equals, contains, or is nested inside
the root of an already registered project unless `--allow-overlap` (or `allow_overlap=true` in `init_project`)
is explicitly set.

Git worktrees are first-class. A worktree of an already-registered repository joins that
repository's registration instead of forming a new project: its marker reuses the shared id,
each branch maps to exactly one slot no matter which checkout has it, and every live checkout
keeps its own active-slot pointer. A request answered through a worktree scans, probes, and
freshens that worktree; when a scope contains several checkouts of one project at once, their
slots are searched together and merged into one ranking. Register a worktree with `init_project`
or let root discovery do it; pass `force_new_id` to deliberately keep it separate. A linked
worktree whose marker carries only default scan settings inherits the registered project's
scan configuration; a marker you customized keeps its own. A `chunk_id`, reference selector, or
refactor target resolves across every live checkout of the registration, and
`project_status` reports `rebuild_required` and `branch_build_pending` if any of those
checkouts' slots needs it. When several MCP roots are checkouts of one project and a
single-project call cannot tell which is meant, it returns `AMBIGUOUS_PROJECT` listing the
`checkouts`; pass an explicit checkout path.

An explicit filesystem path selects that checkout even when the client's roots or working
directory point to another worktree. Searches with multiple explicit paths include each selected
checkout. Project IDs and names follow the client's roots (then the working directory as a
fallback); searches by ID/name or implicit scope combine matching client-root checkouts.
Registered IDs and names take precedence over relative path spellings: use `./name` or an
absolute path when a directory name also matches a registered project name.

Re-running `init_project` preserves an existing registered marker's ID, including registrations
deliberately split with `force_new_id`. Multiple registrations for one Git repository surface an
advisory warning in `index_storage_status`; they may be intentional. A checkout without a
registered ID joins only a single compatible registration (the same Git repository and project
prefix). Multiple compatible registrations produce `AMBIGUOUS_PROJECT` without changing the marker.

To migrate a legacy duplicate, choose the registration to keep, explicitly call
`remove_project` with the duplicate's ID, then call `init_project` on the duplicate's checkout.
The sole remaining compatible registration is the survivor: its existing slots and indexed data
are preserved. Explicit removal deletes the duplicate's index; use `index_project` to build that
checkout's branch slot under the survivor. For a checkout nested inside another registered root,
set `allow_overlap=true` on this migration's `init_project` call. Initialization never removes a
registration itself.

CLI index refreshes are explicit and incremental. MCP indexing is lazy by default: listing tools
does not discover projects, load the model, or start indexing. Every project-scoped code query
compares eligible file paths, sizes, and nanosecond mtimes with the stored index. It refreshes and
waits only when that metadata has changed; the first query also discovers and indexes qualifying
roots. A new root qualifies when it has at least one supported,
non-ignored source file and contains `.git`, `pyproject.toml`, `setup.py`, `setup.cfg`,
`package.json`, `tsconfig.json`, or `jsconfig.json`. The server creates the usual local
`.ci-mcp/project.toml` marker only after that check passes.

MCP indexing and query preparation wait for up to 10 seconds per phase, reporting indexing progress
while waiting. If work is still pending, the tool returns `INDEX_BUSY` with project selectors and
retry guidance, before typical host timeouts. A started build continues in the background: poll
`project_status`, then retry the query when ready. `index_history` records completion or failure,
including run-level error messages. Repeated `index_project` calls in the same session join its
pending manual build when `force` matches; conflicting requests return `INDEX_BUSY`. Short builds
still return the usual index report. CLI `syndex index` continues waiting for the full build.

The default daemon owns the build independently of an MCP client connection. In direct mode,
the server owns the job and orderly shutdown waits for the active writer; killing that process
can interrupt its build. Do not restart clients or force another rebuild merely to retry
`INDEX_BUSY`. Clients advertising roots support must answer `roots/list` within two seconds;
otherwise Syndex falls back to explicit project selection or its working directory.

`CODE_INDEXING_INDEX_MODE=eager` indexes during tool listing, then keeps one
debounced filesystem monitor per discovered root and refreshes it after later changes. Changes that
arrive during a refresh are coalesced into one follow-up pass. A stat-only reconciliation every 30
seconds catches missed notifications and Git exclusion changes outside the watched root, and a
failed filesystem watcher restarts with bounded backoff. `CODE_INDEXING_INDEX_MODE=manual` restricts
indexing to explicit `index_project` calls. The legacy `CODE_INDEXING_AUTO_INDEX` flag remains
supported. Clients that do not provide filesystem roots can still auto-refresh explicitly selected,
already registered projects; discovering a new project requires a root or `init_project`.

`project_status` performs the same metadata comparison without rebuilding and reports `stale` when
a stored `ready` or `partial` index has drifted from the source tree. Every project-scoped
operation resolves the checkout's active index slot before touching the index — see
[Branch-aware indexing](#branch-aware-indexing).

**Freshness.** A clean Git checkout at the slot's indexed `HEAD` costs no scan at all: the
comparison above is skipped outright. A dirty checkout does not fall back to walking the whole
tree either — it stats only the paths Git already reports as changed (plus, when the working tree
has changed shape since the last index, the paths that were dirty back then), so a large repository
with one edited file answers a status check or a query about as fast as a clean one. Only a
registration with no recorded Git status yet (a slot from before this fast path existed) pays for a
full walk, and only once, until the next index run.

Two things can make an automatic refresh wait: another root queued ahead of it in the same session,
and another process holding the global index lock. One budget covers both. The refresh retries with
exponential backoff for up to five minutes before the background attempt fails. The separate
10-second MCP response budget returns `INDEX_BUSY` while that attempt is still pending:

```bash
export CODE_INDEXING_INDEX_WAIT_SECONDS=300
```

Set it to `0` to fail immediately whenever anything else is already indexing, or raise it to allow
longer queue/lock contention. It does not change the MCP response budget or limit embedding time.

Incremental refreshes:

- Matching size and nanosecond mtime skips reading the file.
- Changed metadata triggers SHA-256 verification.
- Unchanged content is neither parsed nor embedded.
- Changed files are replaced transactionally in LanceDB.
- Removed files are deleted from the active index.
- A parse or embedding failure preserves the previous indexed version.
- Binary and undecodable files are detected while the file is read for indexing, not during the
  scan, so each changed file is read once. They count toward `skipped_files` and are not recorded as
  per-file errors.

These languages are supported, all through packaged grammars that need no toolchain of their own —
no JDK, Maven, Gradle, .NET SDK, Godot, or database connection:

The `languages` column is the exact value `search_code`'s `languages` filter accepts, which is not
always the lowercased language name — `.tsx` is classified as its own language rather than as
TypeScript, and the two Godot data formats are one language.

| Language   | Extensions                     | `languages` value | Extracted symbol kinds                                       |
| ---------- | ------------------------------ | ----------------- | ------------------------------------------------------------ |
| Python     | `.py`, `.pyi`                  | `python`          | classes, functions, methods                                  |
| Java       | `.java`                        | `java`            | classes, interfaces, records, enums, annotation types, methods, constructors, enum constants |
| JavaScript | `.js`, `.jsx`, `.mjs`, `.cjs`  | `javascript`      | classes, functions, methods                                  |
| TypeScript | `.ts`, `.mts`, `.cts`          | `typescript`      | classes, interfaces, type aliases, enums, functions, methods  |
| TSX        | `.tsx`                         | `tsx`             | classes, interfaces, type aliases, enums, functions, methods  |
| C#         | `.cs`, `.csx`                  | `csharp`          | classes, interfaces, structs, records, enums, enum members, delegates, methods, local functions, constructors, destructors, properties |
| GDScript   | `.gd`                          | `gdscript`        | classes (including `class_name` and inner classes), functions, methods, signals, enums, constants |
| Godot shaders | `.gdshader`, `.gdshaderinc` | `gdshader`        | functions, structs, uniforms (as properties), constants       |
| Godot scenes and resources | `.tscn`, `.tres`, `.godot` | `godot_resource` | scene nodes by `name`, resource references by `id` |
| SQL        | `.sql`                         | `sql`             | tables, views, materialized views, indexes, functions, triggers, types |
| YAML       | `.yaml`, `.yml`                | `yaml`            | collection-valued keys, qualified by their path               |
| JSON       | `.json`                        | `json`            | collection-valued keys, qualified by their path               |
| Go         | `.go`                          | `go`              | types, functions, methods, constants                          |
| Terraform  | `.tf`, `.tfvars`               | `terraform`       | variable and resource blocks                                  |
| Rust       | `.rs`                          | `rust`            | structs, enums, functions, constants                          |
| C          | `.c`, `.h`                     | `c`               | preprocessor constants, structs, functions                    |
| C++        | `.cc`, `.cpp`, `.cxx`, `.hh`, `.hpp`, `.hxx` | `cpp` | classes, methods, functions                                  |
| Lua        | `.lua`                         | `lua`             | functions                                                     |
| Kotlin     | `.kt`, `.kts`                  | `kotlin`          | classes (including interfaces and enum classes), objects, functions, methods, type aliases, constants |
| Swift      | `.swift`                       | `swift`           | classes (including structs and enums), interfaces (protocols), functions, methods, constructors, properties, enum cases |
| Zig        | `.zig`                         | `zig`             | functions, constants, struct fields (as properties)           |
| XML        | `.xml`                         | `xml`             | elements with nested elements, qualified by their path        |
| Svelte     | `.svelte`                      | `svelte`          | `<script>` and `<style>` sections (script contents are not parsed into symbols) |
| Vue        | `.vue`                         | `vue`             | `<template>`, `<script>`, and `<style>` sections (script contents are not parsed into symbols) |
| Prisma     | `.prisma`                      | `prisma`          | models (as records) with their fields, enums, `datasource` and `generator` blocks; `type` and `view` blocks are not parsed by the packaged grammar and stay searchable as fallback text |

Nested declarations are qualified by their enclosing scope in every language, so a C# method
indexes as `Outer.Inner.Work` and a Compose service port list as `services.web.ports`.

The kinds above name what is extracted, not always the `kind` recorded against it. A C# destructor
is recorded as a `method`, under the type's own name — `~Catalog` indexes as `Catalog.Catalog`,
the same symbol as the constructor — because the grammar names it with the type identifier alone.
Filter on `method` to reach either.

YAML and JSON deliberately extract only keys whose value is a mapping/object or a
sequence/array. Making a symbol of every scalar leaf would turn one large configuration file into
thousands of one-line chunks; scalars still reach the index inside the enclosing key's chunk.
SQL `CREATE PROCEDURE` is not extracted, because the bundled SQL grammar does not parse it.

Godot scene and resource files name only some of their sections: `[gd_scene]`, `[gd_resource]`,
`[resource]`, `[connection]`, and the sections of a `project.godot` carry neither a `name` nor an
`id`, so they reach the index as searchable text rather than as symbols.

The scanner respects Git's complete standard ignore stack: root and nested `.gitignore` files,
`.git/info/exclude`, and the configured global excludes file. It also excludes symlinks, binary
files, files over 1 MiB, build outputs, virtual environments, dependency directories, and Godot's
own `.godot` asset cache — a `project.godot` file is still indexed. That 1 MiB cap is what
usually keeps a large generated `package-lock.json` or similar out of the index; exclude it through
`scan.exclude` if a smaller one is not worth indexing.

Existing project markers whose `scan.include` still holds an older default list are upgraded to the
current one at runtime, so a project created before a language was supported picks it up without
being re-initialized. A customized `scan.include` list is never rewritten — add a `**/*<ext>`
pattern for each extension in the table above that you want (for example `**/*.kt`, `**/*.swift`,
`**/*.svelte`, `**/*.prisma`) explicitly.

With the default `scan.include` list a file is indexed when its own extension is one of the
supported extensions in exactly that lower-case spelling: `app.js` is indexed, `APP.JS` is reported
as `unsupported`, and the name of the directory it sits in never matters. (Earlier versions
evaluated the default list as gitignore patterns, where `**/*.js` also matches everything below a
directory named like `chart.js/`, so an upper-case `chart.js/Legacy.JS` used to be indexed; it no
longer is.) A customized list is still evaluated with full gitignore semantics, so add a pattern
such as `**/*.JS` there to index upper-case extensions.

## Branch-aware indexing

Only the checked-out working tree is ever indexed. Git metadata and commit objects may be consulted
to identify the active selector and changed paths, but content from a ref that is not checked out
is never indexed; a branch or detached commit becomes visible when Git switches the working tree
to it.

Each registered checkout retains index slots keyed by the resolved selector, and every project-scoped operation
resolves the active slot before it reads or writes storage:

- An attached or unborn branch selects its slot by the full symbolic ref, such as
  `refs/heads/main`. An unborn branch keeps the same slot through its first commit.
- A detached HEAD selects its slot by the full commit OID, so checking out the same commit again
  reuses its cache. These slots are cached exactly like branch slots.
- A non-Git directory — and a checkout whose Git probe failed or timed out — selects one
  checkout-local workspace slot, so a transient Git failure serves the workspace slot instead of
  mutating a known branch slot's data.
- Linked worktrees get fully separate slot sets per checkout, because each can have different
  dirty files, untracked files, sparse-checkout rules, and worktree-local configuration. A project
  registered inside a subdirectory of the worktree keys its slots by that prefix as well.

The slot is a separate physical Lance partition, and activation is cheap. Switching back to a
selector whose slot is cached and was indexed at exactly the current HEAD of a clean checkout is
immediate: no source scan, no parsing, no embedding. Commits, dirty files, untracked files, and
resets reuse the same slot and validate it incrementally:

- A commit on the current branch runs `git diff --name-only` between the slot's indexed HEAD and
  the new HEAD and re-hashes exactly those paths — a same-size, same-mtime content change can no
  longer hide behind the metadata fast path. Unchanged content is still neither parsed nor
  embedded.
- Dirty and untracked paths are always content-hash validated, whatever their size and mtime.
- A reset, or a branch name reused at a different commit, reuses the slot but forces validation;
  a diff that cannot be computed (a rewritten history, for example) falls back to validating every
  path.

Each index mode handles a switch within its existing rules:

- Lazy mode activates an unseen selector as a pending, empty slot, and the first project-scoped
  query starts its build and waits within the MCP response budget, reporting progress while it does.
  If still pending, it returns `INDEX_BUSY`. A pending slot never falls back to
  or serves results from the previously active selector.
- Eager mode treats a selector transition as a change even when filesystem watcher events were
  coalesced or missed, because status compares the slot's indexed HEAD with the checkout's HEAD.
- Manual mode exposes the pending or stale same-selector slot through `project_status` without
  automatically indexing it. Direct searches can read a stale active-selector slot, never a
  different selector's slot.

A switch while work is in flight is detected, not guessed through: an index run captures the Git
selector and HEAD before scanning and verifies both before committing, discarding staged rows and
returning a retryable `REPOSITORY_CHANGED` error when they moved, so no mixed-generation index is
ever published. A query that observes the checkout change mid-flight re-resolves and retries once,
then returns `REPOSITORY_CHANGED` after a second transition. A chunk ID from an inactive slot
returns `CHUNK_NOT_FOUND`, and a reference cursor carried across a switch returns `STALE_CURSOR`.

Retained slots are bounded by least-recently-used eviction:

```bash
export CODE_INDEXING_BRANCH_CACHE_LIMIT=4   # per project, 1–32; counts the active slot
```

Eviction runs during storage maintenance (the scheduled daily pass, an explicit
`index_storage_maintenance`, or `syndex storage vacuum --execute`), ordered by last use.
It never removes the active slot, a slot being indexed, or a slot with pending crash recovery, so the
durable slot count can temporarily exceed the limit — a failed first build does not destroy a usable
cached slot. `remove_project` deletes every slot, partition, and pointer of the project while leaving
the local marker.

An installation from before branch awareness migrates conservatively: a non-Git registration
adopts its existing partition as the workspace slot and keeps working without a rebuild, while a
Git registration keeps the old partition as an unscoped legacy slot that no selector serves, so
the first query on any selector performs one fresh build into that selector's own slot.

`project_status` reports the active selector and slot (abridged):

```console
$ syndex status
{
  "active_slot_id": "8cca8ea14be11b16ca366add8d72edb7d2fdf2a78739f2877481d60204d9b7f8",
  "branch_build_pending": false,
  "chunk_count": 1,
  "file_count": 1,
  "git_clean": true,
  "git_head": "eb2114a9ca75549316e8ecc2fa21b4b04cdfc86d",
  "git_probe": "git",
  "git_selector_kind": "ref",
  "git_selector_value": "refs/heads/main",
  "state": "ready",
  ...
}
```

`git_probe` is one of `git`, `not_git`, `unavailable`, `timeout`, or `invalid`; `git_clean` is
`null` when cleanliness could not be determined; `branch_build_pending` is true while the active
slot still needs its first build or a HEAD-advancing validation. `index_storage_status` lists every
retained slot with its selector, active flag, state, indexed HEAD, last-use timestamp, and physical
bytes, and sums them into the project and installation totals (abridged):

```console
$ syndex storage status
{
  "schema_version": 2,
  "projects": [
    {
      "project": { "name": "repo", ... },
      "slots": [
        {
          "slot_id": "a65f028ec4908fdac1c064772429f58f136b96eaaf1bd2aa8969b3b3f631dcc4",
          "selector_kind": "ref",
          "selector_value": "refs/heads/feature/refunds",
          "active": false,
          "state": "ready",
          "indexed_head": "7e9023276f5677d26a5ec7f67f7e84f10c7efc9f",
          "indexed_clean": true,
          "physical_bytes": 85469,
          ...
        },
        {
          "slot_id": "8cca8ea14be11b16ca366add8d72edb7d2fdf2a78739f2877481d60204d9b7f8",
          "selector_kind": "ref",
          "selector_value": "refs/heads/main",
          "active": true,
          "state": "ready",
          ...
        }
      ],
      ...
    }
  ],
  "physical_bytes_total": 280116,
  ...
}
```

## Multi-project search

For deliberate cross-repository debugging, call `list_projects` first, choose the related
registrations, then call `search_across_projects` with at least two project IDs, unique names, or
paths. Selection is required: the dedicated tool has no `all_projects` switch, and aliases must
resolve to at least two distinct projects. It returns one globally ranked hit list with
`project_id` and `project_name` on every result.

`languages`, `paths`, `kinds`, and `limit` apply across the complete selected scope rather than
once per repository. Path globs are gitignore-style and relative to each project root. `*` and `?` never
cross `/`; `**` as a whole segment spans zero or more directories, so `**/*.py` includes a
top-level `top.py` and `src/**` is everything under `src`. A pattern containing `/` is anchored at
the project root (`src/*` matches only direct children of `src`, not `vendor/x/src/y.py`); a
pattern without one (`*.py`, `conftest.py`) matches at any depth. A plain path with no wildcard
matches that file or everything under that directory (`src/pkg`). Empty and absolute patterns are
rejected with `INVALID_FILTER`. Patterns are translated into the index scan itself, so a filtered
search finds matches that rank below the unfiltered result window instead of returning an empty
result.

`search_code` remains compatible: it still defaults to the active project, accepts an explicit
list of project IDs/names/paths, and supports `all_projects=true` when searching every registration
is intentional.

`remove_project` deletes only central index data. It never removes source files or the local
`.ci-mcp` marker.

## Storage and offline operation

Platform-specific user data and cache locations are selected with `platformdirs`. Override them
when needed:

```bash
export CODE_INDEXING_DATA_DIR=/path/to/index-data
export CODE_INDEXING_CACHE_DIR=/path/to/model-cache
export CODE_INDEXING_OFFLINE=1
```

Indexing uses a spawned embedding worker with an adaptive ceiling of 25% of physical RAM, clamped
to 1–2 GiB and reduced further to retain 512 MiB of currently available RAM for the system.
Configure it with:

```bash
export CODE_INDEXING_EMBED_MEMORY_MB=1536   # CODE_INDEXING_INDEX_MEMORY_MB is the older name and still works
export CODE_INDEXING_EMBED_BATCH_SIZE=auto  # auto, or 1–256
export CODE_INDEXING_EMBED_MAX_TOKENS=1024  # 256–8192
export CODE_INDEXING_EMBED_OVERLAP_TOKENS=64
export CODE_INDEXING_EMBED_THREADS=2
export CODE_INDEXING_EMBED_CPU_ARENA=0
export CODE_INDEXING_VECTOR_INDEX=exact     # exact, or hnsw
export CODE_INDEXING_VECTOR_STORAGE=float16 # float16, or float32
export CODE_INDEXING_PARSE_WORKERS=auto     # auto, or 1-16; 1 keeps parsing in-process
export CODE_INDEXING_AUTO_MAINTENANCE=1     # 0 disables scheduled daily compaction and version cleanup
export CODE_INDEXING_VERSION_RETENTION_HOURS=24 # keep old Lance versions for 24h before verified cleanup (min: 1)
```

The ceiling covers indexing memory: the embedding worker, the parse workers' share of the budget,
plus any growth in the host process while indexing runs. Parser workers divide the remaining
ceiling instead of each receiving the whole of it, with the per-worker estimate as a floor. Memory
the host already held when the worker started — the daemon's query model and open Lance datasets —
is not charged to the budget, so a warm daemon can still index. `IndexReport` reports both the
budget and the true combined peak, plus a scan/parse/embed/commit duration split. If the platform
refuses to start parser workers, indexing logs a warning and continues in-process rather than
failing the run.

`CODE_INDEXING_VECTOR_INDEX` selects the vector search strategy. `exact` (the default) scans every
vector without an index: a full cosine scan of the 56k-chunk measurement index costs about 6 ms,
roughly a fortieth of the tool call around it, so there is nothing to approximate at the sizes
measured. `hnsw` builds an `IVF_HNSW_SQ` index once a partition holds 20,000 chunks and is meant
for indexes well past that. When it is on, searches run with the measured accuracy settings
(`ef=100` plus a refine pass over the stored vectors), which hold recall@10 at 0.999 against exact
search at every size benchmarked; without them the quantised index loses about 13% of the top ten.

Microbatches are bounded by three things at once: the item count above, the token budget per window,
and the padded matrix `item_count × longest_padded_tokens`, which is what a batch actually
materializes. That last budget scales with `CODE_INDEXING_EMBED_MEMORY_MB` — it is memory charged to the
same ceiling — floored so a single longest window always forms a batch and capped at eight times the
2 GiB reference, because padding cost is quadratic in the widest member and nothing has been
measured past that.

A batch that overruns the ceiling is halved and retried, and the size that survived is adopted for
the rest of that run — otherwise every group after it asks for the size that just overran and pays
the same retries again — and written to the probe cache so the next run starts there rather than
rediscovering the same limit. `model status` reports that size as `"reduced"` rather than
`"measured"`, so a machine pinned low by one bad run says so. An explicit `CODE_INDEXING_EMBED_BATCH_SIZE`
overrides it outright.

The same applies to a batch that takes the worker down with it rather than tripping the ceiling,
which is what a device allocation failure usually looks like: the sizes measured below it still
stand, so the backend is calibrated rather than left unmeasured. Only the memory ceiling has a
setting behind it, so only that case recommends one.

### Embedding backends

Acceleration targets passage indexing only. The query model stays in the serving process on CPU, so
a search never waits on a worker spawning or a model loading onto a device.

```bash
export CODE_INDEXING_EMBED_ACCELERATOR=auto  # auto, cpu, cuda, mlx, webgpu, vulkan, coreml
export CODE_INDEXING_EMBED_STRICT=0          # 1 disables the CPU fallback and the crossover
export CODE_INDEXING_EMBED_CROSSOVER=auto    # auto, off, or a character count
export CODE_INDEXING_EMBED_CALIBRATE=1       # 0 declines the one-time measurement
```

`auto` selects the best backend that has passed its promotion gates *and* that this installation
actually offers. CUDA and MLX are promoted to automatic selection; WebGPU and Vulkan are
experimental, and Core ML stays manual-only. Naming a backend explicitly overrides its stability,
and is how one earns the benchmark evidence its own promotion needs.

Promotion makes CUDA *eligible*, not present. `auto` still resolves to CPU on a machine where the
installer never prepared it, which is every machine without a supported NVIDIA driver.

The locked installation matrix is:

| Backend | Installer support | Pinned runtime | Low-level route | Selection |
| --- | --- | --- | --- | --- |
| CPU | Python 3.12/3.13 on every supported OS | ONNX Runtime 1.24+ | CPU | automatic fallback |
| CUDA | Linux x86-64 or Windows x86-64; NVIDIA driver 525.60+ or 527.41+ | ONNX Runtime GPU 1.22–1.24, CUDA 12, cuDNN 9 | CUDA | automatic |
| MLX | macOS 14+ Apple Silicon | MLX 0.32.0 | Metal | automatic |
| WebGPU | macOS 14+ Apple Silicon, Linux x86-64 with glibc 2.27+, or Windows x86-64 | ONNX Runtime 1.24.4 + WebGPU plugin 0.1.0 | Metal, Vulkan, or D3D12/Vulkan | experimental, explicit only |
| Vulkan | Linux x86-64 or Windows x86-64 | ONNX Runtime 1.24.4 + WebGPU plugin 0.1.0 | Dawn Vulkan | experimental, explicit only |
| Core ML | macOS, when the serving runtime exposes it | serving CPU environment | Core ML | manual only |

An unsupported explicit MLX or Vulkan request reports CPU and says why rather than silently choosing
a different GPU backend. WebGPU and Vulkan are not considered by `auto` while experimental.

MLX is the designated Metal path on Apple Silicon, executing weights and activations in float16 while
performing `<|im_end|>` last-token pooling and L2 normalization in float32. Cosine similarity to CPU
float32 vectors stays above 0.999998 with identical top-5 and top-10 retrieval rankings. Stored and
returned vectors are float32 across every backend.

#### The accelerator environment

`onnxruntime` and `onnxruntime-gpu` own the same `onnxruntime` import, and the pinned WebGPU/Vulkan
plugin build pins its own core `onnxruntime` version, so none can share an environment. The serving
environment is therefore pinned to the `cpu` extra — it embeds queries in-process and is what every
accelerator falls back to — and an accelerator gets a second locked environment of its own under the
install directory, sharing the same model cache. All four runtime extras (`cpu`, `cuda`, `webgpu`,
`mlx`) are resolved from one lockfile that declares them mutually exclusive.

The installer prepares that environment and records it at `accelerator.json` in the runtime data
directory. It is written only after a real inference passes in the environment it describes:
detection nominates a backend, and only the probe confirms one. The record is re-checked on every
start — a missing interpreter or a server upgraded past the Python the environment was built for
retires it with a reason rather than being repaired, since repairing it would mean installing
something while serving.

Every ONNX backend (`cpu`, `cuda`, `webgpu`, `vulkan`, `coreml`) runs through the project-owned
direct ONNX embedding module (`direct_onnx`). It downloads the official `codefuse-ai/F2LLM-v2-160M`
snapshot (`model.safetensors`), builds and caches a local self-contained float32 ONNX graph at
`<cache>/models/onnx/<revision>-f2llm-v1-f32.onnx` once per snapshot revision, applies dynamic
right-padding, asymmetric query instruction prompting, `<|im_end|>` last-token pooling, float32
normalization, and 640-vector output, and reports the providers the session actually resolved.

MLX cannot execute ONNX directly, so it reproduces the same `codefuse-ai/F2LLM-v2-160M` Qwen3
architecture in MLX over weights extracted from the same `model.safetensors` snapshot, narrowed to
float16. The tokenizer, last-token pooling, float32 normalization, and 640-vector shape match the
direct ONNX path, and the configuration and every tensor name and shape are checked on load, so an
artifact whose graph moved fails rather than returning vectors that no longer retrieve. The one-time
conversion is written to `<cache>/models/mlx/<revision>-f2llm-v3-f16.safetensors` and memory-mapped
afterwards; conversions left by superseded revisions or earlier layouts are deleted when the current
one is written.

The MLX worker reuses temporary buffers across microbatches. Its allocator cache target is
1/32 of the effective memory ceiling, capped at 128 MiB. Actual retained memory can
temporarily exceed that target. The parent still supervises worker RSS, and worker exit
releases all retained buffers.

A passage worker for an accelerator runs from that environment's own interpreter, dialling back to
the serving process over an authenticated local socket. `multiprocessing` cannot cross that
boundary: `spawn` hands the child the parent's `sys.path`, so the accelerator interpreter would
start up and then import the serving environment's CPU runtime. Everything above the handshake —
the command protocol, the memory ceiling, the batch retries, the CPU fallback — is the same for
both kinds of worker.

That socket is a Unix socket in a private directory, or a loopback port on Windows, which has no
filesystem permissions to lean on. One deadline covers connecting *and* authenticating, and a peer
that fails either is dropped so the wait can go on — so no other local process can take the slot
the worker needs, or hold a start-up open by connecting and going quiet.

Passage embedding runs in a disposable worker that is torn down after indexing, releasing VRAM or
unified memory. Before any real content reaches an accelerator, the worker loads the model and runs
a minimum-batch inference, and the parent checks that the vectors are the right width, finite, and
normalised. A backend that fails to load, silently falls back to a different execution provider,
returns unusable vectors, overruns the memory ceiling, or dies mid-run is terminated, and the
chunks it had not committed are re-embedded on CPU. Chunks are committed per file only after they
are fully embedded, so a worker failure cannot publish an incomplete file. The run can still fail
if its fallback backend also fails.

The parent memory baseline is captured before extraction and shared with workers started later.
Extraction checks that budget as chunks and structural records are produced. Model initialization,
request transmission, and complete response reads are supervised, with a 120-second worker request
deadline. Microbatch packing counts the complete tokenized model input, including repeated context
and special tokens; content-offset telemetry remains separate.

The ceiling is measured as host resident memory, which on unified memory covers the accelerator too.
A discrete GPU's VRAM is not visible to it, so exhausting a graphics card surfaces as a worker that
died rather than as a budget that was exceeded — both fall back to CPU, but only one names a number.

`CODE_INDEXING_EMBED_STRICT=1` refuses that fallback and raises `BACKEND_UNAVAILABLE` instead, for callers
who would rather fail than index at CPU speed without noticing. An `auto` selection that settles on
CPU is not a fallback and is unaffected.

Successful probes are cached under the cache directory, keyed by model artifact, execution
provider, ONNX Runtime version, OS/architecture, and device — so any of those moving invalidates
the record rather than vouching for a backend that no longer works. The driver version comes from
the installer's record, so a driver upgrade retires the verdict recorded under the old one. A cached
probe skips the inference but never the model load, which is what proves the provider still
initialises on this boot — so a driver change that breaks a provider outright still surfaces as a
failed load.

A backend that fails is not retried for the life of the process. Only successes are cached, so
without that a long-lived daemon would reload a dead accelerator onto the device before every
index run.

#### When the accelerator is worth starting

A prepared accelerator is not worth using for every run. Starting one means spawning an interpreter,
loading the model onto a device, and verifying it — which a re-index of a single edited file cannot
repay. So the first run that verifies a backend also measures it, through the ordinary embedding
path, at a ladder of batch sizes against a synthetic code-shaped corpus. It measures CPU the same
way at the same time, because the decision is a comparison and a comparison needs both sides. Both
results go in the probe cache, under the same key as the probe: model artifact, accelerator,
provider, runtime version, platform, device, and driver. Anything moving re-measures.

Two policies then have a cost each — `L_cpu + n/R_cpu` for staying on CPU and `L_accel + n/R_accel`
for using the accelerator — and they meet at

```text
crossover = (L_accel - L_cpu) / (1/R_cpu - 1/R_accel)
```

characters of candidate text. What the accelerator has to earn back is the difference between the
two loads, not its whole load: staying on CPU spawns a worker and loads a model too. On unified
memory the accelerator often loads *faster* — an M4 Pro maps the converted MLX weights in 370 ms
against 655 ms for the CPU ONNX graph — so the crossover is zero and it starts immediately.

Where there is a crossover, the run begins on CPU and switches to the accelerator on the request
that carries it past the threshold, counting the request in hand so the one group large enough to
justify the device is not itself sent to CPU. Deciding this late costs at most one model load on a
run that turns out to be large, and saves the same load on one that turns out to be small; the
pipeline streams, so the size of a run is not known until it is over. The run that does the
measuring also embeds at the size it just measured, rather than at the one its plan was built with
before the sweep existed.

An accelerator measured no faster than CPU has no crossover at all and is never started. That is
reported as no threshold rather than as a very large one — `crossover_characters` is `null` in both
`model status` and `IndexReport`, and the run says the backend measured no faster than CPU instead
of naming a size it stayed below.

A deferral is not a fallback. `fallback_count` stays at zero, no `embedding_fallback_reason` is set,
and the process is not pinned to CPU the way a real degradation pins it — the next run decides again
from its own size. `IndexReport` carries `embedded_characters`, `embedding_crossover_characters`, and
`embedding_selection_reason`, so a run that stayed on CPU because it was small reads differently from
one that fell back because something broke.

`CODE_INDEXING_EMBED_CROSSOVER=off` starts the accelerator on the first chunk, which is what every release
before this one did; a character count pins the threshold. `CODE_INDEXING_EMBED_CALIBRATE=0` declines the
measurement, leaving both the batch size and the crossover unmeasured.

`CODE_INDEXING_EMBED_STRICT=1` turns the crossover off too. Strict mode is for a caller who would rather
fail than quietly index at CPU speed, and a deferral is exactly that — quiet CPU indexing that no
degradation reports and that strict mode could not refuse, because nothing failed.

Measurement never installs, downloads, or changes anything: it embeds through a worker that is
already running and writes one JSON file under the cache directory. The sweep runs on the worker
the run will go on to use, so what it embedded, the retries it provoked, and the ceiling it walked
up to are put back afterwards: they are measurement, not work the run did, and an `IndexReport` that
counted them would describe a failure that never happened. The CPU reference is measured last of
all, once the accelerator's worker has been retired, so the two models are never resident against
the same ceiling at the same time.

`syndex model status` reports the whole resolution without loading or probing anything:

```console
$ syndex model status
{
  "accelerator_characters_per_second": null,
  "accelerator_environment": null,
  "accelerator_load_ms": null,
  "accelerator_prepared": null,
  "available_providers": ["CoreMLExecutionProvider", "AzureExecutionProvider", "CPUExecutionProvider"],
  "batch_calibration": "default",
  "batch_size": 1,
  "cpu_characters_per_second": null,
  "crossover_characters": null,
  "device": "cpu",
  "dimension": 640,
  "driver_version": "",
  "embedding_model": "codefuse-ai/F2LLM-v2-160M",
  "execution_provider": "CPUExecutionProvider",
  "fallback_reason": "no accelerator is prepared and eligible on this machine; reinstall with --accelerator to prepare one, or set CODE_INDEXING_EMBED_ACCELERATOR to force a backend this installation already offers",
  "precision": "float32",
  "probe_cache_state": "not-applicable",
  "recommended_override": null,
  "requested_accelerator": "auto",
  "resolved_accelerator": "cpu",
  "runtime_version": "1.27.0",
  "stability": "automatic",
  "strict": false
}
```

`accelerator_environment` names the interpreter passage embedding will run in when that is not
this process's own, and `accelerator_prepared` names what the installer prepared, whether or not
selection chose it.

The measured fields are null until a run has verified and measured an accelerator on this machine.
`crossover_characters` is null both before measurement and when the accelerator never overtakes CPU
at any size — the two are distinguished by `accelerator_characters_per_second` being present.
`recommended_override` names the one setting change the measurements argue for, when they argue for
one: `CODE_INDEXING_EMBED_ACCELERATOR=cpu` for an accelerator that lost, or `CODE_INDEXING_EMBED_MEMORY_MB` for a
batch size a ceiling overrun pinned down. It stays null the rest of the time rather than offering
advice nothing measured.

If installation reports a fallback, rerun the explicit installer command to see the build/probe
reason, then use `syndex model status` to distinguish the requested backend, prepared
environment, resolved provider, probe state, and fallback reason. Native provider failures never
trigger a package install or driver change in the server; the installer removes a failed
environment before CPU is reported.

`IndexReport` carries `embedding_backend`, `embedding_fallback_reason`, and `fallback_count`, so a
run that started on an accelerator and finished on CPU says so rather than merely being slow.
`embedding_backend` is where the work actually happened, which is not always what selection named: a
run below the crossover reports `cpu` with an `embedding_selection_reason` and no fallback.

The embedding model, tokenizer, pooling, normalisation, and vector dimension are the same on every
backend, and execution provider and precision are diagnostic metadata rather than part of index
compatibility — switching backends never requires a reindex.

### Token-bounded chunks

Sequence length, not character count, drives embedding memory: attention is quadratic in tokens.
The same 4,096 characters cost wildly different amounts depending on how densely they tokenize —
ordinary source is ~984 tokens, a minified line ~2,157 — and embedding the latter as one sequence
adds ~1,172 MiB of resident memory against ~266 MiB for the same characters split into windows.

Every chunk is therefore windowed to at most `CODE_INDEXING_EMBED_MAX_TOKENS` tokens with
`CODE_INDEXING_EMBED_OVERLAP_TOKENS` of overlap before it reaches the model, and each window is stored as
its own chunk with its own byte and line offsets. Ordinary code is unaffected: a 1,024-token budget
is roughly 4,096 characters of source, so chunks that already fit stay whole and unchanged.
`IndexReport` carries `embedded_segments`, `embedded_tokens`, `embedding_retries`, and
`token_windowing` so a run's shape is visible without re-running it.

When a batch does trip the ceiling, the worker is replaced and the batch retried at half the
microbatch size (4 → 2 → 1) before the error surfaces. Window boundaries come only from the
tokenization, so a retry re-derives identical chunks.

Extraction is linear in file size and in definition count. Each Tree-sitter query is compiled once
per language per process, and the definition and newline indexes are built once per file. A
definition-dense generated file near the 1 MiB scan cap — 699 KB, 16,384 definitions — extracts in
well under a second; earlier releases took roughly 31 seconds on the same shape because those
indexes were rebuilt per definition.

### Measured throughput

`CODE_INDEXING_EMBED_BATCH_SIZE` resolves to 1 on CPU. Measured with
`scripts/benchmark_index_memory.py` on Apple Silicon macOS against a 1.0 MiB, 6,330-chunk
dense-Python corpus at `CODE_INDEXING_EMBED_MEMORY_MB=2048`:

| `CODE_INDEXING_EMBED_BATCH_SIZE` | Wall clock | Chunks/s | Peak worker RSS |
| ------------------------- | ---------- | -------- | --------------- |
| 1 (default)               | 147.0 s    | 44.8     | 1,415 MiB       |
| 2                         | 136.2 s    | 48.7     | 1,419 MiB       |
| 4                         | 130.4 s    | 50.9     | 1,427 MiB       |
| 8                         | 126.7 s    | 52.5     | 1,451 MiB       |

Batch size 8 buys 17% throughput for 36 MiB more resident memory — not enough to justify spending
headroom that the worst-case file shape already needs. Embedding dominates: 141 s of the 147 s at
batch size 1. Plan for roughly **45 chunks per second**, and remember that in the default lazy mode
the first `search_code` call starts that work and returns `INDEX_BUSY` if its wait exceeds 10 seconds.
On a large repository prefer
`CODE_INDEXING_INDEX_MODE=eager` (index during tool listing and monitor later changes) or
`CODE_INDEXING_INDEX_MODE=manual` with an explicit `syndex index`, so no query blocks on
a cold index.

### Single-line and generated files

A single-line source file near the 1 MiB scan cap — a bundled or minified artifact — used to drive
the embedding worker past every ceiling measured (2048, 3072, and 4096 MiB alike) and abort the run
with `INDEX_RESOURCE_LIMIT`. Token-bounded windows fix that: the same file now indexes cleanly at
321/1,879/2,073 MiB parent/worker/combined against a 2,048 MiB ceiling.

Such files still cost time and index space for little retrieval value, so excluding them in
`.ci-mcp/project.toml` remains worthwhile:

```toml
[scan]
exclude = ["**/*.min.js", "**/*.bundle.js", "**/generated/**"]
```

A file that cannot be parsed, planned, or embedded is recorded as a per-file issue and skipped until
it changes. Environment failures — `MODEL_UNAVAILABLE`, `INDEX_RESOURCE_LIMIT`, and
`EMBEDDING_WORKER_FAILED` — are not attributable to a file, so they abort the run and surface to the
caller instead of silently leaving that file permanently unindexed.

`CODE_INDEXING_INDEX_EXECUTION=in-process` is a temporary diagnostic rollback. It does not enforce the
worker ceiling. `CODE_INDEXING_VECTOR_INDEX=hnsw` opts into approximate vector indexing with the
measured accuracy settings; `exact` stays the default because the flat scan it avoids is cheap at
every size measured so far.

All stdio adapters use the per-user daemon by default. Administrative commands are:

```bash
syndex daemon status
syndex daemon restart
syndex daemon stop
```

Set `CODE_INDEXING_BROKER=off` or run `serve --direct` to bypass it. The daemon authenticates over a
current-user-only local socket, starts under leader election, and exits after five idle minutes.
The socket lives under `XDG_RUNTIME_DIR` when set and the platform temporary directory otherwise;
the containing directory must be a real directory owned by the current user, or startup fails
rather than binding somewhere another user controls. The daemon publishes its socket location in
`daemon.endpoint` in the shared data directory, so clients can discover it even when their
`XDG_RUNTIME_DIR` or temporary-directory settings differ. Clients also check the conventional
Linux runtime and `/tmp` locations for older daemons that predate this record. Startup output goes
to `daemon.log` in the data directory; startup timeouts include the last connection error.

The daemon needs Unix domain sockets. Where they are unavailable — currently Windows — the default
`CODE_INDEXING_BROKER=auto` serves directly and logs a warning; an explicit `CODE_INDEXING_BROKER=on` fails with
`INVALID_CONFIGURATION` instead of being silently downgraded.

A daemon left running from a previous build is replaced automatically: every `ping` carries a build
identity derived from the installed code, and a mismatch is retired and restarted exactly like a
protocol mismatch, with no action needed. `syndex configure` restarts a running daemon
itself whenever it changes a setting the daemon reads at startup (indexing or embedding behavior,
the data or cache directory, offline mode); a change that only touches installer-only concerns, such
as the launcher's bin directory, leaves it running. `update` continues to restart it on every code
change, as before.

Storage schema v2 keeps a registry plus one flat `projects/` directory of LanceDB partitions, one
per index slot — the active branch, commit, workspace, or legacy partition — with `project_slots`
and `active_slots` registry tables mapping each logical project to its slots and current active
slot. On first upgrade from v1, the old global store is moved to a timestamped
`lancedb-v1-backup-*` directory and projects are rebuilt lazily from source. Old chunk rows are
never copied, which repairs duplicate chunk IDs.

With `CODE_INDEXING_OFFLINE=1`, Syndex will not download a missing model and returns
`MODEL_UNAVAILABLE` instead. Source code, embeddings, and search queries remain local; there is
no telemetry.

## Development

```bash
uv sync --all-groups --extra cpu --locked
uv run ruff format .                          # CI rejects unformatted code before any test runs
uv run ruff check .
uv run mypy src
uv run pytest -n auto --dist worksteal        # the exact CI invocation
uv run pytest --cov=code_indexing_mcp         # serial, with coverage
```

CI enforces `ruff format --check .`, `ruff check .`, `mypy src`, and the parallel `pytest` run, in that order.

A version bump in `src/code_indexing_mcp/__init__.py` must ship with a regenerated `uv.lock`
(`uv lock`), or every user's `update` fails at the locked sync; CI's `--locked` sync gates it.

To exercise the real model integration, provide a persistent cache directory and opt in:

```bash
CODE_INDEXING_MODEL_TEST_CACHE=/path/to/cache uv run pytest -m model
```

Dedicated MLX/WebGPU/MIGraphX runners can exercise the correctness and ≥1,000-chunk performance
gates against an installer-created accelerator record:

```bash
CODE_INDEXING_MODEL_TEST_CACHE=/path/to/cache \
CODE_INDEXING_ACCEL_ENV=/path/to/accelerator.json \
CODE_INDEXING_TEST_ACCELERATOR=mlx \
  uv run pytest -m accelerator
```

The gate requires row cosine similarity of at least 0.999, search top-k overlap of at least 99%,
and an end-to-end forced-index speedup of at least 1.25× before a backend can be considered for
automatic promotion.

MLX's own unit tests need MLX, which the serving environment does not have. They run in the `mlx`
extra's environment, and check the forward pass against an independent NumPy implementation of the
same graph:

```bash
uv run --extra mlx pytest tests/test_mlx_backend.py
```

The project intentionally excludes HTTP transports and custom embedding profiles.

### Adding a structural language

Supporting a new language for structural references and refactoring requires:
1. One row in `src/code_indexing_mcp/language_rules.py` (`LANGUAGE_RULES`), configuring node-type sets, reserved words, identifier validation, and import candidate resolution.
2. One handler entry in `_STRUCTURAL_RECORD_HANDLERS` in `src/code_indexing_mcp/extractor.py` pointing to the language's structural record extractor method, paired with its Tree-sitter reference query in `src/code_indexing_mcp/reference_queries/<language>.scm` (and definition query in `src/code_indexing_mcp/queries/<language>.scm` if not already present).
3. Representative test cases in `tests/test_language_rules.py`, `tests/test_extractor_equivalence.py`, `tests/test_references.py`, and `tests/test_refactors.py`.

## License

This project is licensed under the [MIT License](LICENSE).
