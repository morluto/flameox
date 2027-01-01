# Interfaces

CLI and MCP are thin transports over `AnalysisRuntime`. They do not own storage,
provider behavior, or lifecycle state.

## MCP catalog

The low-level Python MCP SDK server owns protocol initialization, framing, transports, progress,
and MCP types. A declarative Flameox tool registry projects strict input and output schemas and
dispatches thin handlers over the shared `AnalysisRuntime`; Flameox does not implement a custom MCP
protocol. Analysis tools are read-only and idempotent. Capture tools execute typed argv and carry
effect annotations. Lifecycle tools prepare providers or manage immutable evidence.

The operation registry supplies analysis task names; capturable operations also expose
`capture_and_` tools with the same task name. Lifecycle tools are `prepare_providers`,
`preserve_evidence`, `rescue_evidence`, `query_evidence`, and `inspect_evidence`.
All inspection modes return the same `instructions` as MCP initialization.
Use `flameox mcp inspect` for the current catalog and annotations, `--tool TOOL_NAME` for one
tool's exact input/output schemas, examples, and provider fields, or `--full` for all schemas.
There are no gateway tools, opaque operation selectors, or aliases.
CLI results omit process-local `analysis_id` because it cannot survive command exit.
An unsupported declared artifact format returns the operation's accepted formats before decoding.

`rescue_evidence` accepts one live session analysis and an agent-selected explicit absolute path
below an existing parent to a distinct new directory outside the configured repository and
session scratch. It stages the normal immutable evidence
format beside that destination, publishes it with a filesystem rename that requires the
destination to remain unoccupied, and returns the `FLAMEOX_DATA_DIR` restart/reconnect handoff. It does not repair or modify the configured repository,
change the active runtime store, release the session handle, or make the alternate store available to
the active server. Repeating the same rescue request during the live session validates the published
evidence and returns the original handoff, including its next page while the rescue receipt is
retained, even after eviction of the original analysis. If the directory has moved, retrying can republish
the same immutable episode while its inputs and analysis are still available. Publication follows ordinary
local filesystem path semantics; Flameox does not impose a workspace or repository-root policy on
the selected parent. If another operation occupies the destination before publication, rescue
returns `INVALID_INPUT` and keeps the occupied path intact.

The one-shot CLI mirrors this lifecycle with `analyze --rescue-to ABSOLUTE_PATH` and
`capture --rescue-to ABSOLUTE_PATH`. It requires a destination that does not exist and preflights
its parent before decoding or executing the workload, then returns the same rescue handoff in
`rescued`. The `--preserve` and `--rescue-to` options are mutually exclusive so the publication
destination is unambiguous.

If a filesystem outage prevents resolving the parent or checking the selected entry,
preflight and live rescue report `REPOSITORY_IO_FAILURE`.

Each analysis tool exposes `sources`, its operation-specific typed fields, optional `continuation`,
`limits`, and `page_size` at the top level. Each capture tool exposes `target`, a discriminated `provider`
object with `kind` and that collector's typed fields, operation-specific fields, `preserve`,
`limits`, and `page_size`; only operations with multi-source analysis expose `experiment`. No request wrapper,
opaque `options` bag, or operation selector appears in MCP arguments. Strict validation applies
source cardinality, format compatibility, provider compatibility, and experiment support against
the domain registries before runtime execution. Invalid combinations use Flameox's structured
failure contract, not raw Pydantic diagnostics. Operation-specific schemas are part of
`tools/list`, with optional CLI discovery for compact views.

Trace-window bounds accept exact integers or canonical decimal strings from zero through
`9223372036854775807` nanoseconds; the exclusive end must be positive and greater than the start.
Epoch timestamps beyond JSON's interoperable integer range are preserved and returned in replay
arguments as exact decimal strings. Native readers receive integer bounds without rounding.

Both tool families accept typed `limits` that can lower the server's input-byte, traversal, worker,
process-output, memory, and provenance ceilings. Omitted limits inherit server policy. `page_size`
is shorthand for `limits.max_rows`; when both are supplied, they must agree. Continuation handoffs
carry the effective limits so exact replay retains the original bounds. Field descriptions are
part of the public MCP contract. Shared source, target, provider,
and experiment descriptions are declared on their owning Pydantic models so CLI validation,
runtime validation, and every generated operation tool use the same semantics. Transport-only
fields such as continuations and preservation handles are described at the MCP boundary.

Capture tools execute the target once by default. When present, `experiment` contains cases, blocks,
seed, metric, estimand, threshold, and an optional oracle. Experiment-capable requests also accept
null. There is no separate execution-mode field. Experiment behavior and interpretation are defined
in [investigations and evidence quality](investigations.md).

Every tool returns its complete bounded JSON result inline in a text block and keeps the same
result in `structuredContent`. Content-only clients receive evidence rows, execution provenance,
coverage, limitations, and exact continuation or recovery actions directly, without reading a
separate manifest first. Preserved results return an evidence ID for later inspection or replay.

Failures likewise return their complete structured details inline and in `structuredContent`.
Capture-complete failures are ordinary typed product states, not error-side-channel data. A
`partial` result keeps its analysis handle, typed capture executions, aggregate and workload
status, analysis failure, and executable recovery action at the top level. Already-preserved
captures inspect their existing evidence directly; unpreserved captures offer preservation first.
Recovery offers saved-input reanalysis only when native analysis inputs were retained. A failure's
`details.analysis_source_count` distinguishes replayable inputs from diagnostics-only captures,
which require fixing the collector before a new capture.
Workload failures remain observed evidence. `retryable` and `unavailable` are also composable
non-error states;
invalid requests, terminal infrastructure failures, and failures with no trustworthy result set
`isError=true`. Pages are selected by row count; complete rows, execution provenance, and
continuation arguments are returned without a response-byte ceiling or a second compaction pass.

SDK cache hints mark the static tool catalog as public for one hour when the negotiated protocol
supports them.

For analysis and capture results, `next_page` contains the exact named analysis tool and complete
arguments for the next call. It includes ordered live path sources or preserved evidence sources,
operation-specific fields, page size, and continuation. Callers do not reconstruct state from
prose. Capture continuation always names the corresponding analysis tool and reads captured native
artifacts; it never reruns the workload. `query_evidence` pagination instead names `query_evidence`
and returns its exact next query arguments. Preserving a live paginated analysis may release its
scratch paths, so `preserve_evidence` returns a refreshed evidence-backed `next_page` that
supersedes the earlier live-path handoff. `rescue_evidence` does the same for the alternate store
that becomes active after reconnecting. Subsequent pages retain the admitted evidence selectors.

For example, a bounded artifact preview uses a named tool and flattened arguments:

```json
{
  "sources": [
    {"kind": "path", "path": "/absolute/path/to/output.log", "format": "text"}
  ],
  "text_fragment_chars": 1024,
  "page_size": 100
}
```

If the response is partial, do not copy its continuation token into a newly assembled request.
Submit `next_page.tool` with `next_page.arguments` unchanged. This preserves source order, typed
analysis fields, identity checks, and the original page size.

Each operation declaration also owns its accepted source cardinality. The named tool's `sources`
schema carries that exact range before resolving paths or starting capture. Single-artifact
summaries require exactly one source, comparison operations require at least two, and only
intentional aggregations accept a larger bounded collection.
CPU and allocation rankings accept multiple sources only for V8 CPU and heap profiles,
respectively. An explicit conflicting format fails before file access. Omitted formats and
preserved evidence selectors are checked when resolved.

Operation-specific fields appear directly at the tool's top level, defaulting according to the
shared operation model. An operation may require fields such as the start and end bounds for
`inspect_trace_window`; transport validation returns their field paths and accepted values where
applicable. Unknown fields are rejected, and pstats CPU metrics use a closed vocabulary in the
tool schema. Its path-source `format` field enumerates the operation's accepted formats.
An incompatible declared format returns a typed validation failure before path resolution or
provider decoding. When omitted, the runtime detects the format where it is unambiguous.

For example, a single Nsight Compute capture for kernel metrics has this argument shape:

```json
{
  "target": {
    "argv": ["python", "kernel.py"],
    "cwd": "/absolute/path/to/project"
  },
  "provider": {"kind": "nsight-compute", "launch_count": 1},
  "preserve": true
}
```

Analysis and capture remain separate tools even when they return the same evidence envelope. MCP
annotations describe a whole tool, so combining read-only artifact analysis and target execution
behind a mode flag would conceal a material effect change. Provider choice stays inside each capture
tool because it is a typed implementation choice for one evidence question. Its schema enumerates
compatible provider kinds and their exact fields; admission rejects incompatible
operation/provider pairs before execution.

`inspect_evidence` accepts an exact `evidence_id` and returns a validated, redacted projection of
its canonical manifest inline. It includes ordered `analysis_sources`, logical source selectors,
artifact identities, coverage, and capture/analysis status. For experiments,
`body.capture_request.paired_comparisons` recomputes paired wall-time estimates from the
validated receipts with the current estimator. The baseline and candidate fields reference
zero-based declaration positions, matching each execution’s `case_index`. Case names remain
private. These descriptive estimates do not establish semantic equivalence. Pass `analysis_sources` unchanged to a
named analysis tool to replay native artifacts. If the original input set exceeds the request limit,
`analysis_sources` is empty. Choose a bounded subset from `logical_sources`. The projection omits argv, environment values,
working directories, and host paths. The local CLI `evidence show` command is the explicit
full-provenance view. Missing or corrupt evidence uses the ordinary structured tool-failure contract.

MCP exposes no resources, resource templates, evidence URIs, or resource-link content blocks.

Every tool advertises a compact output schema for its stable result envelope. Provider-specific
metrics and rows remain open JSON values. Success uses structured content directly, without an
`ok/result/error` wrapper. Tool failures set `isError=true` and carry a stable code, message,
retryability, optional field path and accepted values, and a typed next action. The low-level
adapter validates requests itself so malformed arguments also use this structured result contract.

Failure messages and details are protocol data. MCP handlers project typed `RuntimeFailure` values
but never serialize arbitrary exception text: filesystem exceptions may contain host paths, and
dependency exceptions may contain argv or environment-derived values. Unexpected failures use a
stable operation-specific summary; cancellation remains a control path and is re-raised.

`prepare_providers` and capture tools are open-world. Preparation uses request-owned bounded
subprocesses and an overall deadline; cancellation settles the installer and its descendants.
py-spy is prepared as a pinned standalone collector and becomes available in the same live session.
Bindings are activated only after the complete request succeeds, including any server preparation;
failure, timeout, or cancellation leaves prior session bindings unchanged. Preparation forwards
the safe uv controls `UV_OFFLINE`, `UV_CACHE_DIR`, `UV_PYTHON_DOWNLOADS`, and `UV_NO_CONFIG`.
Repeating preparation reuses its verified binding without installation. The returned launcher still
names the complete requested server provider set; preparing another provider does not remove
existing session bindings. No durable provider inventory, project state, or job is created.

Server-import requirements are compared with the active release, its advertised extras, and
installed dependency versions. Distribution metadata, the prepared server's version output, and the
PATH CLI advisory use Python package version equality, so equivalent spellings such as `1.2` and
`1.2.0` identify the same release. The launcher retains its exact version pin.
A release missing the requested extra has unknown activation status. An unreadable requirement
or dependency version leaves readiness unknown unless a required dependency is known to be
missing or incompatible. Dependency order does not change that decision.
`activation_status` is `ready`, `restart_required`, `unknown`, or `not_applicable`. `next_action` is
null for ready or host-only requests. Otherwise `reconnect_mcp` explicitly says whether reconnection
is required or conditional and tells the caller to preserve needed session analyses first. The launcher
retains the current server’s startup ceilings when changing its provider environment. An
unknown identity does not establish a required restart. A prepared server environment is verified
with its version command; preparation does not replace active imports.

Managed IDs remain `aiperf`, `memray`, `otlp`, `perfetto`, `py-spy`, and `torch`. External host tools,
drivers, permissions, and workload-interpreter requirements are reported separately and remain
unverified by preparation. Both structured results and inline text carry those handoffs. No
system package manager or privilege elevation is invoked. Perfetto still requires an externally
installed Trace Processor. The deadline defaults to 1,800 seconds and accepts 1 through 3,600;
MCP preparation failures use bounded path-free diagnostics, while CLI setup retains local stderr.

## Sources and limits

The strict source union is:

```text
PathSource     {kind: "path", path, format?, producer?, expected_sha256?}
EvidenceSource {kind: "evidence", evidence_id, artifact_selector?}
```

Continuations are opaque integrity cursors bound to the request and exact input
digests. They contain no authority, credentials, or artifact data and are not
an authentication boundary: a caller already authorized to submit the analysis
can choose which of its rows to request. They can cross process boundaries when their immutable
inputs remain available, so an analysis of explicit paths can resume in a later CLI invocation.
`flameox analyze OPERATION --evidence EVIDENCE_ID` loads a preserved record's ordered analysis sources
directly. Tokens bind ordered content digests, formats,
producer identities, arguments, and limits, independently of storage paths and publication roles.
Provider analyses also bind the ordered projection to the continuation. If replay produces
different rows or metadata from the same native bytes, the continuation returns
`MISSING_OR_CHANGED_INPUT`. Older provider tokens that lack a required projection digest return
`INVALID_INPUT`. Start a fresh analysis to obtain a new page sequence.
Paginated CLI analysis returns an executable `next_page.argv` for its explicit paths or evidence
record. After preserving a CLI capture, execute the same field. A rescued handoff also includes
the exact `next_page.environment` needed to open its alternate evidence store. An unpreserved CLI capture
sets continuation to null and reports the exact preservation or rescue rerun because its scratch is
released at exit. Scratch can be released immediately after preserved evidence is available.
A changed input cannot reuse a continuation. A successful preview page verifies the admitted
bytes, including the part of a file beyond the returned rows. Replacing a file after admission
returns `MISSING_OR_CHANGED_INPUT`. Parquet is read from a verified
private copy because its decoder seeks within the file. Preview `offset` counts logical rows: text
lines, JSONL
records, CSV data records, Parquet records, and projected JSON entries. JSONL and native pytest
and observation streams split at LF (including CRLF). A carriage return inside a record is JSON
whitespace between tokens. Parquet map values appear as ordered arrays of
key/value pairs, preserving repeated keys and null values.
Parquet times of day and timestamps stored at nanosecond precision retain all nine fractional
digits in generic previews and Nsight table rows. A timezone-aware timestamp includes its offset, including seconds for historical time zones.
Legacy INT96 timestamps must fit the signed 64-bit nanosecond range. The reader checks the
whole second independently and reports a decoding failure if the two resolutions disagree. Nanosecond durations use signed decimal strings counting nanoseconds. Null durations remain null.

For oversized text lines, `preview_artifact` accepts the top-level
`text_fragment_chars` field (1–4,096 decoded characters per fragment). It requires text sources,
counts fragments instead of lines, and is bound into continuation identity. Start a fresh page when
switching modes. Fragment rows preserve line and fragment positions; decoding replaces invalid
UTF-8, so fragments are not byte-exact slices. Each row has one-based `line`, zero-based `fragment`,
`text`, and `line_terminated`, which is true only when that fragment ends in LF. LF and CR are
retained; a final line without LF remains unterminated even at end-of-file. Original native bytes
remain unchanged. The reader uses bounded line reads.

JSON preview traverses the document once in document order. A root array yields its elements;
a root scalar yields one value row. At the root object, arrays yield section rows, scalar fields
yield key/value rows, and nested objects yield key/type summaries. Object keys are literal strings,
so a key containing a dot is not confused with a nested path. Pagination can stop before the end
of the document; only a complete preview has validated JSON through end-of-file.
Native row fields named `input_sha256`, or `section` in JSON section rows, remain under
`value` when they collide with preview metadata. CSV requires UTF-8, distinct headers, matching record widths and complete quoted fields.
Blank data records have zero fields. Newlines and escaped quotes inside a quoted field belong to that field. Preview rows use the same canonical
value projection as typed providers: integers outside the interoperable JSON range and nonfinite
native numeric values become strings before inline output or preservation. Native JSON parser
limits still apply; YAJL can replace unpaired escaped surrogates during JSON decoding, while
JSONL rejects invalid Unicode. Native bytes remain authoritative.

Decoded offsets must be integers within the available bounded population. Negative offsets and
offsets at or beyond the end fail with `INVALID_INPUT`; they never use Python slicing semantics or
produce empty complete evidence.

A missing native stack or partial source document can leave coverage incomplete after all
available rows were returned. In that case `truncation` and `continuation` are both null, and
`limitations` identifies the missing evidence.

Projection providers may expose a bounded prefix when their native reader cannot
resume safely. Such results keep `coverage.complete=false`, identify
`truncation.reason=provider_limit`, and do not emit a continuation after the last
retrievable row. A continuation therefore always names a consumable next page;
it never promises access beyond a provider's declared projection bound. Callers can narrow the
semantic query or reduce a recapture in that terminal case; preservation cannot recover rows the
provider never returned.

For NVBench, `summarize_benchmarks` accepts `nvbench_series` (`sample_times` or
`sample_freqs`) and a zero-based `nvbench_offset` within that selection across inputs.
An explicit offset must identify a sample. Follow ordinary continuations within the current window. At `provider_limit`, start
another summary with the same inputs and selection, setting `nvbench_offset` to
`next_nvbench_offset` from the metrics. For example, a 1,438-sample capture with
a first window of 1,001 rows resumes with `{"nvbench_offset":1001}`. Use preserved
evidence or pin each input digest across these separate requests.
`measurement_count` and `sample_counts` describe all native samples. Coverage counts
the remaining selection, and `projected_sample_counts` covers the bounded window
across all its pages. The reader validates every sidecar even for excluded samples.

CLI capture takes the target as a positional argv after `--`; unknown Flameox options before
that separator are rejected. Paths are resolved and validated by the runtime, so missing or
cyclic paths and malformed preview artifacts produce typed failures. `--format` applies only to
path inputs; combining it with `--evidence` is rejected because preserved sources retain their format.

Requests may lower analysis row limits, decoder timeout and RSS limits, process-output limits, and
durable-provenance limits. Before starting a workload, capture budgets for the terminal receipt
of each scheduled execution, including its command, console metadata, and any semantic oracle.
Diagnostic text uses the remaining space. Requests cannot raise server limits.

`query_evidence` returns 1-200 manifests per page. Its cursor is bound to both the immutable
inventory snapshot and the original filters; callers resume by repeating those filters unchanged.
Creation bounds accept timezone-aware RFC3339 timestamps exactly representable in microseconds. Their UTC instants determine the order, including
when local clocks repeat an hour.
The upper bound must be at least the lower bound. Advertised JSON Schema types are enforced before execution, including rejection of
numeric strings and booleans for integer fields, except the explicit decimal-string form of
trace-window bounds. Integral JSON numbers such as `2.0` remain valid.

## Capture

Capture console retention and preservation semantics are defined in
[storage and evidence](storage-and-evidence.md). MCP and CLI expose the same
`target.console_output` choice (`diagnostics` by default or `full`).

A direct target contains an argv array, an existing absolute cwd, and at most 32 bounded environment
overrides after experiment-case overrides are merged. Provider fields appear directly beside
`provider.kind` inside that capture tool's discriminated provider object; operation fields appear
directly at the tool's top level. The runtime models remain the validation authority, and admission
validates those projected typed fields before execution. Shell command strings are not accepted.

`target.budget` controls workload execution independently of analysis limits:

```json
{"budget": {"timeout_seconds": 600, "max_memory_bytes": 8589934592}}
```

Both fields default to null. The workload budget's scope, observations, and limits are described in
[runtime safety](runtime-safety.md).

Provider output formats are compared with the requested operation before scratch allocation or
execution. Statically incompatible pairs fail with the declared formats and compatible capture
providers. Capture then binds every real invocation, resolves the cwd and executables, and validates
aggregate scratch and durable provenance capacity before allocating one request-owned scratch
directory or starting a workload. There is no separate plan or preflight authority: the operation
validates and executes the same bound invocations.

Callers may request preservation as part of capture. Once native collection succeeds, requested
preservation publishes the native artifacts even if immediate analysis fails; the result then
reports separate capture execution state and a typed `analysis_failure`. An analysis failure is
never converted into empty successful evidence.

An `experiment` runs 2–16 cases across 1–100 blocks. Flameox evaluates
`wall_time_ns` with a paired `median_difference` or `mean_difference`. The result's estimate and
classification are descriptive. Eligible process timings remain available when artifact analysis
fails. Experiment limits and interpretation are defined in
[investigations and evidence quality](investigations.md). Work remains owned by this request and
supports progress and cancellation.

Capture `outcome` is computed from every execution and retains exact success/failure counts.
MCP error classification consumes that outcome, and every execution record remains available in
the structured result. Each execution identifies whether `returncode` belongs to the workload or
collector, retains separate collector and workload executable SHA-256 identities, and leaves
`workload_returncode` null for wrapped captures. Exit ownership is declared by each invocation
builder: self-reporting workloads retain their observed exit even when they use a provider other
than `direct`. Capture and oracle return codes preserve normal exit statuses and negative POSIX
signal numbers. A null return code means the broker had no termination status to report.
A usable profile does not prove workload success. When retained, preserved stdout, stderr, and profiles
are individually selectable from `inspect_evidence`.
The first declared case is the baseline. A case inherits the target argv when it omits `argv`, and
its environment overrides the target environment. Each block randomizes case order from the
declared seed. The semantic oracle runs after every successful capture in that case environment;
`FLAMEOX_CAPTURE_STDOUT` and `FLAMEOX_CAPTURE_STDERR` identify the invoked capture process's
console files. Wrapping collectors such as pyperf may emit summary-only console output. Use
workload-owned result files or another independent semantic check when that collector suppresses
workload output. A nonzero exit excludes the corresponding case-block observation from paired
comparison.

Comparison operations consume explicit artifacts; they do not capture their inputs. A caller captures
representative baseline and candidate summaries separately, preserves them when durable provenance
is needed, and supplies at least two sources with operation `compare_benchmarks`,
`compare_inference`, or `compare_kernel_validation`. For exactly two structured samples files with
declared blocks and work counters, use
[`compare_paired_metrics`](investigations.md#paired-native-metrics). Capture admission rejects these operations: experiment
capture reports the declared cases' effect but does not create the
case-grouped native inputs required by artifact comparison.

## Stable failure codes

The transport distinguishes invalid input, unavailable providers,
missing or changed input, unsupported format, decode failure, execution failure,
cancellation, limit exceeded, expired session analysis, missing evidence,
repository I/O failure, repository corruption, and unsupported repository
format. An unavailable managed provider identifies `prepare_providers` and the exact provider list
needed for a retry; an unavailable system provider returns external setup guidance.

## CLI

The command surface is:

```text
flameox setup
flameox update [--client CLIENT] [--version VERSION] [--check|--dry-run]
flameox mcp serve [--limits JSON]
flameox mcp inspect
flameox analyze OPERATION [PATH...] [OPTIONS]
flameox capture [OPTIONS] -- <argv...>
flameox evidence query|show|location
```

Analysis options include `--evidence`, `--arguments`, `--continuation`, `--limits`, and either
`--preserve` or `--rescue-to`. Capture requires `--provider` and accepts `--operation`, `--cwd`,
`--capture-arguments`, `--analysis-arguments`, `--console-output`, `--workload-budget`,
`--experiment`, `--limits`, and either `--preserve` or `--rescue-to`.
Every object in a JSON option must have unique member names, including nested experiment cases.

`--limits` validates the existing `RequestLimits` JSON contract and sets startup
bounds for analysis and storage in that invocation. Its `timeout_seconds` and
`max_memory_bytes` protect conversions and analysis workers, not capture targets.
For example, `flameox capture --workload-budget
'{"max_memory_bytes":8589934592}' ...` requests an 8 GiB workload process-tree
budget without changing decoder protection. Unspecified analysis limits retain
their defaults and hard contract
maxima still apply. MCP tools accept `limits` to lower these ceilings and `page_size` to lower the
row bound. A rejected request receives all exceeded ceilings in one `details.safe_retry` mapping.
Raising a server ceiling requires restart or reconnect with new `--limits`. Embedded servers and
runtimes capture their startup ceilings at construction. Python callers can edit the supplied
`RequestLimits` or a copy read from `runtime.limits` for a new instance.
No workspace configuration is created.
Paginated `flameox evidence query` output also carries an executable `next_page.argv` with the
original filters, page size, and snapshot-bound cursor.

`setup` detects supported coding agents and uses one multi-select prompt to choose which global MCP
client configurations to update. Detection labels choices without preselecting them. Interactive
setup shows the resolved paths and launcher and asks before preparing dependencies or writing files;
`--yes` approves explicit selections. Prompts require terminal input, output, and stderr, and JSON
mode stays non-interactive. It preserves unrelated JSON or TOML content and writes stdio
configuration that launches the exact running Flameox release through `uvx` on Python 3.12.
Changed clients must restart or reconnect. Non-interactive setup requires explicit `--client`
targets or `--all`; `--yes` never converts detection into consent, and `--dry-run` reports the exact
paths and actions without mutation. Repeated `--provider` options declare the complete Python
provider set for the exact version-pinned uvx environment used by the saved launcher.
Setup, detection, and update follow nonempty `CLAUDE_CONFIG_DIR`, `CODEX_HOME`, and `GEMINI_CLI_HOME`
overrides. OpenCode follows `OPENCODE_CONFIG_DIR`, then `OPENCODE_CONFIG`, then the global directory
under `XDG_CONFIG_HOME` (default `~/.config`). Within a selected directory, an existing
`opencode.jsonc` wins over `opencode.json`; the global directory also admits `config.json`.
An OpenCode lookup failure stops selection. The next candidate is considered when the earlier
entry is absent.
Setup writes the same server entry to these user-scope files, following the clients' own
configuration directories and the overrides noted below. Each client below uses `mcpServers` unless
noted.

| `--client` | Harness | File | Entry and overrides |
| --- | --- | --- | --- |
| `claude` (`claude_code`) | Claude Code | `~/.claude.json` | `CLAUDE_CONFIG_DIR` |
| `claude_desktop` | Claude Desktop | macOS `~/Library/Application Support/Claude/claude_desktop_config.json`; Linux `$XDG_CONFIG_HOME/Claude/…`; Windows `%APPDATA%\Claude\…` | Windows MSIX installs read a package-private copy; naming it refuses, and `--all` and a bare `update` skip it |
| `cursor` | Cursor | `~/.cursor/mcp.json` | |
| `opencode` | OpenCode | see above | `mcp` section, `type: local` command array |
| `codex` | Codex | `~/.codex/config.toml` | `[mcp_servers]` table; `CODEX_HOME` |
| `gemini` (`gemini_cli`) | Gemini CLI | `~/.gemini/settings.json` | `GEMINI_CLI_HOME` |
| `antigravity` | Google Antigravity | `~/.gemini/config/mcp_config.json` | |
| `copilot_cli` (`github-copilot`) | GitHub Copilot | `~/.copilot/mcp-config.json` | `type: stdio`; new entries get `tools: ["*"]`; `COPILOT_HOME` |
| `vscode` (`vscode_local`) | VS Code Local harness | `Code/User/mcp.json` in the editor's user directory | `servers` section with `type: stdio`; JSONC; absolute `VSCODE_PORTABLE`, `VSCODE_APPDATA` |
| `windsurf`, `devin` | Windsurf Cascade, Devin | `$XDG_CONFIG_HOME/devin/mcp_config.json` (`%APPDATA%\devin\…` on Windows) | One shared file; selecting both is one write |
| `qwen_code` | Qwen Code | `~/.qwen/settings.json` | `QWEN_HOME` with `~` expansion |
| `kimi` | Kimi Code | `~/.kimi-code/mcp.json` | `KIMI_CODE_HOME` |
| `droid` | Factory Droid | `~/.factory/mcp.json` | `FACTORY_HOME_OVERRIDE` replaces the home |
| `qoder` | Qoder | `~/.qoder/settings.json` | `QODER_CONFIG_DIR` |
| `trae` | Trae | `Trae/User/mcp.json` in the editor's user directory | |
| `codebuddy`, `workbuddy` | CodeBuddy, WorkBuddy | `~/.codebuddy/mcp.json`, `~/.workbuddy/mcp.json` | |
| `commandcode` | Command Code | `~/.commandcode/mcp.json` | JSONC; `transport: stdio`; new entries get `enabled: true` |
| `grok_build` | Grok Build | `~/.grok/config.toml` | `[mcp_servers]` table; `GROK_HOME` |

Defaults such as Copilot's `tools` and Command Code's `enabled` are written only to a new
registration, so a later restriction or disable by the user survives setup and update.
Editor user directories follow `%APPDATA%` on Windows, `~/Library/Application Support` on macOS, and
`$XDG_CONFIG_HOME` (default `~/.config`) elsewhere.

Setup and update bind the selected file and its resolved parent when planning. Publication
reports a conflict if client precedence or the resolved parent changes by the final check.
Relative override paths are relative to the setup/update working directory. Parent traversal follows
the native filesystem when choosing the configuration. These commands edit
the selected user configuration; they do not establish whether project or administrator policy
overrides that registration in a running client.
Setup and update check the transport of the active Flameox registration for all supported
clients. Move or remove a remote registration before configuring a local launcher under the same
name. The check recognizes the client-specific transport fields and both OpenCode layouts.
Setup and update use the client's document grammar when editing individual keys and values.
Strict JSON clients accept literal Unicode line and paragraph separators inside strings.
OpenCode JSON/JSONC files retain their comments and unrelated settings while setup creates or
updates the active registration. Setup and update recognize both `mcp.flameox` (V1) and
`mcp.servers.flameox` (V2). Fresh profiles use the V1-compatible form. A profile with both
registrations requires choosing one before setup or update. OpenCode JSONC accepts JSON5 whitespace, including U+FEFF between
tokens and its native numeric constants. Clients using strict JSON reject unquoted
`NaN`, `Infinity`, and `-Infinity` during setup and update planning. Ambiguous duplicate JSON or JSONC keys and configuration nesting beyond
parser limits are rejected before provider preparation or writes. Setup and update also validate
the saved Flameox environment during planning, including dry runs. Escaped Unicode characters in environment names
and values have the same meaning as their literal spellings. Unpaired surrogates and duplicate
names are rejected. Names must be nonempty strings
without `=` or NUL and values must be strings without NUL. This validation reports the configuration
path and omits the environment values.
`--timeout-seconds` accepts 1 through 3,600 and defaults to 1,800. Resolver,
download, and compatibility failures retain bounded local uvx stderr. Setup verifies the base
release even without optional providers. The release probe must return the planned version and
a list of extra names. Release discovery, collector receipts, and tool catalogs require unique
JSON object members. The catalog must contain at least one tool, and every entry must have a
nonempty name. Setup checks the original configuration bytes again after staging the replacement.
A plan for an absent file publishes only while that path remains absent, preserving a configuration
created by another writer. Setup and update serialize cooperating commands in each client
directory on the same host. A concurrent command reports the busy directory and can retry with a
fresh plan. Release preparation and dry runs take place before acquiring the publication lock.
Setup and update prepare each file in its own staging directory, verify its identity and bytes,
and recheck the locked directory before publication. On POSIX, staging,
publication, and cleanup use the open directory, so reusing its former path cannot redirect them.
Setup and update share the broker execution boundary, including
output limits and descendant cleanup. System and
vendor providers receive external installation guidance. Setup does not create a persistent global
tool, durable operation, project state, or MCP setup endpoint. Other CLI commands use the same
explicit paths, capture working directories, and user-level evidence store as MCP.
When another `flameox` executable on `PATH` reports a different version, setup emits a non-fatal
advisory in human and JSON output. It never upgrades or removes that independently managed CLI.

`update` upgrades a supported persistent CLI install when one owns the running package, then
changes existing setup-owned MCP registrations. Without `--client`, it targets every configured
Flameox client. Update skips clients without a `flameox` entry. A present entry must be a
launcher object. When MCP clients are in scope, update checks every selected configuration
before looking up the latest stable release on PyPI. `--version` selects an exact published
version, including prereleases and intentional rollback. Automatic
selection never downgrades a newer configured release or a newer CLI install. `--check` and
`--dry-run` report the planned CLI install command, paths, old versions, and planned
requirements without installing, preparing environments, or writing configuration.
An interrupted release lookup or HTTP 206 response stops the update before any changes
and suggests retrying or supplying an explicit `--version`. No startup or MCP request performs
a background update check. A CLI-only install can be updated when no MCP clients are configured;
an unmanaged copy still requires `flameox setup` first.

Before changing any pin, update prepares each selected release and provider-extra environment
through `uvx`, verifies its distribution version and advertised extras, and checks that its CLI
exposes a tool catalog. Preparation uses the subprocess broker's output, deadline, and descendant
cleanup bounds, with one overall
`--timeout-seconds` budget (1–3,600, default 1,800). Client-specific uv, proxy, certificate, home,
and cache environment settings participate in preparation. The latest-version check uses a
separate ten-second network timeout and a 1 MiB metadata bound; an explicit version skips it.
Named-index uv password/token environment variables cannot pass the broker's credential policy;
update rejects them explicitly with manual update guidance before changing pins.

Setup and updated launchers disable implicit uv configuration and source overrides, so project
`uv.toml` files cannot change their package resolution. Update recognizes the setup launcher ending
in `flameox mcp serve` with one optional `--limits JSON` or `--limits=JSON`. Before release lookup
or preparation it validates the startup limits, including unique fields, and rejects custom arguments.
Provider extras, client environment, disabled state, server limits, unrelated settings, and TOML/JSONC
comments are retained. Preparation failure leaves all client configurations unchanged; publication
checks for intervening configuration edits and replaces each file atomically. If selected clients
need different changes to the same file, select one at a time or use distinct configuration files. A planned file also cannot serve as a parent directory for
another selected file. Setup and update reject that conflict before writing. Multiple client
files are not one transaction: a later write failure can leave earlier clients updated.
Changed clients must restart or reconnect; running sessions continue on their current release.

When the running CLI is a `uv tool`, pipx, or `pip --user` install, `update` upgrades that
install to the selected release before changing MCP pins. It preserves uv extras, `--with`
requirements, and the receipt's Python version, then verifies the new executable with
`flameox --version`. Exact version pins are replaced with `uv tool install --force` or
`pipx install --force` so a new pin can be selected, including rollback with `--version`.
Both legacy requirement strings and structured uv index requirements are supported. Ambiguous
receipts, direct references in uv requirements and unreadable editable-install metadata leave
the installation unmanaged. A CLI install failure leaves MCP registrations unchanged. An editable checkout, `uvx` or
`npx` copy, project virtualenv, or system install is left unmanaged; update those copies
with the tool that owns them, or rerun `npx flameox@latest update`. pipx injected packages
are not preserved. Setup still never upgrades or removes an independently managed PATH CLI.
Updates do not mutate the evidence store. Published uvx environments pin the Flameox
release and requested extras, but do not use the repository's `uv.lock` to pin all transitive
dependencies. Rollback resolves the selected release again and does not promise identical
transitive dependency bytes.
