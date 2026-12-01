# Architecture

Flameox is a process-lifespan operation runtime with an optional immutable
evidence repository. It is not a workspace application and has no mutable
control plane. It coordinates maintained measurement and replay tools rather than replacing
profilers, providing hosted observability, or offering arbitrary commands, SQL, or source edits.
A feature belongs when it improves trustworthy collection, preservation, cross-evidence comparison,
experimental validity, or bounded drill-down. Custom measurement or replay machinery is justified
only when maintained tools cannot meet the evidence, safety, or reproducibility contract.

## Authority map

| Concern | Authority |
| --- | --- |
| Artifact location | Exact paths supplied by each analysis request |
| Target location | Exact absolute `cwd` supplied by each capture request |
| Available operations | Process-lifespan operation registry |
| In-progress work | Current MCP request and cancellation scope |
| Unpreserved output | Bounded session scratch |
| Completed preserved evidence | Immutable manifest in the user Flameox data directory |
| Native bytes | Content-addressed artifact bundle |
| Query view | Sorted manifest inventory pinned for one query |
| Analysis/storage limits | Startup defaults, lowerable per request |
| Workload time/RSS | Optional explicit target budget |
| Hypotheses and narrative | Agent-owned notes outside Flameox |

The runtime has no workspace identity and never searches parent directories. Analysis consumes
explicit absolute paths. Capture consumes a typed argv and explicit absolute working directory.
Neither is interpreted relative to server startup.

## Process model

Console retention and workload budgets are defined in
[storage and evidence](storage-and-evidence.md) and
[runtime safety](runtime-safety.md); those documents own their limits and failure semantics.

`AnalysisRuntime` owns the operation registry, subprocess broker, bounded scratch artifacts
(conversions and materialized evidence), and least-recently-used session analysis cache.
The MCP lifespan creates one runtime, exposes it through the SDK request context, and destroys its
scratch on shutdown. Evicting
a capture analysis removes its native session artifacts; a later preservation attempt reports that
the session handle expired. Long work stays inside the request that started it. Progress is reported
through the SDK context and cancellation unwinds the broker, including descendant cleanup.

MCP shared-state operations enter `AnalysisRuntime.run_in_request`, which owns a
task-group-joined worker thread and a per-runtime lock. The same boundary covers
capture admission/finalization and scratch bookkeeping. It keeps blocking readers
off the transport loop without allowing overlapping cache or protection-set
mutations. Capture subprocesses run outside the lock. Provider installation also
runs outside the state boundary. Final collector verification holds that boundary
until its thread settles, then publishes only if the preparation is still active.

`analysis_id` is a session handle. It is intentionally meaningless after
restart and can be passed to `preserve_evidence` or the bounded
`rescue_evidence` recovery operation. `evidence_id` is a
durable SHA-256 identity derived from the canonical manifest body.

Direct Python callers close the runtime after their requests settle. Closing expires its handles
and rescue receipts and releases its scratch. Further requests on the same runtime return
`SESSION_CLOSED`. Create another runtime pointed at the same repository to read durable evidence.
Closing during a serialized request, reserved capture, or provider preparation returns
`SESSION_BUSY`. Concurrent preparations retain scratch until the last one settles. Finish or
cancel the work and close again. A failed filesystem cleanup can also be retried.
The runtime completes shutdown only after it confirms that the scratch entry is absent.

## Package boundaries

- `runtime_contracts.py` owns public models and the operation/capture-provider registries.
- `runtime.py` owns bounded analysis, capture orchestration, scratch, and the session cache.
- `capture_plan.py` validates capture arguments, selects the request limits, and derives the
  execution schedule from the declared experiment.
- `providers/capture.py` owns provider commands and native output collection. Each invocation
  declares at most one output root. Collection settles that root as captured, missing, or rejected.
- `providers/availability.py` owns installation and workload requirements.
- `providers/trace_export.py` owns native trace export selection, arguments, and accepted output layouts.
  The runtime stages an export in a fresh directory and admits it to the session cache after validation.
- `repository.py` owns lazy repository creation, validation, publication,
  source selection and layout, inventory queries, and immutable evidence inspection.
- `evidence_models.py` owns typed persisted document shapes and membership invariants;
  `source_files.py` owns shared native-source identities, hashing, and bounded copying.
- `adapters/json_preview.py` owns the streaming JSON preview projection.
- `adapters/json_events.py` distinguishes literal object keys from array locations for native
  streaming parsers.
- `execution.py` and `command_binding.py` own executable binding, subprocess
  limits, cancellation, output bounds, and descendant cleanup.
- `mcp/server.py` and `cli.py` are thin projections over the same runtime.
- Provider adapters accept resolved explicit inputs and return typed evidence;
  they do not discover source trees or publish evidence.
- `providers/benchmark_comparison.py` owns pooled-mean comparison of aggregated
  benchmark series. Native readers retain ownership of their identity fields,
  sample decoding, and aggregation; the shared comparison does not add or
  discard identity fields.

DuckDB may be used in memory for bounded aggregation. It is never a durable
catalog. Flameox production code must not create or depend on SQLite state.

## Operation boundary

One registry entry owns an operation descriptor, strict argument model, accepted formats,
capture/analysis semantics, and model-visible selection guidance. MCP projects a named analysis
tool for each operation and a named capture tool for each capturable operation. Their typed
schemas flatten operation fields into top-level arguments; capture tools nest only the typed
provider choice and its provider-specific fields under `provider`. This makes the question being
asked explicit in the tool name while keeping one task name throughout runtime, CLI, MCP, and evidence.
`flameox mcp inspect` lists these names, and `--tool TOOL_NAME` shows the corresponding
direct schemas and examples.

Capture-provider contracts supply typed fields for each compatible capture tool; the tool schema
advertises them and CLI operation inspection can show examples. Admission checks them before
execution. Missing packages, executables, permissions, versions, or platforms do not
change the catalog; the attempted tool returns typed remediation. The CLI setup command or MCP
`prepare_providers` tool resolves dependencies according to where they execute. CLI setup prepares
the complete version-pinned server environment. MCP preparation can activate a pinned standalone
py-spy collector in the existing session; server-import dependencies are checked against the active
release's complete requested dependency contract. Neither creates project state nor owns a durable
operation or provider inventory. Host profilers, drivers, and permissions remain external.
`providers/preparation.py` owns bounded preparation and verified session executable bindings;
transports do not infer readiness from installation receipts.

Request validation is also a normalization boundary. Runtime admission constructs the typed
operation and provider models once; execution, provenance, limitations, and result descriptions
must consume those validated models. They must not reinterpret truthiness or coercible values from
the caller's original mapping after admission.

Direct capture is trusted local execution, not containment. Typed argv prevents
shell interpretation, while the broker provides process-group cleanup, bounded
output, timeouts, resource observation, and exact collector and workload executable identities.
Those bounds do not provide
a network sandbox or neutralize the target program's own external side effects. MCP effect
annotations are discovery and confirmation hints, not authorization controls.
