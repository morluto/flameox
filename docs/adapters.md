# Provider adapters

Adapters translate explicit native artifacts or staged capture outputs into
typed evidence blocks. They do not discover projects, open repositories,
publish evidence, install providers, or own job lifecycle.

## Registry contract

Each operation registry entry owns:

- the operation descriptor and canonical task name;
- accepted source modes and formats;
- a strict validation-equivalent argument model;
- compatibility rules derived from declared artifact formats;
- capture and analysis handlers;
- model-visible selection guidance, bounded examples, limits, overhead, and limitations.

One immutable capture-provider contract owns each provider's argument model, declared artifact
roles and formats, and selection description. Generated MCP schemas, pre-execution compatibility
checks, and capture argument validation consume that same contract so their format claims cannot
drift.

Adding or removing a format is complete only when these surfaces agree:

1. the operation's accepted formats;
2. the capture-provider contract and invocation builder, when capture is supported;
3. explicit-path suffix detection;
4. analysis dispatch into the provider or isolated worker;
5. generated MCP analysis and capture schemas;
6. the support table below.

Tests exercise explicit-path analysis and, when applicable, capture through the public runtime.
A parser or worker that is not reachable through a declared operation is either intentionally
internal and documented as such, or an incomplete registration—not latent support.

Operation tools remain discoverable when a provider is absent. Before dispatch, capture validates
typed arguments, declared format compatibility, and the selected executable or package binding.
Provider-specific version and resource checks run where implemented; there is no universal
permission or hardware preflight. Permissions, hardware availability, and target compatibility can
still fail when the upstream collector starts. Started attempts retain execution provenance.
An unavailable provider returns a typed result with either an exact `prepare_providers` retry
action or external host guidance.

## Evidence and capture support

SARIF analysis accepts an explicit absolute `source_root` in its options when the
report is exported outside the source tree. Paths and include/exclude filters are
normalized against that root without reading source contents. Outside-root paths,
traversal, remote URIs and unsupported URI bases remain rejected. If omitted, the
artifact's analysis directory remains the default; use an explicit root for replay. Relative
paths and file URIs accept percent escapes for literal percent signs, question marks, and number
signs in filenames. Malformed escapes and query or fragment delimiters invalidate that candidate.
The candidate table preserves numeric `provider_confidence` in [0, 1] and the native
SmokingGun labels `candidate`, `type-informed`, `verified` and `unknown`. Absent or null
confidence stays null. Other values invalidate the finding. Labels carry no numeric score.
Invalid findings make coverage incomplete even when sibling rows are usable. Intentional
path exclusions alone do not make coverage incomplete.
Source files may be absent. Symlink cycles and other path-resolution failures invalidate the
candidate or the declared root.
Each page resolves candidate paths against the current workspace. A continuation is rejected if a
change to the workspace changes the candidate rows, coverage, or diagnostics.

ROCprof capture enables kernel dispatch tracing by default. Disabling it requires enabling another trace domain.

The registry covers CPU profiles, memory profiles, benchmarks, inference
exports, execution traces, GPU launches and kernel metrics, correctness and
sanitizer failures, coverage, static candidates, and bounded generic previews.
Artifact analysis and typed capture are separate contracts:

| Evidence family | Explicit artifact analysis | Typed capture provider |
| --- | --- | --- |
| CPU profiles | Node/V8, cProfile/profile pstats, py-spy Speedscope, perf collapsed stacks, perf data | `node-cpu-profile`, `py-spy`, `perf` |
| CPU caller edges | cProfile/profile pstats, py-spy Speedscope | `py-spy` |
| Memory profiles | Memray, Node/V8 sampling heap profiles | `memray`, `node-heap-profile` |
| Benchmarks | pyperf, benchmark samples, PyTorch samples, NVBench | `pyperf`, `benchmark-samples`, `nvbench` |
| Execution traces | Perfetto/Chrome, PyTorch, OTLP, ROCprof PFTrace, xctrace, Nsight Systems | `torch-profiler`, `rocprofv3`, `xctrace`, `nsight-systems` |
| GPU and kernels | Nsight Systems, Nsight Compute, Compute Sanitizer, Triton, kernel validation | `nsight-systems`, `nsight-compute`, `compute-sanitizer`, `triton` |
| Reliability | pytest events, observations, coverage.py | `pytest`, `observations`, `coverage` |
| Static candidates | SARIF | — |
| Inference exports | AIPerf, vLLM, SGLang, Mooncake | — |
| Generic previews | JSON, JSONL, CSV, text, Parquet | `direct` process output |

An em dash means callers provide an explicit artifact path; it does not mean
the format is unsupported. The offline inference readers omit prompts,
generations, error text, endpoints, tools, payloads, and prefix-hash values. The AIPerf worker
verifies the complete native byte stream before returning a projection. After filling the row
budget, it scans remaining bytes for nonblank input in fixed-size chunks. The native line size
bound applies while looking for rows to project. The worker checks each encoded row against
the projection's byte budget before writing it.
AIPerf verifies the streamed projection before publishing it into an absent output path.
Projection storage failures report `IO_FAILURE`.
AIPerf and Memray require one valid installed reader version before loading the decoder.
Missing or invalid version metadata reports `UNAVAILABLE_CAPABILITY`. Storage errors while
reading that metadata report `IO_FAILURE`.

Pstats ranks integer call counts at native precision. On recursive cProfile edges, total calls
include every invocation and primitive calls exclude recursive re-entry. The standard-library
`profile` producer records only total calls for each caller edge. These edges report null
primitive counts and timings and sort after edges with a measured cumulative time, including
a measured zero. Function-level hotspot counts remain available from both producers.
Both pstats operations count negative timings across the whole profile before filtering or
limiting rows. The four metrics are `negative_function_self_time_count`,
`negative_function_cumulative_time_count`, `negative_edge_self_time_count` and
`negative_edge_cumulative_time_count`. A row can contribute to both of its time counts.
Any nonzero count adds a limitation. Check the clock and calibration before relying on
timing ranks. The reader preserves signed measurements and call counts. Untimed edges
and zero durations do not contribute.

Flameox requires a top-level `samples` array for V8 CPU and sampling heap rankings.
A CPU export may omit it, in which case sample counts are unavailable. An explicit
empty array reports zero samples even if CPU nodes carry `hitCount` metadata.

V8 CPU profiles must form a single connected call tree. The reader identifies its root from
child references, so the node array can be reordered. For pstats function and cProfile edge
measurements, primitive calls are a subset of total calls. An inconsistent pair invalidates the
profile before ranking or caller filtering.

Before Linux perf capture, Flameox checks the selected sampling frequency and call-graph
mode with the bound `perf record` and an isolated, empty Python command. It checks each
collector and environment once per request, discards the probe data and never changes
host policy. An explicit event-access denial stops capture before the workload starts.
Other collector diagnostics do not establish permission status. If a later failed capture
has no usable profile, Flameox recognizes event-access messages in retained stderr and
exposes `PERF_EVENT_ACCESS_DENIED` in the live failure and saved evidence inspection.
Empty files from a failed collector remain available without decoding. If a nonempty file
fails to decode, the failure retains both the decoder error and the collector diagnostic.
The message reports a collector diagnostic. It cannot establish the host's exact policy.

CPU hotspot metric selection applies only to pstats. Node, py-spy, and perf
captures reject an explicit metric before running the workload; omit it to use
the native fixed weight. Saved artifacts can be reanalyzed with corrected
arguments without rerunning capture.

V8 CPU and heap hotspot rows include their extracted function, file, frame identity,
symbolization state, and native zero-based line/column coordinates. Omitted coordinates
use `-1` for unavailable; explicitly exported zero remains a valid first line or column.
An empty function name displays as `(anonymous)` and retains its own frame identity when a
function is literally named `(anonymous)`. Frames aggregate repeated call paths from the same script. If a function, URL, line and column
match across different native script IDs, each script gets a separate row. A missing script ID
at that location remains unattributed to any specific script. Script-disambiguated frame IDs
are scoped to the artifact because a different V8 isolate can reuse a script ID. Unambiguous
URL-based frame IDs can still match across captures. Source maps are not resolved. CPU counts use exported sample node IDs rather than optional
`hitCount` metadata. Inclusive CPU counts sum call-tree occurrences and can repeat recursive
frames. Heap `sample_count` counts native allocation sample records per
frame, including records from multiple call-tree nodes with the same identity. `self_value`
and `inclusive_value` retain V8's allocation estimates, independently of sample counts. V8 and
SARIF extraction use literal object keys and distinct array locations; dotted keys cannot
impersonate native nodes, samples, or results. Malformed V8 child containers and duplicate
object fields fail decoding.
By default, Node capture uses Node's generated filenames, which include process and thread IDs,
so forked processes and profiled workers do not overwrite each other's output. Each CPU or heap
profile is preserved as a separate artifact with its original filename in the capture role.
Up to 32 profiles of the same V8 format can be ranked together; rows retain their `artifact_id`
and frame weights are not merged across profiles. Counts sum the admitted profiles, with a
`profile_count` metric for multiple inputs. This covers only processes and threads that emit
profiles with inherited flags; arbitrary descendants are not automatically profiled. Termination
can prevent Node from flushing a profile; completed files remain available from failed captures.
Native heap samples can reference nodes absent from the exported call tree. Those samples
remain in the total counts and estimated bytes, with separate `unresolved_sample_count` and
`unresolved_sampled_bytes` metrics, incomplete coverage, and an explicit attribution limitation.

Triton listener summaries count all malformed or unavailable records and retain the first four
distinct native unavailability messages. Unusable records and incomplete selections leave coverage
incomplete. Truncation describes only selections withheld by a page or provider row limit.

`inspect_triton_autotune` reads native `*.autotune.json` caches (`triton-cache`) emitted
by Triton's `cache_results=True`, and listener events. Listener rows retain the reported candidate
population, truncation flags, and nullable millisecond timings. A missing measurement or a
truncated timing vector leaves its mean unavailable and coverage incomplete.
Native timing values retain producer order, including positive-infinity sentinels;
they are not averaged as repeated samples. The best configuration is derived
using Triton's lexicographic comparison. The selected native candidate index distinguishes
rows with the same configuration digest. Native caches do not prove cache hits,
device identity, semantic correctness, or representative performance improvement.

The `inspect_triton_autotune` capture request uses Triton 3.7 in the declared workload interpreter.
It sets `TRITON_CACHE_AUTOTUNING=1` and a fresh request-owned `TRITON_CACHE_DIR`,
preserving the native cache bundle, including compilation artifacts. This is a
cold-cache tuning experiment, not a warm-cache benchmark. Kernels must already
use Triton's autotuner; Flameox does not invent configurations or patch kernels.
An emitted cache without autotune records produces an explicit analysis failure.
Pytest capture runs an explicit `python -m pytest` target with a request-bound,
bounded event plugin.
Capture checks that pytest 8.3 or newer is available in that exact workload
interpreter before invoking the collector; installing pytest in the server
interpreter alone does not satisfy this requirement.

`summarize_failures` scans the complete bounded pytest event artifact for aggregate outcomes, but its
table projects only failed, errored, interrupted, and unexecuted identities. The recorder uses
pytest’s final selection, so deselected tests do not appear as unexecuted. Each failed collection
report retains its collector identity and originating worker when recorded. xdist controller replays
do not add another failure. Both pytest projections reject malformed collection or test-phase
identities. Fixture inspection validates fixture, scope, worker, invocation and optional node
identities as UTF-8 text before ranking, including rows outside the result.
Test phases must identify setup, call, or teardown and report passed, failed, skipped,
or rerun. Subtest reports belong to the next enclosing phase for the same test and worker. A failed subtest makes that phase fail even if pytest reports it as passed. If recording ends before the enclosing report, the summary keeps the subtest failure or marks the phase incomplete. Captures made before subtest reports were labeled retain their original phase interpretation. Older records may omit the worker ID. Passing tests and skipped tests are summarized in the metrics.

Native event readers bound each line before parsing: 64 KiB for pytest and 16 KiB for SDK
observations. Observation imports share the SDK's label and value bounds: names and non-null phases
contain 1–200 characters, values nest at most eight levels, and each collection has at most 256
entries. Timestamps are integers, excluding booleans. Text must be valid Unicode encodable as UTF-8,
including labels and object keys. Non-finite values, invalid Unicode, excessive nesting, and
oversized records produce `DECODE_FAILURE`; they do not become successful evidence or CLI tracebacks.
The SDK and pytest recorder append only to regular files. They raise an I/O error for a terminal
symlink, FIFO, file replacement detected while opening the stream, or incomplete event write.

Support is honest rather than substitutive. A missing Trace Processor does not
turn a Perfetto request into a JSON preview; a missing `ncu` does not become an
empty kernel report.

Memray attributes selected allocation records to their recorded Python frames. Rankings use descending
inclusive bytes, descending self bytes and then frame ID, including at worker cutoffs. Records
without a Python stack contribute to native byte totals and mark frame attribution incomplete.
The native reader consumes a request-owned copy verified against the admitted size and digest.
The copy stays available until verified worker outputs have been read.
The metrics report both the number of these records and their bytes for the requested ranking.

For coverage.py, `line_count` and `arc_count` count distinct line and branch-arc observations
per file and measurement context. An arc executed under two contexts produces two rows carrying
their native context names. Rows from the default unnamed context use `null`. The counts cover
the full input when only a page of rows is returned. The reader opens a verified private copy
and the harness checks that the bytes are unchanged before admitting successful results.
Filesystem errors while preparing or verifying the private native copy report `IO_FAILURE`.
The Speedscope, NVBench, kernel, inference-export and reliability readers reject duplicate JSON
members. Streaming previews, SARIF and V8 CPU profiles check each object as its member names
arrive. These readers reject unpaired UTF-16 surrogate escapes in JSON keys and values.
Across open objects, the streaming reader
retains up to 65,536 names and object scopes and 1,048,576 characters of member names. Closing an
object releases its names. A document that exceeds either bound returns `LIMIT_EXCEEDED`.

Pytest and SDK observation projections finish verifying the admitted stream before
reporting an event decoding failure. Malformed admitted records produce a decode error.
A changed stream produces `MISSING_OR_CHANGED_INPUT`.

## Input and output ownership

perf script, Nsight Systems export, and xctrace export read verified private copies of the
admitted native inputs. Conversion outputs become reusable only after the staged input is
rechecked. Reuse takes a verified snapshot of the cached output. The admitted member inventory supplies
the file budget for copying and verifying each directory snapshot. When an admitted output has
changed or disappeared, the runtime discards it and rebuilds the conversion from native input.
Admission binds the converter bytes, invocation and target paths, and forwarded `PATH`.
Projection identity and conversion reuse use that same binding. The conversion key also
binds the native digest and kind, the working directory, and decoder ceilings.
Direct Nsight Systems Parquet analysis also uses a verified private directory
because its table readers seek.

Kernel validation, Triton and inference exports use the admitted length and digest when reading
native input. Small documents are decoded from verified byte snapshots. Streaming readers reach
verified EOF before their results are accepted. Triton cache directory rows use member order
from admission and verify each referenced cache against its member identity.

Speedscope, collapsed perf stacks, pytest reports, observations, and SARIF also read verified
native bytes. A partial SARIF projection can still retain usable rows when its native bytes
match the admitted input.

Handlers receive resolved paths, exact digests, explicit format/producer hints,
provider arguments, and effective limits. They return typed observed/derived
blocks, staged native outputs, coverage, truncation, and limitations. They never
look up runs or mutable records.

Semantic selection happens before bounding. A provider must filter for the requested projection
before applying row, byte, or worker limits, and `rows_observed`, `complete`, and truncation must
describe that same projected population. A bounded prefix of unrelated native rows is not evidence
that the requested activity is absent. OTLP time windows apply their span predicate before resource
and scope rows consume the normalization budget. Window queries skip spans with missing or
reversed timestamps and flag incomplete source coverage when they encounter one. Full summaries
retain those native spans for inspection. Only owning context for retained spans is emitted.
OTLP operation summaries group all timed spans by operation, kind, and status before ranking
by total duration. Integral mean durations retain exact nanoseconds, including values above the
JSON safe-integer range. Fractional means use floating point. Lifecycle summaries count all transitions and return the earliest transitions
across the trace. Resource, scope, and link rows consume only the inventory projection's row
budget. The native OTLP decoder and both summaries still run within worker resource limits.
Trace windows include instants at the start and exclude instants at the end. Positive-duration
spans and slices match when their intervals overlap. Perfetto counts matching rows before paging. The worker
verifies the length and digest of the native trace as it streams it to Trace Processor.
Trace Processor selection and its forwarded `PATH` are bound at admission. The worker
checks the admitted executable before launch, before accepting query results, and after a
startup or decode failure. A changed executable produces `MISSING_OR_CHANGED_INPUT`.
On POSIX the decoder joins the broker's process group. The worker connects to the
loopback listener opened by the decoder process family. It keeps using Perfetto's
Python API for parsing and queries.
On POSIX, an operating system failure to start the admitted decoder reports `EXECUTION_FAILURE`.
Perfetto, AIPerf, and collapsed perf stacks finish checking the admitted bytes when a decoder rejects a prefix.
A size or digest mismatch reports changed input. A decoder error on verified bytes
reports a decode failure.
The PyTorch summary includes Kineto `kernel`, `gpu_memcpy` and `gpu_memset` slices that carry a
device or stream ID. `gpu_kernel_count` counts matching kernels before paging. A `gpu_kernel` row
reports `operator_slice_id` and `operator_name` only when a unique incoming Perfetto flow leads
back to a CUDA runtime or driver slice directly inside a CPU operator. These fields describe
the native trace association. Repeated external or correlation IDs alone cannot establish
a link. A missing link leaves the kernel visible. Kernel durations can overlap.

For step alignment across ranks, see
[Distributed PyTorch step windows](#distributed-pytorch-step-windows).

For PyTorch, `source_slice_count` counts all positive-duration slices and `pytorch_event_count`
counts the subset matching the PyTorch selection. `Bytes` and `Allocation Bytes` are alternative
spellings of a slice allocation. Matching values contribute one signed byte count. Conflicting
values leave `allocation_bytes` null and the slice remains in the PyTorch selection.
Trace and PyTorch slice rows report `input_shapes_status`. With `text`, `input_shapes`
contains the exported string. With `indexed_only`, Perfetto exposes dimensions but drops
empty arrays, so full argument shapes and scalar positions require the native trace.
With `unavailable`, Perfetto exposes no shape values. This includes both absent arguments
and arrays made up entirely of empty arrays.

Perfetto call graphs rank edges by the exact sum of child-slice nanoseconds before paging.
Totals above JSON's safe-integer range use decimal strings.

Perfetto slice rows preserve native `correlation_id` and `external_id` independently as text.
Kineto can export a CUDA correlation ID and the ID of a linked CPU activity on the same slice.
For ROCprof PFTrace, `corr_id` and `stream_ID` or `stream_id` supply the correlation and stream
fields on relevant native slices. A kernel dispatch keeps its `agent` label in `device`.
Queue IDs and copy endpoints do not establish a stream or a single device.
An absent ID or disagreement between spellings of the same ID yields null for that field.
On a `memory_copy` slice, the native `src_agent`, `dst_agent` and unsigned `copy_bytes`
annotations are retained when available. Each is independent of `allocation_bytes`.

For `perfetto` and `rocprof-pftrace` inputs, `summarize_trace` also reports
`rocprof_memory_counters` when byte-unit tracks have ROCprof allocation, copy or scratch
names. Each entry gives the track ID, name, sample count and highest recorded value in
bytes. Perfetto already applies the track's unit multiplier. A peak sample describes one
track and does not determine cumulative traffic or the number of allocations. The table
and its pagination count slices only. A counter-only capture can have zero slices.
At most 32 tracks in track ID order and 200 characters per name are retained. If either
bound cuts off evidence, the result reports the provider limit. Consult the native trace
for individual samples and unsupported tracks.

Nsight Systems CUDA runtime, driver, and synchronization tables feed `summarize_trace_operations`.
MPI rank and communicator mappings, OS runtime callchains and arguments, NVTX schema and scope
metadata, and Vulkan memory type entries remain available in `summarize_trace`. They do not
contribute to operation counts. An empty event table contributes zero observed events.
`inspect_gpu_launches` includes device-side graph execution, host-launch device records,
kernels, memory transfers, and memory decompression; CUDA API calls and profiler overhead
cannot establish that a GPU launch occurred. The native `CUPTI_ACTIVITY_KIND_*` table family
contains both host and device evidence and must not be selected as one accelerator population.
For CUPTI kernel and CUDA_KERNEL_RAW tables, launch rows keep integer name IDs and add
`resolved_names` from the same export's StringIds table. Only requested IDs are retained.
Missing or conflicting mappings and names longer than 4,096 characters produce
`unresolved_kernel_names` instead of a guessed name. An ordered pair of nonnegative
integer timestamps yields `duration_ns`. Native columns take precedence on collision.
Lifecycle rows include session start, thread scheduling, and GPU context switches. Device inventory,
target environment, process and thread names, and process streams are available in the general trace
summary. See the [Nsight Systems export schema](https://docs.nvidia.com/nsight-systems/AnalysisGuide/).

Projection identity includes every non-axis dimension that can distinguish a series, including
device, dtype, variant, scope, and worker identity where applicable. Providers must not blend those
series. When a composite native label is successfully decomposed into named dimensions, the raw
label must not remain as a redundant identity that changes with the selected axis.
For NVBench capture, pass a trusted NVBench-linked executable directly as `argv[0]`.
Flameox first runs that executable with only `--version` in the target working directory and case environment.
The check requires a successful NVBench version banner and rechecks the executable identity.
It runs once per binding and environment per request, with a ten-second and 4 KiB output
ceiling, subject to lower workload time and process output limits and the workload RSS budget.
The check runs user code and cannot establish GPU availability. A launcher that ignores
`--version` may start work during this check. Omit `--jsonbin` from target and case arguments
so Flameox can supply its own results directory. Importing an existing bundle runs no probe.

When an NVBench export supplies its device inventory, each sampled state binds its local device
ordinal to the reported model name and SM version when present. Comparisons and scaling retain
that identity.

An NVBench directory contains exactly one root regular file with a case-insensitive
`.json` extension. Nested files and empty directories do not select the report.
NVBench reads schema major 1 and accepts a boolean skip marker on each state. Malformed
collection types are decode failures, and oversized collections report the applicable limit.
The root report and each referenced sidecar are read from the admitted directory inventory.
The reader checks each member's byte length and digest before decoding it.
NVBench reads exact coordinate strings and their native types from `axis_values`. Its display
label can round floats and print powers of two as exponents. The `axis_types` dimension keeps
identically spelled values of different native types distinct. Axes named `device`, `device_model`,
`type_config_index`, or `axis_types`, and names already beginning with `axis.`, gain an `axis.`
prefix in the projection. A null or empty array declares a state without axes. For older inputs
that omit `axis_values`, Flameox decodes unambiguous label components. A reserved metadata
name in the label keeps the original label in `state` and cannot supply structured metadata.
Saved pages are tied to this projection. Label-only inputs lack native type information for
matching typed series.

Numeric aggregation requires compatible semantic units. Providers normalize convertible units to
one declared output unit before pooling and reject incompatible dimensions; for example, seconds
and nanoseconds may become seconds, while bytes and elapsed time cannot share a CPU-hotspot total. Sampled time profiles require native weights for each stack.
Count-only profiles may omit weights and then contribute one count per stack.
Speedscope sample counts written with integral decimal or exponent notation retain their integer precision during aggregation.
Speedscope time weights are converted to seconds before rounding each sample to binary64.
The resulting fractional sampled weights are accumulated exactly. Reordering samples
therefore preserves frame and caller-edge totals.
Rows and metrics expose the normalized unit so consumers never have to infer it from the format.

Native selectors such as table families, event categories, and field names require a representative
artifact or authoritative format fixture. Unmatched selectors stay incomplete or explicitly limited;
they must not silently become complete negative evidence. Adding a projection also requires a
regression check for sibling projections that share its reader or dispatch path.

Raw parser safety limits are independent from normalized output limits. In particular, V8 node and
sample ceilings bound native traversal, while the hotspot row limit bounds the ranked aggregate
projection. A partial SARIF document is likewise incomplete even when every parsed result fits in
the returned table.

Native references are validated before aggregation. Sample-to-node, edge-to-frame, parent-to-child,
and similar identifiers must resolve inside the same artifact unless the format explicitly defines
an external reference. A syntactically valid but unresolved identifier is corrupt evidence, not an
ignorable sample.

The runtime projects provider blocks into the RFC 8785 JSON domain before
bounding or preservation. Native integers outside JSON's interoperable safe
integer range are represented as exact decimal strings; they are never rounded
or allowed to fail later during canonicalization. JSON and JSONL previews also use exact decimal
strings for fractional or exponent-form numbers when a JSON float would change their value.
Wide integral values in those forms use strings as well. Scientific notation keeps large
exponents compact.

Native inputs remain byte-for-byte unchanged. Capture outputs stay in bounded
session scratch until explicit preservation. Large derived tables are immutable
files inside an evidence bundle, not rows in a durable database.

When capture-time preservation is requested, native outputs are published independently of
downstream normalization success. A decoder failure is retained as a typed analysis failure next
to authoritative native bytes rather than causing the capture to disappear.

### Distributed PyTorch step windows

Use `inspect_distributed_steps` on one uncompressed PyTorch Chrome JSON export per
rank. During a scheduled capture, after the profiler starts recording, call
`profiler.add_metadata("distributed_run_id", run_id)` on every rank. Choose one
new identifier per run or retry (1 to 256 characters). Initialize the process group
before profiling so the exports include `distributedInfo.rank` and
`distributedInfo.world_size`. Use consistent step numbering across ranks.
Call `profiler.step()` once per step and export each rank to its own file.

```console
flameox analyze inspect_distributed_steps /data/rank0.json /data/rank1.json --format pytorch
```

This analysis-only reader streams JSON directly. It accepts up to 32 files and
128 MiB in total. Each trace may have up to 2,048 host steps and 250,000 positive
activity intervals. The reader rejects nesting deeper than 64 levels.
The projection retains up to 1,001 step rows. Its aggregate counts still cover
all observed steps. Use a shorter capture for `LIMIT_EXCEEDED` or `provider_limit`.
Each rank from 0 through world size minus one can occur once. World size must be
2 to 32. Run identifiers and world sizes must agree across traces. Only the digest
of the run identifier appears in normalized output.

The reader selects complete (`X`) `user_annotation` events named `ProfilerStep#N`.
Host windows must be positive, distinct, ordered by number and disjoint.
Selected times are nonnegative Chrome microseconds at nanosecond precision.
Each output row describes one observed step, including ties and missing ranks.
Missing ranks make coverage incomplete even when no more pages remain. A step
absent from every input cannot be detected. The producer owns the meaning of
the step numbers and run ID.

For each rank, the reader clips intervals to its local host window and counts
each covered nanosecond once per category, across all devices and streams.

- `kernel_active_ns` is the union of `kernel` events. `kernel_active_fraction`
  divides this by the host duration and is null if the trace has no measured
  kernels. This measures recorded activity, with no information about SM load,
  memory transfers or which step launched a kernel.
- Kernel names beginning with `ncclKernel_` or `ncclDevKernel_` supply
  `nccl_kernel_ns`. The rest supply `other_kernel_ns`. Their overlap is the sum
  of the two union lengths minus `kernel_active_ns`. Unrecognized collective
  kernels may appear in the other group.
- `gloo_annotation_ns` counts `gloo:` user annotations. `cuda_sync_api_ns`
  counts host synchronization calls for CUDA device, context, stream and event
  APIs. These intervals may overlap GPU activity. Neither identifies network
  transfer time or bytes.

The longest observed host duration is a lower bound on the span from the
earliest step start to the latest finish. No clock offset bound is available,
so the upper bound and clock uncertainty stay null. A rank with a long duration
may have waited for another rank. The rows cannot establish a causal critical path.

## Isolation and conversion

Unsafe or heavy decoders use the typed isolated-worker protocol and
descriptor-bound reads. Workers receive only declared inputs and budgets.
Conversions are cached for the server session by input digest and provider
version.

A zero-byte `perf.data` cannot supply a CPU profile. A valid sample-free profile still has
a header. A failed collector's empty file remains available as evidence alongside the
capture receipt and console diagnostics. A successful exit with an empty file counts as a
missing profile.
Perf conversion accepts output only after `perf script` exits successfully. Native reports use
the perf executable digest as the provider version. Flameox requests instruction pointers, symbols, and offsets.
Each standalone instruction pointer or first callchain frame contributes one sample. Keeping library names out of the decoder output preserves exact
demangled symbols when a library path contains parentheses. An explicit unknown leaf keeps its
sample. Failed or ambiguous decoder output is never installed in the session
conversion cache. A nonzero decoder exit reports at most 4 KiB of replacement-decoded stderr with
retained and omitted byte counts, plus its typed exit or signal termination.

Nsight Systems reads top-level Parquet files in filename order, matching the extension
case-insensitively. This order also applies after preservation. Restart pages issued before
this ordering change from the first page.

Nsight Systems prefers `parquetdir` export. Flameox does not read or create a
Nsight SQLite export. Memray aggregation streams bounded records or uses
session-local in-memory DuckDB; it does not create a temporary SQLite database.
Its worker returns only frame identities and frame measurements consumed by the
provider. Table writes share the extraction byte budget. The worker verifies the staged bytes
before publishing into an absent table path. Filesystem errors report `IO_FAILURE`.
Scalar metrics travel in the typed worker result; native captures stay
authoritative. Timeout and RSS enforcement remain at the worker harness boundary.

## Provider setup boundary

An explicit `flameox setup --provider ...` invocation prepares the exact
version-pinned uvx environment returned in its launcher. The invocation's
provider list is complete; Flameox retains no provider inventory or setup receipt.
System and vendor packages remain externally installed. Setup creates no
project state and is not a prerequisite for explicit-path analysis.
When Nsight Compute fails without a report and emits its `ERR_NVGPUCTRPERM` error line,
Flameox includes that token as `collector_diagnostic` in the analysis failure details
and in the redacted inspection's analysis failure. The token reports the collector output.
It cannot independently establish host permissions. The console text stays out of redacted
inspection. Check counter access before retrying capture.

Nsight Compute capture requires both the `ncu` executable and NVIDIA's vendor-shipped
`extras/python/ncu_report.py` reader. Flameox resolves both before workload execution and returns
external setup guidance if the installation is incomplete. Capture uses the admitted reader for
decoding and for its continuation while the session retains the capture. After restart, configure
the same reader in the server environment to resume a preserved page.
Revalidation and worker loading check the admitted reader length and digest. If the reader is
unreadable, they report `IO_FAILURE`. A missing or changed reader reports `MISSING_OR_CHANGED_INPUT`.
Both capture and direct analysis give the reader a verified private copy of the admitted report.
The worker path carries the vendor extension inferred from the report bytes, including when a
preserved artifact's storage path has no extension.
The report projection inspects up to 1,001 metric names across actions. It keeps up to 500
observations, including rule results, and uses the remaining space in the 1,001-row
projection for measurements. Page size controls how callers retrieve those rows.
The metric ID inventory includes scanned names even when the reader reports no scalar
value. The table omits those values. String metrics longer than 2,000 characters are
shortened with a limitation. Consult the native report for full text and instance data.
When the installed reader lacks `rule_results_as_dicts`, the limitations identify the
missing interface. The absence of rule rows then says nothing about native warnings.
Source file observations use the filename keys of NVIDIA's `source_files()` mapping.
Imported file bodies stay in the native report. File lists, source markers and
source/SASS references carry the range and action indexes so that repeated launches
remain distinguishable. The source location for an instruction is a filename and
line number when available, otherwise null. A saved page whose source projection
changed across versions must be restarted from the first page of the preserved report.
Integer counters in Nsight Compute rule focus metrics use the same lossless projection as
direct measurements. Compute Sanitizer classifies `InitcheckApiError` as uninitialized
memory even when no diagnostic text accompanies the access fields. The v4 XML reader
uses only the record kind for classification. Earlier readers could infer a category from
words in a diagnostic. Missing or unfamiliar kinds now count as `unknown` and mark
coverage incomplete, even outside the returned page. Raw diagnostics remain available.

Provider ownership is explicit during capture. py-spy executes from a verified session binding
prepared independently with `uvx --from py-spy==0.4.2`, or from beside the server interpreter.
Preparation checks the collector version and binds its executable identity; later capture rechecks
that identity. A removed or changed uv cache entry requires preparation again. Capture never
silently installs dependencies or resolves managed collectors from request `PATH`.
In-process collectors, including coverage.py, PyTorch, and
Memray, must be installed in the declared workload interpreter; capture probes
that interpreter before execution and never substitutes Flameox's interpreter.

Coverage capture preserves literal commas, dollar signs and surrounding single quotes in
source, include and omit selectors. Selectors that require native TOML arrays use the standard
TOML reader on Python 3.11+ or the workload interpreter's `coverage[toml]` extra on Python 3.10.

With the PyTorch profiler SDK, call `session.step()` after each scheduled workload step.
Closing the context early can flush a partial native trace. Flameox retains that trace for
inspection and reports an incomplete schedule as a workload failure. Selecting only
`cuda_if_available` records CPU activity when CUDA is unavailable.
If the workload fails while closing a phase range or exporting a partial trace also fails,
the SDK raises the workload exception with notes identifying the secondary failures.
The PyTorch SDK session is active inside the `torch_profiler()` context. After exit,
`step()` and entering a session phase raise `RuntimeError`, including after a workload exception.
The PyTorch profiler SDK validates its environment before creating the output directory or
entering the workload. Schedule bounds, activities and recording flags use the capture
provider's request contract.

The xctrace table-of-contents projection includes element text before the first nested element.
When non-whitespace text after a nested element is omitted, coverage is incomplete and the
result identifies the omission.

Benchmark sample and pyperf workers verify the admitted native bytes before returning results.
The pyperf reader recognizes plain JSON and gzip suites from their bytes, including after
preservation removes the original filename. It finishes verifying admitted bytes before reporting
a decoder failure. The reader validates warmup values across the whole suite before applying the
sample page or series projection.

Pyperf command timing starts a fresh target process for every loop, including warmups.
Interpreter, framework and device initialization count toward elapsed time. For a warmed
accelerator operation, use `benchmark-samples` with the in-process SDK and record the
measurement clock and synchronization method.

Pyperf benchmark names must fit on one line without leading or trailing whitespace.
Capture validates the name before starting the workload.

Pyperf command capture uses a launcher for multiline arguments and for a literal `--`
immediately after the executable. Pyperf rejects newlines in display metadata and otherwise
consumes that separator before the workload starts. Option-like benchmark names such as
`--quiet` are rejected before launch because pyperf parses them as worker flags.
The exception for negative numeric labels accepts ASCII digits only so Python and
JavaScript schema validators agree.
The launcher executes the original argv
without shell parsing, but its startup is included in each command measurement; exact Flameox
capture provenance remains authoritative for the requested argv. Pyperf workers inherit the
collector environment assembled by Flameox, including target and experiment-case overrides.

Memray frame extraction applies record, frame, and aggregate bounds to the requested high-watermark
or retained-end population. Each record contributes its bytes and allocation count once per
distinct source location within the selected stack depth, including in recursive stacks.
Allocation history counts bytes and operations for native allocations. Releases, including sized
unmaps, contribute to neither total. Pre-aggregated captures and unknown allocator kinds leave the
history totals unavailable. The reader streams the totals independently of the selected frame
population. Temporary-allocation projections are not computed.

OTLP encoding comes from native content rather than the artifact filename, including after
preservation relocates JSON into an extensionless payload. A nonempty JSON trace request
identifies its `resourceSpans` collection. Unknown fields in that envelope and its nested
messages are ignored. Known fields retain protobuf validation, including enum values. Ambiguous
protobuf prefixes are validated as protobuf when JSON decoding fails. The reader accepts native hexadecimal trace, span,
parent, and link IDs as well as base64 IDs from generic Protobuf JSON writers. Known bytes fields accept standard
or URL-safe base64 with optional padding. Invalid encodings fail decoding. A supplied all-zero
identifier carries the invalid-ID prefix and a field-specific limitation. An omitted parent ID
identifies a root span. Within one span,
lifecycle transitions at the same timestamp place the start first, followed by events in native
order, then the end. See the [OTLP JSON encoding](https://opentelemetry.io/docs/specs/otlp/#json-protobuf-encoding).

SARIF's implicit source root is resolved into effective analysis arguments, so preserved replay
and continuation retain the same path scope. A continuation also binds the selected candidates.
If a workspace symlink changes the candidate paths or membership between sessions, restart
from the first page. SARIF continuations issued before candidate binding also require a restart.
Nsight Systems rows preserve colliding native `table` columns under `value`; the outer `table`
continues to identify the actual source table.

The OTLP reader uses the shared worker input verifier and finishes checking the admitted byte
count and content digest before decoding the trace.
OTLP nonfinite double attributes remain distinguishable from strings as tagged
`{"type":"double","value":"NaN"}` (with `"Infinity"` or `"-Infinity"` for infinite values). Nested
attributes use the same projection; native integer attributes retain exact values.

SARIF counts and candidate selection are independent of whether a run lists its tool driver before or after its results.
SARIF candidate coordinates index the native result within each run. Signed invocation exit
codes are preserved when all reported codes agree. An explicitly unsuccessful invocation or
invalid `executionSuccessful` flag marks candidate coverage incomplete. A malformed invocation
collection, entry, or exit code also marks coverage incomplete and withholds the aggregate exit status. Findings already
present in the export remain available.

Compute Sanitizer counts direct `record` children of `ComputeSanitizerOutput` and reports misplaced
nested records as a limitation. Numeric validation also covers records and host-stack frames past
the retention limits. Coverage is incomplete when either records or host-stack frames are omitted.
