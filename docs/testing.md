# Testing

## Choose validation for the change

Prefer installed CLI or real MCP stdio workflows with native evidence, then integration tests
across the affected boundary, then golden examples for format projections and serialization.
Extend an existing workflow when it can prove the regression. Keep narrower tests for distinct
contracts those workflows cannot reliably reach; use fault injection for otherwise inaccessible
failure boundaries. Assert observable outcomes rather than private cache state or internal calls.
When testing a termination cause, keep unrelated limits permissive so they cannot win the race.

For transport changes, check advertised schemas against accepted inputs and emitted results,
including relevant failures, continuation, and recovery. Derive the expected tool catalog from
the operation registry. Documentation-only edits need links and affected claims checked against
their implementation; they do not require collector or performance runs.

## Commands and selections

Install development tools with `uv sync --extra dev`, adding provider extras as needed.
The default selection includes process tests and excludes `optional` and `performance`.
Use the same extras as the process job in CI. The OTLP and MCP stdio tests use the
protobuf definitions installed by `trace`. The `inference` extra exercises the AIPerf reader.

```console
uv run --locked --extra dev --extra inference --extra trace pytest -q
```

Useful selections:

```console
uv run pytest tests/test_runtime.py -q
uv run --extra dev --extra inference --extra trace pytest -m e2e -q
uv run pytest -o addopts='' -m golden -q
uv run --extra dev --extra memory pytest -o addopts='' -m requires_memray -q
uv run --extra dev --extra torch pytest -o addopts='' -m requires_torch -q
uv run pytest -o addopts='' -m performance --durations=0
```

Provider selections require the matching extras and host tools. `-o addopts=''` removes the default
marker exclusions. Mark tests that spawn or communicate with subprocesses `process`; use `e2e`
for installed CLI or MCP workflows with real processes and native evidence, and `golden` for fixed
artifacts with explicit expected projections. Marker definitions live in
[pyproject.toml](../pyproject.toml).

[CI](../.github/workflows/ci.yml) splits the default suite into deterministic and process-boundary
jobs and reports combined branch coverage without a percentage gate. Optional Memray, PyTorch,
and performance jobs run on schedules and manual dispatch. Style, type, dependency, architecture,
and npm checks are defined there; contributor commands are in
[CONTRIBUTING.md](../CONTRIBUTING.md#development).

Hypothesis reports minimized counterexamples. Replay a generated run with
`uv run pytest --hypothesis-seed=<seed>` and the same test selection. With Z3 on `PATH`,
`uv run pytest -o addopts='' -q tests/proofs` checks stream accounting, paired differences
and request-limit recovery. The scaling accounting proof checks that splitting measurements at the same coordinate preserves the omission count, assuming the reader supplies accurate native and positive counts. Generated native suites exercise that assumption. The Compute Sanitizer proof checks the prefix length and per-class
counts after every record, assuming each parsed record has exactly one class. Generated XML
tests connect that model to the worker and runtime. The architecture CI job also runs those proofs.
The native input proof checks the unread budget from admission through EOF and verified state.
It assumes each descriptor read returns at most the requested byte count. Generated native
reader tests confirm that replacing a payload and restoring it before the final runtime check
cannot produce a successful result for the replacement.

The Perfetto duration model proves integer carry bounds and ordering for the three-part sums.

The Perfetto allocation proof checks the empty aggregate and each additional slice argument.
Given SQL integer extrema that ignore nulls, the projection reports a byte count exactly when
all observed counts agree. The trace tests exercise that assumption with the native reader.
The [process group model](../tests/proofs/perfetto_process_group.smt2) checks the
broker's cleanup after a worker exits. Generated POSIX tests kill a Perfetto worker
between process samples and also exercise a request timeout. The model assumes
the kernel delivers the group signal and the decoder inherits its worker's group.

The Memray proof checks first-visit attribution for an arbitrary source location, record weight
and bounded stack prefix. Native recursive profiles check both byte and allocation-count weights
against Memray’s high-watermark and retained records.

For a fixed inventory and predicate, the pagination proof checks the initial state and each
scan transition. The emitted count stays within capacity and equals the number of matches
consumed. A continuation starts at the first unread match and advances beyond the previous
page start. Generated repository tests exercise publication, restart, and cursor invalidation
against real manifests. The arithmetic model assumes the inventory and predicate stay fixed
during a scan.

The [capture limit receipt model](../tests/proofs/capture_limit_receipt.smt2) checks that
the failure code, unit, and measurement availability agree with a retained limit kind.
Generated workload and oracle output overruns preserve the actual console receipts, then
exercise the evidence validator with contradictory metadata.

The [rescue lookup model](../tests/proofs/rescue_lookup.smt2) distinguishes a
known missing destination from a failed lookup. Generated faults exercise both
parent resolution and the final entry check. They assert that an unavailable
lookup prevents publication and that the same analysis can be rescued after recovery.

The [console retention model](../tests/proofs/console_retention.smt2) checks the
association between native stream files and full-output receipts. Generated workload
and oracle captures are reopened through inspection and inventory query after changing
byte counts, removing receipts or outcomes, or moving a stream pair to an unrecorded execution.

The [session close model](../tests/proofs/session_close.smt2) checks the transition
from closing to closed using a definitive scratch lookup. Generated shutdown tests
interrupt native directory removal, block subsequent path lookups, and verify that
work stays refused until a later cleanup removes scratch.

The [collector publication model](../tests/proofs/collector_publication.smt2) checks
that an in-flight verification owns session scratch and a cancelled preparation
cannot commit a binding. The generated request test pauses the real executable
verification, cancels via the caller task or scope, and checks shutdown and the
preserved prior binding.

The [capture release model](../tests/proofs/capture_release.smt2) checks that
after cancellation the capture retains its reservation until the state boundary
allows cleanup. The generated capture test sends repeated caller cancellations
while a sibling request owns the boundary, then verifies that a new capture
can use the released budget and shutdown removes the scratch directory.
A second generated case cancels before admission and races with either a
completed or retryable shutdown, checking that cancellation remains primary.

The [profiler cleanup model](../tests/proofs/profiler_cleanup.smt2) checks exception
precedence across a phase range and its enclosing profiler. Generated CPU schedules
exercise phase cleanup, trace export, and combined failures with a real PyTorch
workload. They verify exception identity, phase observations, partial trace retention,
and expiration of the session handle.

The [rescue parent model](../tests/proofs/rescue_parent.smt2) checks that
following a directory alias and then traversing real parents reaches the
selected physical parent. Lexical folding has counterexamples for valid aliases
and untraversable parents. The generated filesystem test checks both paths
against the host and replays the resulting bundle after the live session closes.

The [group settlement model](../tests/proofs/process_group_settlement.smt2) checks
that a graceful root exit or a pending signal alone cannot yield complete cleanup.
The broker test reparents a group member between polls and generates root exit statuses.
It also exercises hidden or unreadable members, and recovery when a later probe confirms
settlement. The model distinguishes an existing group with incomplete enumeration from an
authoritative absence or fully observed stopped membership.

The [signal denial model](../tests/proofs/process_signal_denial.smt2) finds how an operating
system permission error can replace an existing limit failure. It checks receipt selection
and cleanup completeness from the root, descendant, and group observations. Generated
workloads exercise a denied group signal with and without permission to signal the root.
They also simulate PID reuse and require the launch-time identity to match before signalling.
The model takes operating system observations as inputs.

The [process population model](../tests/proofs/process_population.smt2) checks the
union of current descendants, process-group membership, and retained identities.
It finds counterexamples for tree-only sampling and summing overlapping populations.
Generated workloads allocate memory after reparenting to exercise the process budget.
The model also checks cleanup when a retained identity becomes unreadable. The broker property
holds a sample open during root exit and generates exit statuses with readable and denied identity
lookups. A denied lookup leaves the descendant untouched and preserves the root's exit status.

The [writable-tree model](../tests/proofs/writable_tree.smt2) checks identity
selection after a pathname change. POSIX tests replace queued or opened directories, resume
queued work after a rename, and check the number of opens in deep trees under a descriptor
limit. They distinguish a symlink target's unreadable metadata from a failure inside an
admitted directory and verify descriptor closure at the file ceiling and after a metadata error.
The model assumes the operating system binds directory-relative reads to the opened handle.
Windows concurrent traversal awaits a matching host check.

The [writable admission model](../tests/proofs/writable_admission.smt2) finds the counterexample
for launching before testing an enforced baseline. Generated broker cases cover unavailable and
over-limit baselines, along with report-only execution and failure receipts without a child.
A blocked baseline also exercises the launch deadline, scope cancellation, and repeated task
cancellation. Each case checks that the scan settles without acquiring a sink or starting a child,
including when the completed read reports an unreadable root.
The [baseline ownership model](../tests/proofs/baseline_ownership.smt2) shows why a receipt that
can release the request's paths must wait for the interrupted read to join.

The [scratch commitment model](../tests/proofs/scratch_commitment.smt2) checks
that debiting each observed file gives the same remaining reservation as debiting
the full sample. The argument applies independently to bytes and files. Generated
directory layouts cover overlapping request activity, an already settled subtree,
and writable roots nested inside a capture reservation.

Broker process tests hold a live or final storage sample open while an unrelated loop task
runs. The POSIX cancellation case holds the sample until the child receives its termination
signal and checks that the caller's receipt waits for both to settle.
The [writable settlement model](../tests/proofs/writable_settlement.smt2) assumes quiescent
output during its final sample. It finds the missed limit when settlement is checked after a
live sample or assumed from the root's exit. Generated broker cases write files beyond either
ceiling before the in-flight sample returns and while a descendant still lives during cleanup.

Worker output verification checks the declared-length budget at initialization, after every read,
and at the one-byte EOF probe. The model assumes each descriptor read returns at most the
requested count. Filesystem tests exercise size changes between the descriptor check and the first
read, and verify that later writes leave the consumer's byte snapshot unchanged. The snapshot
accounting checks that all retained bytes fit the admitted bundle total.

The [repository publication model](../tests/proofs/repository_publication.smt2) checks
that an entry made visible by a prior attempt cannot satisfy preservation until it
verifies and the directory sync completes. Generated tests fail consecutive syncs
while publishing repository metadata, a native artifact, and an evidence manifest.
The final sync case removes the original input and reports a temporarily damaged
derived payload as corruption before finishing the recorded publication.
The model treats sync results as inputs and does not model storage crash behavior.

The [repository read model](../tests/proofs/repository_read.smt2) distinguishes unavailable
filesystem reads, missing evidence, and invalid saved contents. Generated inspection, query,
and replay calls inject file status and read failures at the inventory, metadata, payload,
and derived-data boundaries, then reopen the same saved evidence.

The [evidence materialization model](../tests/proofs/evidence_materialization.smt2) checks
that a scratch failure after repository verification cannot produce a repository-corruption error.
Generated cold replay, warm replay, and rescue cases verify the preserved bundle during the
fault and check that the operation succeeds after the scratch read recovers.

The [rescue publication model](../tests/proofs/rescue_publication.smt2) checks that
a successful rename retains the evidence identity across failed directory syncs. A retry
requires the recorded bundle to verify and the directory sync to finish before success.
Generated tests remove the input, expire the analysis, and resume from the rescued handoff.

The [NVBench device model](../tests/proofs/nvbench_device_identity.smt2) checks that
distinct inventory ordinals make selected device lookup independent of listing order.
It finds a counterexample for matching states on ordinal alone. Generated comparisons use
native reports with reordered inventories, different device models, and different SM metadata.
The same model checks that legacy labels cannot supply reserved metadata. The label property
covers raw label retention, typed device metadata, and continuation across the new projection.

The [native decoder model](../tests/proofs/native_decoder_invocation.smt2) finds two
counterexamples to byte-only identity and checks that an admitted invocation fixes both the
executed program and its forwarded `PATH`. The cache argument assumes collision-free
digests and unchanged dependencies of the invoked program. Generated tests exercise
installation changes, symlink retargeting, and a `PATH` change after admission.
The [converter continuation model](../tests/proofs/conversion_pagination.smt2) checks
that a cursor cannot admit a page with a different projection, including on a warm
analysis-cache hit. Generated tests cover relocated native inputs and changed decoder dependencies.

The [converter inventory model](../tests/proofs/converter_inventory_bound.smt2) checks
that file admission uses the same member count as the verified copy. The model assumes
that a successful copy materializes exactly the admitted inventory and checks the regular
file and empty-directory cases. The Nsight property pages multi-table directories and
verifies reused output from a generated exporter without running it again.

The [converter workspace model](../tests/proofs/converter_workspace.smt2) checks the
typed failure on allocation and the transfer of an allocated directory after verification.
Generated faults exercise both the shared conversion root and the exporter job directory,
along with failures reading export files and enumerating export directories.
Released state represents running the registered cleanup. The generated cases check that
failed allocation leaves native input intact and that retry can publish a valid result.

## Evidence and limits

Setup publication properties exercise replacement and rewriting before the commit check. The
final identity check and filesystem commit are separate operations. A failed initial payload
metadata read cleans up the file within the owned staging directory. An unavailable directory
identity can leave an empty staging directory. Windows staged publication needs a host check.

final identity check and filesystem commit are separate operations. An initial metadata failure
can leave an empty staging file when its ownership cannot be established. Windows staged
publication requires a matching host check.

Perf leaf-attribution properties exercise the Linux decoder’s documented output fields with
a simulated executable. Native recording and symbol resolution require a Linux perf host.

The maintained workflows cover these boundaries:

| Surface | Evidence exercised | Limit of that proof |
| --- | --- | --- |
| CLI and MCP | Schemas, inline results, validation, continuation, preservation, rescue, restart, replay | Does not measure agents' tool-selection quality |
| Setup and update | Client formats and profile overrides, terminal consent, pinned launchers, environment forwarding, bounded failures, competing writers and POSIX directory replacement during publication | Installer shims do not prove live dependency resolution or native clients loading registrations |
| Native analysis and capture | Forked Node CPU/heap capture, failed exits and saved-input replay, Python profiles, inference and benchmark exports, pytest, coverage, streaming traces | Supplied artifacts do not establish every producer release or complete vendor capture lifecycle |
| Processes and storage | Cancellation, descendant cleanup, output and scratch bounds, FIFO substitution, corruption, source-kind changes, immutable publication | Sampled resource observations are not strict OS quotas |
| Comparisons | Native identities, exclusions, oracle outcomes, incompatible and partial coverage | Profiles alone do not establish causality or improvement |
| Paired metrics | Unequal inner populations, exact differences, sign interval ranks, exclusions and saved CLI/MCP pages | Producer-declared pairings and counts cannot prove equivalent work or independent blocks |
| Scale | Publication and paginated queries across 1,000 real manifests after restart | Timings depend on corpus, workload, environment, semantic oracle, and metric |

Node replay uses a workload marker to prove it does not execute the target again. Fork coverage
checks separate parent/child artifacts and hotspots after successful and nonzero exits, plus
preservation of a completed child profile when the parent times out. This does not establish
profile flushing on forced termination or profiling arbitrary descendants. The single-trace PyTorch replay
test needs PyTorch and a local Perfetto reader. Distributed step tests use
synthetic overlapping kernels, independent clock offsets, an integer timeline
oracle, and CLI-to-MCP replay. The optional two-process PyTorch test uses CPU
Gloo on one host. GPU name coverage, cross-host clocks and causal attribution
remain unverified. Simulated vendor-exporter failures establish
cleanup and retry behavior, not installed xctrace or Nsight compatibility. Setup/update workflows
do not establish project or administrator policy precedence, Windows behavior, or private-index
resolution. The managed-provider stdio test follows both required and conditional reconnect
actions through a launcher shim into a fresh server, checks activation against prepared distribution
metadata, and compares the effective limits and returned page before and after reconnection.
Real uvx preparation and native-client loading require separate matching host checks.

On POSIX asyncio, broker tests cancel the request before launch and during pipe connection after
a real workload has spawned a child. They check the reported termination and verify that both
processes have stopped. Windows subprocess transport acquisition requires a matching host check.
The console acquisition properties exercise staged publication and retry on POSIX filesystems
with hard-link support. Windows staged publication and rollback require a matching host check.

The V8 worker tests exercise exact and one-over node and sample limits in CPU and heap profiles
whose nodes aggregate to a single frame. They use lowered worker budgets.

Other proof gaps include resource-baseline races and unavailable metrics. Vendor hardware,
permissions, and other platforms require matching host workflows. A skipped provider test is
not provider verification.

The INT96 integer model proves that a signed low-64-bit nanosecond reading and the native
timestamp have the same whole second exactly when the native timestamp fits in 64 signed bits.
Parquet reader properties exercise these two decodes on native files. A writer that
already encoded the wrong instant consistently at both resolutions cannot be diagnosed by
this check. The original artifact remains available for inspection.
