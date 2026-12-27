# Runtime safety

Flameox runs trusted local targets, but it keeps execution and evidence bounds
explicit. Typed argv avoids shell parsing; it does not make an untrusted program
safe.

## Explicit authority

The MCP runtime has no workspace or project root. Capture requires an existing absolute `cwd` and
analysis requires explicit absolute inputs; neither falls back to server startup state. Inputs may
include an expected SHA-256 checked before decoding. Flameox never searches parent directories or
treats local marker directories as discovery state. Executable binding uses the host’s path syntax.
A bare name is searched in the request’s `PATH`, and relative paths resolve against its `cwd`.

Environment override names and values must be valid UTF-8 and fit their length bounds.
Capture validates the size of each merged target and case environment before executable binding.
The subprocess broker retains its dangerous-variable and credential-name checks, exact executable
binding, selected output ceiling,
explicit workload timeout,
resource observation, process-group cleanup, and descendant cleanup behavior. The target remains a
trusted local process with the operating-system permissions of Flameox; `cwd` is context, not a
sandbox. Executable bindings take metadata and digest from the same open file. They verify
that its identity and metadata still agree with the named file after hashing. Bindings retain
the filesystem's signed modification time in nanoseconds, including dates before the Unix epoch.
Changing that time invalidates the binding.

## Request-owned work

Capture snapshots the target and experiment design at admission. Later edits to the caller’s
request objects cannot change workload arguments, oracle execution or recorded provenance.
Capture and analysis run inside the live MCP request. Progress uses the request
context. Cancellation propagates to the broker, which terminates the process
group and settles bounded output readers before unwinding. On POSIX the broker checks
for live members of its group after the root settles. A reparented member can retain
that group. Zombie processes count as settled when the broker can establish group membership.
If the group still exists and enumeration is incomplete or finds no members, cleanup remains
unconfirmed until a later sample establishes settlement. An incomplete cleanup retains the
root's observed termination and console output.
If a launched root cannot be observed, its snapshot records the PID and a failure with
unknown liveness. A partial enumeration marks the root so missing descendants cannot
be mistaken for an exhaustive count. Follow-up process snapshots retain the original PID and creation time. When the broker
cannot verify the same process across the sample, it records the failure and omits process
details such as name and resident memory.

When the operating system denies a group signal, the broker tries the root directly using its
launch-time process identity. An unreadable or recycled identity precludes direct signalling.
The forceful shutdown wait is bounded. A denied signal preserves the original failure and
records incomplete cleanup if the root exit or group settlement cannot be confirmed.
The broker signals the root, joins any resource sample in progress, and settles
descendants whose identities became available during that sample. If a retained descendant's
identity is unreadable at cleanup, the broker leaves that process alone and reports incomplete
cleanup. Progress delivery is optional. An ordinary callback exception disables further updates
for that request and emits a generic warning without the exception text. It does not undo
completed work or suppress preservation. Explicit cancellation still propagates.
In-progress work cannot be polled or resumed after restart. Analysis continuations
require available inputs with matching identities and analysis arguments. They do not resume execution.
When format detection needs file content, it uses the prefix collected in the same read as the
admitted SHA-256.
Post-analysis identity checks use each source’s admitted byte and member counts. Directory
preview uses the same member bound when enumerating rows.

Root exit and request failures join the same teardown task. Root exit starts teardown while
the readers are still active because descendants can hold the pipes open.
The broker settles output readers and closes subprocess transports while the event loop remains
active. It does not collect an unbounded remainder during recovery: that could exceed diagnostic
bounds or wait for inherited pipe writers.

The broker shields asynchronous finalization from AnyIO cancellation scopes; callers do not
detach or shield broker work themselves. Worker sessions retain their job directory until their
child has settled, including when the owning request is cancelled or the consuming code fails.
The worker harness has one synchronous session boundary; asynchronous requests
enter it through the runtime's request-owned worker thread. Worker request preparation,
response publication, response reads, and reads of declared worker outputs report storage errors
as `IO_FAILURE`. Private file publication uses a bounded staging name independent of the
requested destination name. When publication checks external state, it rechecks the staged bytes
and validates the destination again before committing. The worker verifies the staged reply and
publishes it only while its response path is absent inside the existing job directory.
Native source lookup, directory reads, and hashing report storage failures as `IO_FAILURE`
during analysis and verification. Capture records these failures as `ARTIFACT_IO_FAILURE`
on the rejected native output receipt.
If saving a completed capture hits such a failure, the error keeps `IO_FAILURE` and returns
the `analysis_id`, so publication can be retried without repeating the capture.
An input that disappears during directory enumeration or before its member can be opened
reports `MISSING_OR_CHANGED_INPUT`.
Verified native reads also report `IO_FAILURE` when opening or reading an admitted input fails.
The read stays failed for the lifetime of that stream.
For worker-produced data files,
the harness verifies bounded byte snapshots before exposing them to the provider. The provider
reads those snapshots even if the original worker files change. Their combined declared bytes
must fit the request's output limit, and the snapshots close when the provider leaves the read
scope. AIPerf also stops decoding at the row count admitted by the request and worker receipt.

Ordinary subprocess startup checks for request-scope cancellation before launch.
Transport acquisition is shielded from repeated scope cancellation so a created
process reaches broker-owned cleanup; an explicitly configured deadline remains active.
Cancellation before acquisition returns a cleanup receipt with an unreported
termination, not a fabricated exit code. If the operating system cannot start an admitted executable,
the capture records a failed attempt with an unreported return code and incomplete console streams.
If the output sink cannot open, the attempt never starts and has no console receipt. The sink
establishes stream identities in private staging before publishing the filenames. It closes
acquired descriptors and removes partial stream files whose identities still match. Earlier
cases retain their native output. A failed oracle records its own launch error alongside the
workload’s observed exit code.
The broker reports a rejected output root or destination as an unstarted attempt. A new request
can retry admission after the filesystem is corrected. The broker rechecks an admitted output
root and opens the resolved destination after this check.
Capture records the launch scope for any acquired process, including a timeout or an output
limit failure. Unacquired attempts report broker scope.

No-deadline execution passes `None` to the standard
[`asyncio.timeout_at`](https://docs.python.org/3.12/library/asyncio-task.html#asyncio.timeout_at)
context rather than substituting a distant deadline. Cleanup grace
periods and reader-settlement bounds remain finite; they are not workload budgets.

Writable-root growth checks account for the pre-launch baseline and perform a final persistent-output
check after descendant cleanup and, on POSIX, confirmed group settlement. When a root needed for
growth enforcement cannot be measured or already exceeds the file ceiling, the broker rejects
the request before starting the process or opening its console sink. Report-only measurements
can be unavailable without preventing execution.
Baseline measurement runs off the broker event loop under the same request deadline as process
startup. If cancellation or the deadline interrupts that measurement, the broker waits for the
filesystem read to settle before releasing the request's paths or returning the failure receipt.
The broker and session sample regular file sizes without charging
static symlink targets. On POSIX, each stat is bound to the opened directory, including
when a queued name is replaced or a directory is renamed during sampling. The scan keeps
its descriptor use independent of tree depth. Staging growth excludes writable subtrees.
Read failures make the broker measurement unavailable. A scan that encounters an extra regular
file reports the configured file-count ceiling. A byte-limit termination retains the triggering
growth sample. Read failures prevent admission when session scratch usage cannot be established.
After launch, storage polling and the final tree sample run off the broker event loop.
Process cleanup can signal the child during a pending sample and joins the sample before
returning the receipt. Live polling can trigger a limit. The final sample starts after the
scope is settled and supplies both enforcement and the reported writable growth.
If cancellation interrupts the final sample, the receipt retains the completed measurements
while reporting cancellation as its primary cause.
Enforcement is sampled, not an atomic filesystem snapshot or strict disk
quota. When a process exits before its RSS can be read, the broker keeps the other readings
from that sample. A permission failure during enumeration or measurement marks `peak_rss_bytes`
in `unavailable_metrics`. The sampled population includes
current descendants, POSIX group members, and previously observed descendants whose process
identity still matches. The reported peak covers readable members and can still trigger the
memory budget. Without any RSS reading, the peak and backend are null on both
successful and policy-terminated runs.

Synchronous adapters running in an AnyIO worker thread return broker execution to the
originating request's event loop and cancellation scope. They do not create a second event loop
for that subprocess. Scope cancellation settles the child before the adapter unwinds and retains
the `ProcessCancelledError` output and cleanup receipt.
The outer thread wait must remain request-owned: `abandon_on_cancel=True` or raw
`asyncio.Task.cancel()` is not a substitute for cancelling the owning AnyIO scope and joining
cleanup. Arbitrary synchronous reader code is not made interruptible by this bridge.
MCP analysis, preservation, query and evidence inspection use `AnalysisRuntime.run_in_request`.
It serializes shared-state phases in a worker thread owned by an AnyIO task group;
the group joins the worker before releasing state, including direct caller task
cancellation. Capture admission, finalization, scratch accounting and cleanup use
the same boundary. Capture subprocesses and provider installation do not hold the
state lock. Provider preparation acquires it for final collector verification and
publication, joins verification on cancellation, and keeps the current binding
unless publication completes.
Independent capture workloads can therefore overlap while cache mutations remain
coordinated. Synchronous Python callers still own serialization of direct runtime
method calls; those methods are not an independently thread-safe API.

Session scratch has byte and file ceilings. A capture is rejected before its
declared output budget could exhaust remaining capacity. Least-recently-used session analyses and
conversion outputs and materialized evidence are evicted to make room; their `analysis_id` handles
then report `EXPIRED_SESSION_ANALYSIS`. Successful preservation releases capture scratch after the immutable
bundle is published. All remaining scratch disappears at shutdown.

Capture admission reserves output capacity and the exact size and file count of provider setup
files while workload and oracle processes may still write. Other captures and evidence
materializations count that reservation even before its output exists; written bytes consume the
reservation rather than being counted twice. Finalization releases unused growth capacity after
those processes settle. The resulting files still count toward session usage and stay pinned
until the request releases them. Readers that stage Coverage and Memray files reserve
session capacity for the private input and their worker protocol files together. Memray
also reserves capacity for its derived tables. When new and active reservations alone exceed a
session ceiling, admission fails before evicting any analysis or native scratch. Active capture
roots cannot be evicted. The capture scope releases the reservation and removes unretained scratch
on every exit, including cancellation and progress-callback failure. Its cleanup stays owned while
waiting for the state lock, even if the caller is cancelled again during that wait.
When cancellation wins before admission and shutdown has already taken ownership of scratch,
the capture propagates cancellation and leaves scratch removal to shutdown.

Before a workload or semantic oracle starts, the runtime counts regular files in the writable
case directory as part of session usage. The broker scans that entire directory, so its file
limit includes those existing files plus the remaining growth allowance. Files elsewhere in
scratch, outstanding sibling reservations and four slots of headroom reduce that allowance.

Evidence requests admit all selected source sizes and file counts before materializing any bundle.
Active analysis inputs stay pinned during subsequent input acquisition and conversion. Evicting a
handle never removes a scratch source still referenced by another cached analysis or active request,
including a request for one member of a cached bundle. Reused materializations are checked before
an analysis-cache hit can return. Failed requests discard newly acquired, unretained scratch artifacts.
Failed analyses use the same bounded handle cache as successful analyses.

Provider projections have a separate least-recently-used cache bounded by entry count and serialized
bytes. Continuation pages reuse the same immutable bounded projection, while every request still
binds the projection to the Flameox implementation and any external decoder executable digest, and
resolves and hashes its sources before and after analysis. Provider continuations verify the
bounded projection after a cache miss or restart. Cached perf, xctrace, and Nsight
conversions are reused only when the decoder’s timeout, RSS, and output ceilings match.
Page size changes can reuse the conversion. Fresh converter output is
admitted and read in place, then retained as the cached output, so a multi-file export that
fills more than half of the session file ceiling still fits. If the cached output and its
private copy cannot fit together, the runtime reads the cached output in place and verifies it
was not modified. Filesystem failures while preparing or verifying a private
converter input report `IO_FAILURE`. Allocating or writing a cached perf output reports the
same code on filesystem failure. Converter output directories remain request-owned until a
verified export is retained. A directory allocation failure reports `IO_FAILURE` before launch.
Filesystem read failures while verifying or decoding the export report the same code.
Each V8 profile pass verifies the length and digest of the bytes it reads. The pstats and
Compute Sanitizer workers also verify the admitted input before returning a successful result.
Workers that open original inputs receive the admitted file origin in their request. Their replies
preserve `REPOSITORY_IO_FAILURE` and `REPOSITORY_CORRUPTION` for saved payloads. I/O failures
reading worker requests, publishing replies, or reading replies from scratch report `IO_FAILURE`.

Capture performs compatibility, invocation binding, executable, aggregate scratch, and provenance
admission before allocating request scratch or executing workload and oracle processes. These
checks are part of the capture request rather than a separate plan or preflight lifecycle.

## Input and output bounds

Console retention modes and omission accounting are defined in
[storage and evidence](storage-and-evidence.md). Full-output collection uses request-owned disk
files and the existing combined output ceiling. Native artifact growth and decoder bounds still
apply. Workload time/RSS budgets are optional fields on `target.budget`; absent values do not inherit
decoder limits. An explicit timeout and sampled process-tree RSS cap (including the collector) apply
separately to each capture invocation and semantic oracle, not to the experiment as a whole. RSS is
best-effort rather than an OS quota. Timeout and memory termination report the selected budget, and
cancellation and cleanup remain mandatory even when no budget is set.

- analysis accepts 1-32 sources and at most 1,000 rows per call;
- pages retain complete selected rows and capture provenance without a response-byte ceiling;
- continuations bind request arguments, limits, formats, and input digests;
- capture argv, merged environment, explicitly selected timeout, full output, and durable
  provenance are bounded;
- experiment cases and blocks have explicit maxima.

Invalid digests fail before decoding. Decode and format failures never become
empty successful evidence.

Capture execution results identify the cancellation cause, configured threshold, available
observation, unit, and a bounded recovery hint when the broker terminates a process for timeout,
output, memory, writable-growth, or storage-reserve policy.
For a full-console output limit, `observed` counts the bytes the broker read across stdout and
stderr, including bytes beyond the retained prefix. The process may have produced more bytes
than the broker read before its readers settled.

## Repository integrity

Preservation re-hashes every native source to catch mutation after analysis.
Publication validates staged files before atomic rename and validates any
concurrent destination before reuse. Readers validate repository versions,
symlink-free content-addressed topology, the complete manifest shape, manifest
identity, data paths, data digests, artifact metadata, and payload digests.

Readers see no bundle or one complete bundle. Corruption is never repaired in
place or hidden by a catalog rebuild. Abandoned staging is removed only when the
recorded owner process is provably absent.

Repository validation treats persisted JSON as boundary input even when its digest is correct.
Nested request and execution structures are parsed before query, materialization, or MCP projection;
downstream code does not discover malformed state through `KeyError` or `AttributeError`.

## Privacy

All work stays local. Manifests preserve explicit paths, provider identity,
effective requests, digests, and execution provenance, so callers must consider
whether those values are sensitive before preservation. Flameox does not upload
artifacts, launch native viewers, or expose native payload bytes through evidence inspection.
The MCP `inspect_evidence` result is a structurally allowlisted projection: full argv,
environment values, working directories, source paths, and scratch paths remain available only
through explicit local canonical-manifest inspection.

The same rule applies to failures. MCP messages use stable, path-free summaries for unexpected I/O
and dependency errors and do not include raw exception strings. Local exception chaining retains the
cause for debugging without making it part of the agent-visible contract.
