# Storage and evidence

Storage is optional. Analysis and unpreserved capture must not create user data, project files,
SQLite files, or persistent DuckDB files.

## Console retention and disk backing

The default is bounded, memory-backed console diagnostics, not a full-output
file for every execution. Report observed, retained, and omitted byte counts for
each stream, together with whether collection completed without interruption.
Interrupted collection is conservatively incomplete even if cleanup closes the
pipes. After interruption,
the eventual stream length may be unknown; omission counts cover only observed bytes.

Keep native profiles, traces, and other artifacts when the investigation needs
them. Retain full console output only when it is itself the evidence, a semantic
oracle needs it, or the caller explicitly requests it. Use request-owned disk
backing for that full-output case; disk backing is not a universal requirement
for console diagnostics. Native tools may independently require files.

Retention and preservation are separate choices. Preservation makes the selected
evidence durable; it does not enable full console collection or recover discarded
bytes. A preserved bounded excerpt must remain labeled as an excerpt, not a
complete native stream.

`target.console_output` defaults to `diagnostics`; `full` explicitly selects full
retention. Process-output capture and semantic-oracle inputs select full retention
automatically. An oracle's own console output remains diagnostic unless the caller
selects `full`. CLI capture exposes the same choice as `--console-output`.

Diagnostics retain at most 4,096 bytes per stream, lowered further to fit the
request's provenance budget. Text uses UTF-8 replacement decoding; byte counts
describe the original stream, not the encoded size of the decoded excerpt.
Full streams have `output_streams` metadata. Each recorded byte count must match its retained
stdout or stderr file, including oracle logs and partial prefixes. For excerpts,
`console_diagnostics` counts must agree with the retained text under UTF-8 replacement decoding.
`inspect_evidence` exposes counts and completeness, not excerpt text.
Failed captures with no native artifacts can still preserve their diagnostics,
execution outcome, and analysis failure without creating placeholder log files.

If inline preservation fails because the repository is corrupt, unsupported, or
unwritable, the completed capture remains in the session. The typed failure includes
`details.analysis_id`; use it with `rescue_evidence` and a new evidence directory
before restarting. Retrying publication does not require another workload execution.

## Repository layout

The first explicit preservation creates exactly:

```text
<user-data>/flameox/
├── repository.json
├── artifacts/sha256/<prefix>/<digest>/
│   ├── artifact.json
│   └── payload
├── evidence/sha256/<prefix>/<evidence-id>/
│   ├── manifest.json
│   └── data/...
└── .staging/<process-session>/<publication-id>/
```

`repository.json` contains only `format_version` and `created_at`. It does not bind the repository
to a project path and is not mutable lifecycle state. The default follows the platform user-data
location. Empty or relative platform data directories fall back to the user profile.
`FLAMEOX_DATA_DIR` overrides the platform default. Parent traversal in that directory follows the
native filesystem. Traversal through a missing entry or non-directory prevents durable access to
that store. Session-only analysis remains available.
Flameox never creates or edits project Git files.

Repository and artifact metadata are limited to 64 KiB each. Evidence manifests allow
64 MiB for source layouts and execution receipts. Readers enforce these limits on the
open file before decoding UTF-8 JSON, including whitespace. Larger documents return
`LIMIT_EXCEEDED`, including in existing stores. Publication checks the encoded manifest
before installing any artifact.

Stored capture working directories retain the recording host’s POSIX or Windows spelling.
Reading and replaying preserved inputs does not require that directory to exist on the reader.

## Identities

Artifact identity is the lowercase SHA-256 of native bytes. An artifact bundle
contains the exact payload and metadata needed to validate its digest and size.
Multi-file native inputs remain separate content-addressed artifacts whose
manifest layout binds their relative paths. New bundle digests sort POSIX path components
case-sensitively on every host. Readers also recognize format-4 digests produced with the
former Windows ordering when checking an existing source identity. An `EvidenceSource` rebuilds such a
bundle only in session scratch, so NVBench and similar directory formats remain
reanalyzable without introducing a mutable repository checkout. If the scratch volume cannot
represent the member names distinctly, replay returns `IO_FAILURE`. The preserved evidence
can be replayed on a volume that supports the layout.

Derived identity keys retain wide native integers using typed decimal tags,
without rounding them or conflating them with strings. Native JSON objects that
contain the reserved integer or object tag keys are escaped, so they cannot
impersonate those encodings. Ordinary I-JSON identity bytes remain unchanged;
canonical persisted manifests and native artifact hashes use their existing
representations.

When an analysis composes independently preserved bundles, their source-local artifact roles may
legitimately collide, including a bundle composed with one of its own members. Publication checks
both logical and expanded artifact roles. If either collides, it assigns deterministic
`source-NNNN/` namespaces to the source groups together. Relative paths are explicit layout fields,
not parsed from newly published roles. Analysis inputs retain their original roles and identities.

Evidence identity is SHA-256 of the RFC 8785 canonical manifest body. Readers verify the stored
body and its validated projection against that identity, including the JSON types of nested fields. The body
contains operation/provider identity, input digests, effective capture and
analysis requests, the evidence-episode timestamp, data-file digests, coverage,
and limitations. Process-local handles such as `analysis_id` and continuation
tokens are excluded from preserved data. A capture and a separate analysis of its native
files have distinct session handles. Preserving the capture records the execution, while
preserving the analysis records the projection of those files.

Content identity does not establish schema validity. Readers parse the complete manifest shape,
including nested capture targets, executions, analysis inputs, offsets, and failure records, before
querying or projecting it. A self-consistent manifest with a correctly recomputed evidence ID but an
invalid nested request is repository corruption. Each JSON object in repository metadata must have
unique member names. Inventory operation and kind must agree with the recorded requests, and
returned row counts cannot exceed observed counts. Successful analyses inventory their ordered
analysis inputs. Failed capture analyses inventory every retained source, including console files
that were outside the requested analysis.

Published capture executions carry terminal verdicts. A recorded exit includes elapsed wall
time. Workload and oracle limit receipts bind the termination kind to its measurement unit and
process failure code. The configured threshold is positive. An observed measurement is
nonnegative, and the availability flag distinguishes zero from an unavailable measurement.
Retained workload and oracle console files require their
matching full-output receipts, and those receipts must account for both stream files.
Canonical console roles must identify a recorded execution.
Capture and oracle verdicts must agree
with their process outcomes, required artifacts and retained failure reasons. Experiment receipts
are recorded in ascending block order, preserving the observed case order within each block. Each workload argv
must match the case override or the target default. An oracle receipt must identify the declared
oracle command, and every successful execution with a declared oracle must have its receipt.
An expected native output is missing when its lookup reports absence. Other lookup errors
reject the native output bundle and preserve the available console evidence.
Each execution records at most one missing or rejected native output. The two outcomes are
mutually exclusive even when the execution also recorded a process failure.
Each retained capture source identifies a recorded execution and its capture provider.
An execution with a missing or rejected native output can still retain its console files.
A source with a console name must be a text file backed by that execution's retained stream
receipt, or by its oracle's receipt for oracle streams.

Format 4 requires one reference to `data/analysis.json` with media type
`application/vnd.flameox.evidence+json;version=4`. Declared data paths are unique, and each
native artifact reference carries the same format version as its manifest.

The stored envelope adds `format_version` and `evidence_id`. The canonical manifest remains the
local repository and CLI contract. The MCP `inspect_evidence` tool exposes a separate redacted
projection inline so durable provenance is not confused with agent-visible metadata.

The projection retains immutable identities, digests, capture and analysis status, coverage, and
provider identity. It replaces capture requests with digests and bounded status fields and never
returns argv, environment values, working directories, input paths, or scratch paths.

## Publication

Preservation and rescue retain the file count measured for each native directory at admission.
If a directory gains enough files to exceed that count, publication reports
`MISSING_OR_CHANGED_INPUT` before hashing its members.

Repository metadata is staged beneath the session's `.staging` directory and created
exclusively at the repository root. Artifact and evidence directories are assembled beneath the same-filesystem
`.staging` tree. Files are flushed and fsynced, the complete staged bundle is
validated, then its directory is renamed into an unoccupied content-addressed destination.
A filesystem that cannot rename without replacing an existing entry fails publication. On POSIX
publication opens each destination parent component relative to the checked store directory without
following symlinks, renames into that descriptor, and rechecks that the path still names it before
reporting success. The manifest becomes visible only with complete data.
Renaming our validated stage does not require hashing it again. If a concurrent publisher wins
instead, its destination is independently validated before reuse.

Concurrent identical publications converge on one destination and validate it.
An existing payload or manifest that differs from its content identity is
repository corruption. A visible entry can outlive a failed directory sync.
Publication verifies reused entries and completes their directory sync before
reporting success. Repeating `preserve_evidence` for the same session
analysis revalidates the immutable bundle and returns the same evidence reference.
If the final evidence directory sync failed, the active analysis retains the
exact evidence ID. A retry can verify and sync that published bundle after the
original inputs disappear. The pending reference expires with the session analysis.

Every bundle is independently valid and retained. There are no generations,
HEAD refs, commits, mutable indexes, catalog locks, trash manifests, or general
GC. Startup may remove another staging owner only when its recorded process ID
is provably dead. Each cleaner claims the directory under an unoccupied name containing its own
process ID before removing it. A later cleanup can reclaim this directory if the cleaner exits early.

## Queries and inspection

Before first publication, queries leave a missing root or an incomplete set of valid empty layout
directories untouched. A file or symlink in place of a required directory, unexpected content in
the artifact or evidence namespaces, or published bundles without repository metadata indicate
repository corruption. Concurrent publishers may already have work in their staging directories.

`query_evidence` sorts the manifest inventory deterministically and computes an
inventory digest before filtering. A continuation is bound to that inventory;
mutation makes it stale rather than silently changing the page. Filters cover
evidence kind, operation, provider, input digest, and time bounds. The provider
filter matches either the analysis provider recorded in the manifest or, for
capture evidence, the capture collector ID recorded in its target provenance.

Cursor offsets are strict non-negative integers and must identify an item inside the bound
inventory. An offset at or beyond the inventory end is invalid rather than an empty successful
page; an empty page therefore means that the valid remaining inventory contains no matches.

`inspect_evidence` validates the canonical manifest for an exact evidence ID and returns its
redacted projection inline. `flameox evidence show` remains the explicit local administrative view
of the full canonical manifest. Missing or corrupt evidence returns a structured tool failure.
A filesystem outage while reading saved metadata or payloads reports
`REPOSITORY_IO_FAILURE`. Missing required components and invalid saved contents report
repository corruption.
Native payload bytes remain local; their digest and source selector are visible in the projection.
Evidence references contain IDs rather than resource URIs.

Agent projections expose an opaque `source` accepted unchanged by analysis tools for each artifact,
plus `logical_sources` for explicit selection and ordered `analysis_sources` for the bounded original
analysis. Selectors address immutable manifest positions, not hashes of private roles that could
be checked against guessed filenames. File selectors always select exact members, even when a
filename contains the directory-role delimiter. Manifests include `source_layout`: each source
declares its file/directory kind, exact artifact indices, relative member paths, and identity,
with an ordered mapping for
the original analysis inputs. Empty directories retain their metadata without inventing a native
payload, and re-preserving a selected member retains its file identity. Readers validate membership,
digests, sizes, and analysis mappings. Each analysis input has its own logical source position,
even for repeated inputs with identical bytes. Layouts and relative paths are required; readers never infer
membership from role strings. Omitting the selector chooses the sole recorded analysis input.
Records with zero or several analysis inputs require an explicit selector from `inspect_evidence`.
During replay, an outage reading an original payload reports `REPOSITORY_IO_FAILURE`.
If the payload disappears or changes after verification, replay reports `REPOSITORY_CORRUPTION`.

Directory previews and Triton cache bundle analyses order members by relative POSIX path components
on every host. Restart older pages from the beginning because their offsets used the host’s path order.

Member paths are normalized relative POSIX paths that must be encodable as UTF-8. They cannot have
a drive, root, backslash, or parent traversal. Analysis rejects a native directory containing an unsupported member path with
`INVALID_INPUT` before it hashes member contents. Members must be distinct and prefix-free.
A bundle cannot contain both a file `a` and another file `a/b`. Readers reject impossible
layouts as repository corruption before materialization.

CLI replay and preserved continuations select the recorded inputs from manifest metadata.
Analysis admits the aggregate input and scratch budgets before verifying the selected payloads
and materializing directory members. Full evidence inspection verifies the complete bundle,
including other payloads and derived analysis data. Materialization uses bounded copies into session-owned staging
and never writes more native bytes than admitted. A failure to verify the scratch copy reports
`IO_FAILURE`. Authoritative manifest and payload checks determine repository integrity.

Corruption remains fail-closed. Runtime errors include the selected configuration source, a
path-free store identifier, and recovery instructions. `flameox evidence location` prints the
resolved directory locally without reading or initializing the repository. Restore the original
store from a known-good backup, or select a distinct empty store with `FLAMEOX_DATA_DIR` and
restart/reconnect. Before restarting a live process that still owns needed session evidence, call
`rescue_evidence` with that analysis handle and the distinct empty store. Rescue uses normal bounded,
validated, atomic evidence publication without changing the active configured repository. A live
session can also rescue an already-preserved bundle whose store metadata becomes unusable: its
recorded evidence ID pins the independently verified manifest, derived data, and native artifacts.
An existing rescue destination is verified against the session’s recorded evidence ID, even if
the original store is offline. The session records the identity and continuation after renaming
the rescue directory. If the parent-directory sync fails, retry verifies that publication and
retries the sync using the recorded identity, even after the analysis expires. Publishing a new destination releases directory copies acquired
for the rescue on success and failure. Live analyses keep their scratch inputs. Switching
stores does not recover evidence that was not preserved or rescued. Do not delete existing data or
synthesize replacement metadata.

## Repository format

Repository format `4` records the same task name used by runtime, CLI, and MCP in `operation`.
Analysis inputs bind their file or directory kind as well as their native digest. Unsupported
repository, artifact, and manifest versions fail before contents are trusted.
