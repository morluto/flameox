# Regression properties and state transitions

The baseline is `c7ea167`. Its ancestry contains 523 commits, including 189 non-merge commits
with subjects starting with `fix`. Individual commits can repair several independent behaviors.
At the time of the audit the available Git refs contained 550 commits and 200 such fix subjects. Eleven
fix commits outside the baseline ancestry are recorded under their squash commits below.
The tables index those commits and selected fixes embedded in squash or breaking-change commits.
The index describes the evidence for each **behavior**. Sharing a row with a generated test does
not establish every assertion in a historical patch.

## State transitions

| Owner | Event and prior state | Result |
| --- | --- | --- |
| [Pytest session](../src/flameox/providers/pytest_session.py) | Active or finished stream receives a finish | Finished with the last valid integer exit status. A finish without an integer retains the preceding status. |
| Pytest session | Any state receives interruption or internal error | Interrupted. Later finishes update the recorded exit status and retain the interruption. Other events leave state unchanged. |
| [Capture outcome](../src/flameox/capture_outcome.py) | Process settles, outputs are inspected | Broker errors, nonzero or unavailable exit, missing outputs, or rejected outputs produce failure. A successful process with its required outputs becomes eligible for the semantic oracle. |
| Capture outcome | An eligible capture has an oracle | A zero exit with no broker error passes. A failed oracle makes the capture fail. Only terminal executions enter published evidence. |
| [Evidence rescue](../src/flameox/runtime.py) | Existing destination and known receipt | Verify the receipt in that repository, including after session cache eviction. |
| Evidence rescue | Live analysis and new destination | Stage, publish and verify. This also applies when a previously published destination has moved. A preserved analysis recovers native sources from its repository. |
| Evidence rescue | Live analysis, existing destination, no receipt | Verify the expected immutable evidence identity before adopting the destination. |
| Evidence rescue | No live analysis and no surviving destination with a known receipt | Return an expired-session failure. Reject overlap with session scratch or the configured store before selecting a transition. |
| [V8 CPU traversal](../src/flameox/workers/v8_profiles.py) | Enter an unseen node | Schedule its aggregation, then enter its children. At aggregation every child has a subtree total. Reject duplicate parents, missing children, and unvisited nodes. |
| [Broker process result](../src/flameox/process_models.py) | Observe a return code | An absent code leaves termination unreported. A negative code records a positive signal number. Any other code records an exit. Resource cancellation and child termination are recorded separately. |
| [Typed worker](../src/flameox/workers/protocol.py) | Read a bounded request, validate its identity and payload, run handler | An invalid envelope exits before publishing a response. A handled failure or validated success publishes the corresponding tagged response with its request identity. |
| [SARIF document](../src/flameox/adapters/sarif.py) | Root map opens, then closes | Unseen → open → closed. A partial document remains incomplete. A malformed result URI is counted against that result. |
| [Client setup](../src/flameox/setup.py) | Plan, prepare, compare original bytes, apply | Verify the planned launcher and its environment. Byte changes visible at the final pre-write comparison invalidate the plan. A current registration keeps its original bytes. |

### What can be proved

The pytest completion check explores pairs of implementation states and independent history facts
until the set stops growing. It checks each outgoing event before discarding an already visited
pair. By induction on stream length, every sequence over that event alphabet produces the specified
completion and exit status. The alphabet includes two distinct nonzero statuses so overwriting an
earlier status is observable. The reducer only tests whether a supplied code is an integer and
whether it is zero. Substituting another nonzero integer changes only the carried payload. This
proof applies to the reducer. Real xdist tests exercise the producer and both consuming projections.
[Executable model check](../tests/providers/test_pytest.py)

For paired wall times, each eligible block contributes the integer difference `candidate - baseline`.
Adding the same integer to both operands leaves that difference unchanged. With the same seed,
every bootstrap draw therefore sees the same values. The previous implementation converted each
operand to float before subtracting. Baseline `2**53` and candidate `2**53 + 1` then produced a
zero difference. [Paired-estimate properties](../tests/test_experiments.py)

For native JSON identities, the integer extension and escaped-object extension use distinct keys.
An object containing either reserved key is itself escaped as a sorted sequence of key/value
pairs. A decoder can therefore distinguish each extension and recursively recover its children.
Induction on successfully encoded finite JSON trees establishes that a tagged wide integer cannot collide with a
literal user object or a string through this encoding. This claim concerns the encoded value before
hashing and the ordinary numeric equivalences of RFC 8785 still apply.
[Identity properties](../tests/test_canonical.py)

For an accepted V8 CPU forest, each sample contributes once to its native node's self count.
A leaf has that same inclusive count. At a parent the postorder traversal adds its self count
to the completed counts of its disjoint child subtrees. Induction on subtree height gives the
number of samples in that subtree. Grouping by frame sums these node totals, so recursive
occurrences can contribute multiple times to a frame's inclusive count. The argument applies
before the final top-row limit. [V8 traversal properties](../tests/providers/test_v8_profiles.py)

For a diagnostic stream of length `n` and retention limit `L`, the retained length is
`min(n, L)`. Appending a chunk of length `k` adds exactly `min(k, max(0, L - n))` bytes to
the retained prefix. Starting at zero, induction over chunks gives identical prefixes and byte
counts for every partition of the same stream, independently for stdout and stderr.
[Broker output properties](../tests/execution/test_diagnostics.py)

The [SMT-LIB proof obligations](../tests/proofs/accounting.smt2) ask for counterexamples to
paired-difference translation, diagnostic growth, and shared-budget conservation in quantifier-free
linear integer arithmetic. Run `z3 tests/proofs/accounting.smt2`. All three queries return
`unsat`. They verify the integer formulas for inputs of any magnitude. The Python properties
exercise the corresponding implementations, including the conversion to presentation floats
and the bytes actually drained from real subprocesses.

Request limits have seven independently optional fields. The [runtime check](../tests/test_request_properties.py)
visits all 16,384 combinations of omitted, lower, equal, and excessive settings. It applies the
returned patch once and checks every effective value. The [SMT obligation](../tests/proofs/request_limits.smt2)
rules out a counterexample for any ordered real-valued request and ceiling in one field. Applying
the same rule independently to every field gives the product result. The finite check exercises
the actual Python model, including omission and duration handling.

### Historical controls

Small projections of five historical regressions were also executed against each named commit and its
first parent, using the same Python environment. Before `aba355e`, a wide integer and a literal
tag object produced the same digest. Before `237c6f7`, comparing an empty baseline series
raised a division-by-zero exception. Before `746f926`, a wide timestamp serialized as a JSON
number. Before `6cbd0cd`, an unresolved sample caused the reader to reject a profile that also
contained resolved frames. Before `63d5711`, a sample weight of `2**53 + 1` lost one unit in
the self-weight projection. Each control passed after its corresponding commit. Other table entries identify
current coverage and have not all been replayed against their historical parents.

## Historical coverage

**Generated** means a test constructs inputs or action sequences and checks an independent
oracle. **Finite** means a test enumerates the stated domain. **Examples** include integration
tests with real subprocesses, native artifacts, and fixed configurations. **Retired** means the
original entry point or behavior was removed. A group can require several kinds of evidence.

| Current behavior | Historical commits | Evidence and remaining limits |
| --- | --- | --- |
| Lossless native values, literal JSON keys, SARIF coordinates, bounded previews | `aba355e`, `22e5f70`, `72437de`, `cc78273` | Generated identity contexts, streaming locations and paginated decimal values. Finite SARIF permutations check field order, rejected URIs, exclusions, and row limits. Coordinate and CSV edge cases have examples. [Canonical](../tests/test_canonical.py), [SARIF](../tests/providers/test_source_evidence.py), [preview and replay](../tests/test_evidence_handoffs.py) |
| Pooled benchmark identity and arithmetic, including NVBench and kernel comparisons | `c45bb1f`, `a38e744`, `237c6f7`, `bfaf259`, `d2d0ee3`, `ca70cf1`, `26af0a4`, `78ac1fa`, `ff898b4` | Generated cohort intersection, pooling, row limits, and repeated finite means. Finite kernel comparator verdicts include equality and positive infinity. Generated NVBench sidecars check exact population and declared count. Scaling and XML decoding have separate examples. [Benchmarks](../tests/providers/test_benchmarks.py), [kernel](../tests/providers/test_kernel_evidence.py), [NVBench](../tests/providers/test_nvbench.py) |
| Inference identity, failed records, finite comparisons and reader availability | `a64c830`, `61f87cf`, `65c3a45`, `e7e8300`, `a6ddeab` | Generated mean preservation for repeated measurements and unit ratios for equal cohorts. Prefix ordering, one-sided identity, omitted metrics and reader availability have native examples. [Inference](../tests/providers/test_inference_exports.py) |
| Sample and frame attribution, complete Node profile collection | `c7ea167`, `d4411ef`, `1070178`, `249ff6a`, `63d5711`, `7ae9256`, `6cbd0cd` | Generated weighted stacks, recursive edges, V8 call trees, file and byte budget boundaries. Generated pstats call counts and native recursive cProfile edges check exact ordering and distinguish primitive and total calls. Malformed edges, heap attribution and forked captures also have examples. [CPU](../tests/providers/test_cpu.py), [V8](../tests/providers/test_v8_profiles.py), [Node](../tests/providers/test_node_capture.py) |
| Trace time windows, native encoding and vendor table selection | `890b8d7`, `07c911f`, `746f926`, `685259d`, `72eb97d`, `2c87e65` | Generated signed-64-bit window serialization and native span overlap in binary and JSON OTLP. Vendor table identity and missing reader behavior have examples. The original managed extraction and symbol-download workflows require their original vendor environment. [Window contracts](../tests/test_request_properties.py), [OTLP](../tests/providers/test_otlp.py), [Nsight](../tests/providers/test_nsight_systems.py) |
| Pytest completion, test identities, fixtures and SDK observations | `660d54f`, `d5c0d71`, `a962a96` | Finite state exploration for completion. Generated nested SDK phases check unwinding on both normal return and workload failure. Worker attribution, flaky retries, event bounds, and fixture teardown have producer/consumer examples. [Pytest](../tests/providers/test_pytest.py), [SDK](../tests/test_sdk.py) |
| Continuations, cache binding, immutable publication, query pagination | `4724397`, `3463af4`, `dbe27ce`, `5f0af7f`, `436a53e`, `e209e6f`, `96935bf`, `b5415d2` | Generated preserve–restart–replay and repository action sequences. Changed reader identities, recursive tokens, and caller mutation have examples. [Repository](../tests/test_repository.py), [handoffs](../tests/test_evidence_handoffs.py), [runtime](../tests/test_runtime.py) |
| Native inputs, complete source membership, immutable store layout | `c668803`, `a1d17df`, `c8d13a5`, `f1fc36e`, `f075610`, `d6f153a`, `3533eac`, `b7e7801`, `eaad8ae`, `8cafe2a`, `5f7863f`, `2dd90bc`, `e2e64ab`, `a156a28` | Generated changed-input publication and byte identity. Missing members, FIFO substitution, source-kind changes, atomic interruption, and malformed layouts have fault-injection examples. Older commits also address removed generation paths. [Store](../tests/test_repository.py), [manifests](../tests/test_evidence_contracts.py), [bound reads](../tests/execution/test_bound_execution.py) |
| Rescue and post-capture failure recovery | `e28480f`, `0be7fc0`, `2a05ef7`, `6a56430`, `382f67a`, `7bf1cc3`, `d62d35a`, `cab2f6b` | Finite scratch-alias cases, publication after moving a rescue store, restart and byte checks. Native analysis failure, damaged metadata, redaction and CLI/MCP handoffs have integration examples. [Rescue](../tests/test_evidence_contracts.py), [stdio](../tests/mcp/test_evidence.py), [native recovery](../tests/test_native_capture_recovery.py) |
| Budgets, cancellation, filesystem observations, descendant cleanup | `f79b290`, `c8f02dc`, `1cc651d`, `83e163c`, `3702106`, `7654317`, `6ecd3d4`, `be71bf5`, `3232381`, `04a688b`, `a4ba266` | Finite root relationships and terminal verdicts. Generated native streams check exact retained prefixes and observed, omitted and retained byte counts. Real process tests exercise cancellation, inherited pipes, output limits and disappearing files. Concurrent OS schedules and unavailable metrics remain outside the finite models. [Broker](../tests/execution/test_broker.py), [budgets](../tests/test_workload_budgets.py) |
| Capture admission, execution failure, paired experiment evidence | `ea025e2`, `00b256a`, `1bd5f66`, `0d648f7`, `c121b64`, `4205014`, `850bbe5`, `507aaf0`, `ae078ad`, `6a0448b` | Finite capture and oracle verdicts, generated paired block estimates. Environment admission, executable substitution and diagnostics have process examples. Some original scheduling/fault workflows have been removed. [Verdicts](../tests/test_capture_failure_status.py), [paired blocks](../tests/test_experiments.py), [admission](../tests/test_runtime.py) |
| Setup configuration publication, profile selection, pin verification and preparation | `0544961`, `5004163`, `dc34beb`, `c8e7a64`, `f375b3d`, `55e5638`, `c4965a2`, `ccc6514`, `634d76e`, `efc9b9b`, `410ba62` | Finite line-ending edits, typed OpenCode launcher repairs, byte preservation and idempotence. Installed CLI tests exercise profiles, cancellation and installer failures. Windows paths need a matching host. [Setup](../tests/test_setup.py), [setup CLI](../tests/e2e/test_cli_setup.py), [update CLI](../tests/e2e/test_cli_update.py) |
| Transport schemas, capture admission guidance, limits and recovery | `919b761`, `ebd0e72`, `e87dcff`, `f5733c6`, `f518277`, `b1fdfe5`, `2b7e166`, `3761fb5` | Generated schema/runtime checks for numeric windows, RFC3339 query filters, and single-step recovery across all lower-only limits. Real stdio and CLI tests cover named tools, errors, redaction and examples. [Properties](../tests/test_request_properties.py), [stdio](../tests/mcp/test_transport.py), [CLI](../tests/e2e/test_cli_investigation.py) |
| Memory, GPU and managed provider workflows | `5480a91`, `4bed2fd`, `7209287`, `b79a5c8`, `345ea8e`, `f063efa`, `6b06201`, `7bbc09f`, `68736d2`, `bdfa8b0`, `ce18b97`, `4191c71`, `cd20617`, `234b630`, `e9d6b8a`, `cda4cf1`, `05f49d6` | Finite Memray frame and row budgets check that every retained frame is referenced and every measured frame is present. Examples cover allocation counts, reader binding, bounded export and retry. Original managed viewers and workspace recipes are retired. Vendor permissions, provisioning and hardware need matching environments. [Memray](../tests/providers/test_memray.py), [preparation](../tests/test_provider_preparation.py), [conversions](../tests/test_native_conversions.py) |
| Workload launch semantics | `873544a`, `73f87a7`, `1ebb86e`, `afa18ff`, `f8baa91` | Generated argument vectors round-trip through the real broker and interpreter. The isolated interpreter and native output have process examples. The old Torch launcher was removed. [Broker](../tests/execution/test_broker.py), [pytest workload](../tests/providers/test_pytest.py) |
| npm launcher and package metadata | `69ef4e1`, `a77a718`, `f367d2f`, `d05bab4`, `ae6160d` | Finite argument vectors and child exit codes for both bootstrap commands, plus installed dependency checks. [Bootstrap](../npm/test/bootstrap.test.cjs), [release metadata](../tests/test_release_metadata.py) |
| Release automation, dependency updates and CI | `2d96fa3`, `395afa0`, `443d75b`, `719e1e1`, `334cb64`, `7f923a5`, `7a58b2b`, `561e34c`, `d307dbc`, `9b2f95b`, `81d8577`, `aa69685`, `e8cbcc5`, `9aa986c`, `ada1f4c` | Release pins and package contents can be checked locally. Registry propagation, token permissions, hosted retries and historical dependency advisories have no equivalent proof from a runtime property. [Release metadata](../tests/test_release_metadata.py), [workflows](../.github/workflows) |

### Fixes on other locally available refs

The squash messages retain the original subjects, including multiple fixes in a single merge.

| Baseline commit | Original fix commits | Contract |
| --- | --- | --- |
| `382f67a` | `85945c6`, `2ccc81a`, `a27f42e`, `49bd0ec`, `4cebd2a` | V8 coordinates and sample identity, process cleanup, MCP discovery and handoffs, dependency locks |
| `cab2f6b` | `076b657`, `7ce4403`, `2f42550`, `3e0485b` | Rescue retries, captured source identity, recovery and tool contracts |
| `c34eccd` | `a6bd07a` | Historical proc-stat and sample-key parsing |
| `8cafe2a` | `3ebbc25` | Artifact and generation paths |

### Fixes embedded in other squash messages

| Commits | Fixes named in the original messages | Current evidence |
| --- | --- | --- |
| `24b6533`, `7faed6a` | Ownership, bounds, projection identity, native comparison dimensions | [Handoffs](../tests/test_evidence_handoffs.py), [NVBench](../tests/providers/test_nvbench.py), [workload budgets](../tests/test_workload_budgets.py) |
| `5013dbc`, `4704e69` | Capture admission and shared reader readiness | [Admission](../tests/test_runtime.py), [transport](../tests/mcp/test_transport.py) |
| `854576c`, `2f9f1f4`, `06df5f6` | Preparation cancellation, planned environments and failure diagnostics | [Setup](../tests/test_setup.py), [installed CLI](../tests/e2e/test_cli_setup.py) |
| `c7b584f`, `d25e5d6` | CI dependencies, release version planning and overrides | [Package metadata](../tests/test_release_metadata.py) and hosted release workflows |
| `4bad873`, `712af1e`, `4ec9501` | Pagination, cancellation and recovery, optional readers, process timeouts and old managed operations | [Handoffs](../tests/test_evidence_handoffs.py), [capture](../tests/test_capture_failure_status.py), [broker](../tests/execution/test_broker.py). Old lifecycle operations are listed below. |
| `b5bc2c2`, `32bff54` | Typed callbacks, preparation plans and unavailable resource samples in the old application | Original application and comparison workflows were replaced. Current resource and capability records have distinct contracts. |

## Removed or replaced behavior

The workspace replacement in `4bad873` removed the mutable workspace, detached-operation manager,
generation directories, fault sidecars, reductions, and several launchers. The direct-tool change
in `117ca2a` replaced the consolidated MCP tool. Launcher compatibility was removed in `632524d`.
These changes matter when deciding whether a historical reproducer still has a production entry
point. Some commits also touched APIs that survived.

| Original behavior | Historical commits | Current scope |
| --- | --- | --- |
| Workspace initialization, config migrations and Windows workspace imports | `694e871`, `323d143`, `c0c9493`, `6f43e86`, `d3775b3`, `190ee3c`, `20554b1` | Explicit-source intake and immutable repository publication replace import/generation semantics. Windows import-specific behavior cannot be established by POSIX tests. |
| Detached idempotency, terminal revision arbitration, leases, quarantine, durable reduction retries and trial lookup | `1b8a356`, `4202559`, `3eb5098`, `eafd1e4`, `beea888`, `6aa369c`, `7553d42`, `069e7f1`, `641e31e`, `eaef116`, `003d88e`, `5061b5d` | Current capture is request-owned. Current process cleanup and publication tests exercise different lifecycle contracts. |
| Fault proxy, staged fault schedule, reducer and managed replay workflows | `98c2a23`, `112de58`, `f25aa2f`, `21d3c9c`, `b6f42d0`, `600c2cf`, `32ef332` | Native analysis of explicit artifacts survives. Original sidecar, scenario and pipeline recipes are absent. |
| Frozen run comparisons, old availability snapshots and workspace process metadata | `93c4c38`, `5ae2017`, `2da0a2d`, `c34eccd`, `233c4ad` | Current inventory distinguishes absence from empty results. The old Linux proc-stat parser and workspace records have no direct entry point. |
| Managed upgrades, runtime activation journals, setup preselection, consolidated inspect and review guidance | `563d492`, `2b7aaf1`, `780afe0`, `5a30120`, `088ae67`, `639f486`, `21db1ec`, `7e87067`, `3729c0f`, `3da508f`, `03485d7`, `c6521c6` | Setup edits an explicitly selected registration, update verifies the release pin, and MCP advertises named tools. |
| Corrected test expectations | `d755468` | Historical missing-Torch-step expectation belonged to the replaced capture workflow. |
