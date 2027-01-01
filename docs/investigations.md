# Investigations and evidence quality

Flameox supplies bounded evidence and experiment structure. The agent owns the
hypothesis, interpretation, and narrative outside Flameox.

## Investigation loop

```text
symptom → explicit artifact or capture → bounded evidence → hypothesis
        → discriminating experiment → supported, refuted, or inconclusive finding
```

An analysis result identifies the operation/provider, exact input digests,
typed evidence blocks, coverage, truncation, limitations, and an opaque
continuation. These fields distinguish what was observed from what an agent may
infer.

## Profiles and claims

Profiles rank where time or memory was observed. They do not prove causality,
semantic correctness, or an improvement. A confirmatory performance claim needs:

- a representative target and environment;
- a declared metric, unit, and estimand;
- compatible source and provider identities;
- preserved samples and effective requests;
- a practical threshold, not only statistical significance;
- an appropriate semantic oracle.

Coverage and limitations remain part of the evidence. Partial capture, provider
sampling, missing symbols, truncation, unsupported platform behavior, or absent
containment must not be silently promoted to complete evidence.

## Experiments

MCP capture tools run the target once by default. Operations whose analysis intentionally composes
multiple artifacts also accept an optional top-level `experiment` design. Single-artifact analyses
do not advertise that field and reject experiments before a target starts. The
CLI accepts the same `ExperimentDesign` object through `capture --experiment JSON` when the chosen
operation supports it. An experiment declares cases, blocks, seed, metric, estimand, practical
threshold, and an optional semantic oracle. Cases are bounded and execute through the same broker
as a single capture. Each block shuffles a fresh copy of the case list using the design seed
plus the zero-based block index. Negative block seeds use their signed decimal text as the RNG
seed. Nonnegative block seeds retain their historical integer-seeded order.

For GPU kernel work, the agent normally compiles and edits with its native coding tools, records
correctness through `inspect_kernel_validation` and `compare_kernel_validation` analysis, checks hazards with an
`inspect_sanitizer_failures` capture, measures representative baseline/candidate cases with a
`summarize_benchmarks` experiment, and profiles only the remaining uncertainty with `inspect_gpu_launches` or
`inspect_gpu_kernel_metrics`. Flameox preserves the verification evidence;
it does not generate kernels, wrap compilers, or decide which optimization to implement.

The runtime accepts `wall_time_ns` and paired `median_difference` or
`mean_difference`. This metric is the complete invoked capture process's wall time, including
collector startup and overhead. Native per-sample benchmark measurements remain separate evidence.
Each non-baseline case is compared with the first declared case within the same blocks.
Failed or oracle-invalid pairs are excluded and
reported as limitations; fewer than three eligible pairs produce a descriptive
estimate without a confidence interval. `point_estimate_classification` describes only the
observed estimate against the practical margin, with `decision_basis=descriptive_point_estimate`
on the experiment metrics block. `within_threshold`
does not establish equivalence; a wide interval may still span material improvement and regression.
The deterministic percentile interval is reported separately and is not a calibrated equivalence
test. Semantic correctness still requires the declared oracle.

Artifact comparison is separate from that experiment result. Capture the representative baseline
and candidate summaries independently, preserve them if they must survive the session, then submit
both sources to the named `compare_benchmarks`, `compare_inference`, or
`compare_kernel_validation` tool. Comparison requires explicit artifact identity. An experiment
owns randomized case order and repeated measurements within one request.

## Paired native metrics

Use `compare_paired_metrics` for two existing `flameox.benchmark-samples.v1` files.
Pass baseline first, candidate second. Each selected series represents a whole block
on one variant. For example, one baseline series can contain the following measurements.

```json
{
  "name": "latency", "unit": "ns", "block_id": "a", "variant_id": "base",
  "dimensions": {"completed": "2", "model": "example"},
  "measurement_clock": "host_monotonic", "synchronization": "not_required",
  "warmups": [200], "samples": [10, 12]
}
```

Include every planned ID in the request, even if both variants failed that block.
For example, for three planned blocks use

```console
flameox analyze compare_paired_metrics /data/base.json /data/new.json --format samples --arguments '{"metric":"latency","unit":"ns","direction":"lower","work_counters":["completed"],"block_ids":["a","b","c"]}'
```

Declare distinct variant IDs and the same producer and version. Each file must have
a single variant for the selected metric. Duplicate or unplanned blocks and ambiguous
variant labels fail admission to the comparison. Use one measured phase and compatible
timing, synchronization, scope, loop, worker, device and thread settings across the run.
Use a fixed set of workload dimensions. Only declared work counts may vary across blocks.
Supply these as user dimensions containing canonical nonnegative decimal integers.
At least one must be positive. In a pair, require equal work, equal measured sample
counts and equal warmup counts. Exclude warmups from the mean. Missing blocks, missing
or mismatched work, nonpositive measurements, unknown timing, and incompatible identities
appear under row `exclusions`. Each pair is checked independently. Across locally matched
pairs, `distinct_work_profiles` counts distinct tuples of declared work counts. Different
counts across blocks are allowed. If other dimensions or protocol fields vary across these
pairs, `aggregate_exclusions` reports `incompatible_block_identities`. The individual
pairs remain visible. Any row or aggregate exclusion suppresses the overall estimate and
interval. The result remains incomplete after the last page.

For each block, subtract the candidate sample mean from the baseline mean for `lower`.
Reverse the subtraction for `higher`. Positive values favor the candidate. The result
reports the median of these differences in the requested native unit. It weights each
block once. For example, observed improvements of 1, −10 and −10 ns give −10 ns even
if the first block has 100 times more inner samples. Differences are computed before
rounding fractional values for display. Retrieve the inputs for individual samples.

For at least six pairs, the two-sided 95% sign interval uses the largest rank k with
P[Binomial(n, 1/2) < k] ≤ 0.025. Its limits are the kth smallest and kth largest
improvements. It assumes independent, identically distributed paired differences.
Neither block IDs nor matching counts verify that assumption, correct outputs, randomized
order, or completed work. Use a semantic oracle and retain the original schedule.

## Scaling

`analyze_benchmark_scaling` is distinct from both workflows. The caller names a declared numeric benchmark
dimension such as `elements`; Flameox groups positive measurements for each compatible benchmark
series while retaining all non-axis dimensions. It pools totals and counts across trials at each
input value before converting the mean to floating point. It then fits
`measurement = coefficient * input ** exponent` in log space. The result reports the observed
input range, point count, exponent, and goodness of fit. A series with fewer than two distinct
positive input values is explicitly inconclusive rather than falling back to a generic benchmark
summary. Each inconclusive row includes a reason and a recovery suggestion. After confirming
that the inputs are sufficiently separated, identical positive means give a constant fit
with exponent zero, the common mean as coefficient and a finite R² score of one by convention.
The fit describes the measured range; it does not establish asymptotic complexity or a
causal performance change.

The scaling capture example uses `benchmark-samples`. Its workload writes a benchmark
samples document to `FLAMEOX_BENCHMARK_OUTPUT` with the same metric at two or more
positive `dimensions.elements` values. Timing a command with pyperf alone supplies no
`elements` coordinates.

For pyperf, the selected axis comes from each run’s native metadata. Runs with different
coordinates remain separate when they use the same benchmark name and loop count.

The omission count includes each measured sample whose value or selected coordinate is ineligible. Warmups are excluded.
Scaling uses stable positive means to avoid overflow from adding finite samples before averaging.
It omits measurements outside its finite numeric range and reports the omission; a series without
enough remaining points is inconclusive. Benchmark comparison returns a typed `LIMIT_EXCEEDED`
when pooled totals or derived ratios exceed the finite numeric range. Reordering samples or
splitting one series into repeated trials with the same identity preserves its mean and ratio. Integer samples from
Flameox benchmark exports and pyperf keep exact sums through aggregation, including byte and
count measurements above the JSON safe-integer range. An integral mean that binary64 would round
is returned as an exact decimal string, including for mixed integer and floating-point samples.
Fractional per-loop byte and count measurements in pyperf exports retain their native values in
sample rows and pooled comparisons.

For a PyTorch benchmark capture, the SDK validates the advertised limits before invoking the
measured callable. Duplicate configuration keys are invalid even when both values agree.
The host timer synchronizes the current PyTorch accelerator before each clock reading when one
is available. The series records this as `device_synchronize`, including on MPS.
Integral JSON numbers such as `2.0` are valid sample and thread counts. Enabling CUDA-event
timing adds a separate series measured on the recording stream. Both events use the stream
selected at the start of the series. The barrier after the end event waits for completion
without changing the interval. When a callable launches work on a second stream, use
`torch.cuda.current_stream().wait_stream(other)` on the recording stream before returning
to include that work. A small event interval alone cannot establish a faster workload.
ROCm builds of PyTorch use the
`.hip_event` suffix, `hip_event` clock and `hip` device type. Both run with the requested intra-op
thread count. Readings must be nonnegative floating-point values that convert to finite
nanoseconds. An invalid reading aborts publication of that measurement. Each series records
the thread count as `intra_op_threads`. Comparison and scaling group
series by this count. Older exports with an unknown count group only with each other.

Comparison and scaling aggregate native samples into per-series summaries inside their
bounded readers. The sample population may therefore exceed the result-row page size without being
silently clipped. The independent native sample and semantic-series safety ceilings still apply.

Benchmark sample rows preserve each observation’s native numeric type. An integer ratio appears in
`value_int` and a floating-point ratio appears in `value_float`. Integer values outside the JSON
safe-integer range use exact decimal strings in the public result.

Each JSON object in a Flameox benchmark sample document must have unique member names.
Import returns `DECODE_FAILURE` for duplicates. The PyTorch SDK preserves the existing file when
it encounters a duplicate while appending a series. On POSIX, a child created with Python's
`fork()` can append to the same capture after its parent finishes publishing or exits.
Completed series remain in the document.

Benchmark append serializes writers within the output directory from the existing-document read
through publication. The runtime-managed output also honors its existing lock file for earlier
SDK versions. Append requires a regular existing output and checks the directory, any lock file,
and the output identity after verifying the staged bytes and before committing. POSIX reads and publication use the
opened directory. If the output name was absent, the first publication requires it to remain
absent at commit.

## Comparison compatibility

Benchmark and kernel comparisons join only complete semantic identities. Units, dimensions,
timing protocols, devices, dtypes, shapes, scopes, phases, and other declared identity axes are not
pooled merely because a metric name matches. The result reports identities absent from one or more
inputs rather than manufacturing a ratio across them.

Benchmark comparison and scaling share the same semantic series identity:
metric, unit, dimensions, scope, phase, loop count, worker, and variant. Scaling
removes only its requested input dimension from that identity. Trial IDs, block
IDs, order within a block, and worker run indices identify repeated samples;
they remain in native evidence and do not split otherwise compatible series.

Inference exports expose digest-only workload and system identities when their native format
provides enough metadata. Known-different identities fail validation by default. A caller may set
`allow_heterogeneous=true` for an explicitly exploratory ratio; the result labels that comparison
`heterogeneous` and retains the differing axes. The metrics block describes the complete input set.
Each comparison row describes its baseline and candidate, with the baseline digest first for each
differing axis. vLLM and SGLang comparisons select a named metric. Within each vLLM latency metric, repeated
entries for the same percentile rank count once. Conflicting values for one rank invalidate the
export. Flat `vllm bench serve` summaries include only the selected latency families.
Client queue time and queue-inclusive end-to-end latency are separate metrics from ordinary
end-to-end latency. Raw per-request arrays do not supply missing summaries.
A reported family must have a mean, median and standard deviation. The reader accepts
flat ranks such as `p99.5_ttft_ms` and validates them alongside percentile arrays.
Omitted families have no rows. Native `model_id` and `tokenizer_id` supply missing identity
fields without exposing the identifiers.

vLLM aggregate-v2 includes burstiness and any reported ramp strategy, start and
end rates in workload identity. The `timed_trace` dataset can schedule requests
by timestamp or use `--no-self-timed`. Both modes export the configured rate
and burstiness. For `timed_trace` or an unknown dataset the reader marks
`workload.self_timed` unavailable. For other named datasets, burstiness
with no ramp fields identifies fixed configuration. Missing burstiness
or an incomplete ramp also leaves identity partial unless another axis differs.
Positive infinity in request rate or burstiness and the string `inf` name
the same setting. Numeric traffic parameters must be finite and nonnegative
apart from these two unbounded settings. Burstiness must be positive.
The reader accepts linear and exponential ramp strategies.

vLLM request goodput measures the subset of completed requests meeting all
latency objectives per second. A goodput greater than request throughput
invalidates the export. To compare goodput, declare the complete objective
set alongside `--goodput` when running `vllm bench serve`. For example, use
`--goodput ttft:100 tpot:5 --metadata 'flameox_goodput_slo_ms={"ttft":100,"tpot":5}'`.
This optional top-level metadata string must contain a JSON object of at most
4,096 characters with one or more distinct keys from `ttft`, `tpot` and `e2el`.
Use finite, nonnegative millisecond thresholds. Malformed declarations and
nonzero thresholds that underflow to zero invalidate the export. The summary
exposes only `goodput_slo_ms_digest` or null.

Only `vllm.request_goodput` comparisons check `objective.goodput_slo_ms`.
The reader can compare declarations but cannot verify that the producer
applied them. It does not infer targets from other metadata or observed
latencies. Without a declaration the metric remains available, with an
unverified objective and partial compatibility unless another axis differs.

For vLLM and SGLang, summaries retain diagnostic metrics but mark coverage incomplete
when no requests completed, vLLM reports failures, or the completed count differs from
the declared prompt count. These exports cannot be compared, even with
`allow_heterogeneous=true`. A flat vLLM export's native `failed` count takes precedence
over inferring failures from `num_prompts`. The summary distinguishes `total_requests`
from `planned_requests` (the declared `num_prompts`, or null). Without either count the reader can only
assess the reported completions and cannot verify the planned population.

Mooncake comparisons select a
request measurement (timestamp, input length, output length, or prefix hash count).
SGLang aggregate-v2 projects only known scalar metrics. Request throughput uses requests/s,
token throughput uses tokens/s, and latency uses milliseconds. A null speculative acceptance
length is omitted. The reader discards the optional server, steady-state and cache metadata
objects. Detailed request arrays remain unsupported. An unbounded request rate
(`Infinity`) is recorded as the `inf` workload setting.
SGLang reports mean observed concurrency as the `sglang.concurrency` metric. Its configured
`max_concurrency` is a workload identity field when present in the export.
Mooncake summaries count every timestamp regression across the trace and report the zero-based
line index of the first one, including when it falls beyond the requested page.
Missing identity axes produce `partial`, not a
claim of compatibility. Prompts, generations, endpoints, and raw model or dataset names remain
excluded from normalized evidence. Failed or cancelled AIPerf records may omit token metrics;
unknown token totals remain null, and incomplete token populations do not establish a workload
identity. Successful records still require their token metrics. AIPerf computes median time to first token from integer nanoseconds.
An even population can have a half-nanosecond median. The result uses exact decimal text when
binary64 would round away that half. The workload identity includes each request’s relative schedule and token counts, including repeated requests.
It is independent of JSONL arrival order. AIPerf's `request_metrics_scope` identifies whether
counts, totals and latency statistics describe all native requests or only a projected prefix.
A truncated native projection leaves the workload identity unavailable. A smaller response page
can still carry metrics and identity for the entire input when the reader processed every request.

## Pytest fixture work

`inspect_pytest_fixtures` records fixture setup and finalizer phases without serializing fixture values.
Each invocation retains its fixture name, scope, test identity, worker, phase outcome, and measured
duration. Session-scoped fixtures therefore appear once per xdist worker, rather than being
mistaken for one global invocation. Aggregate work is summed evidence and can overlap across
workers; Flameox reports the maximum accumulated worker work separately and does not label either
quantity as wall-clock critical-path duration. Interrupted runs preserve incomplete invocations
instead of assigning missing finalizers a zero duration. An import may contain only setup or
only teardown for an invocation. Repeated or reversed fixture phases and outcomes that the
capture plugin cannot emit for that phase produce `DECODE_FAILURE`. A teardown marked
`incomplete` has no measured duration. An import that supplies both is rejected before
its value can contribute to fixture work.

Session completion also retains pytest's nonzero `run_finished.exitstatus`. Repeated phase reports
remain an ordered attempt history; a failed attempt followed by a passing attempt is reported as
flaky rather than allowing the later report to erase the failure. Attempts are grouped by
worker and test identity so replicated xdist executions do not become false retries. Within
one execution, phases advance through setup, call, and teardown. A repeated or earlier phase
starts the next observed attempt. `retried` counts these transitions. `phase_outcomes`
contains the final attempt’s observed phases, and `phase_attempts` retains earlier reports
when retries occur. Collected
test counts describe logical test identities; executed counts include worker replicas. Test
and fixture identities that exceed the character or encoded JSON byte bound retain a prefix
and a digest of the complete identity.

The capture plugin is scoped to the owned pytest invocation and propagated through pytest arguments
to xdist workers; it does not export plugin state that would instrument nested pytest processes.
The fixture teardown timer wraps finalizers registered during fixture setup. Callbacks added
after setup can contribute to the test teardown duration outside that fixture interval.
A completed timing callback proves only that teardown was observed. Fixture success or failure is
combined with pytest's teardown report, and attribution that pytest cannot identify precisely
remains incomplete rather than being reported as a successful finalizer.

Randomization and blocking reduce ordering and environmental bias; they do not
make an unrepresentative workload representative. Failed and partial trials are
evidence and must stay visible in the returned episode. A semantic oracle checks
behavioral equivalence; benchmark timing is not an oracle.

## Identity and preservation

`analysis_id` exists only to preserve or rescue one result during the current process. It
may expire earlier when the bounded session cache evicts it and must not appear in a durable claim.
`evidence_id` binds the effective request,
provider/input identity, data files, coverage, limitations, and episode time.

Preservation is optional but required for conclusions another person or agent
must reproduce later. `inspect_evidence` returns a redacted projection of the canonical manifest inline;
native payloads remain local files addressed by digest.

## Comparisons

Kernel-validation producers retain authority over their declared verdicts, but Flameox checks their
internal consistency. Structurally ambiguous documents, including duplicate semantic measurements,
are rejected. Status or comparator contradictions remain visible as bounded consistency failures and
make the derived summary inconclusive; producer statuses and native JSON remain unchanged. Cases with
no outputs still produce case evidence rows. Kernel summaries and comparisons report incomplete
coverage when any contributing producer omits its coverage declaration or sets it to false.
Matching metrics retain each producer's value and verdict, including exact agreement reported as
positive infinity and unavailable measurements reported as null. Deltas and ratios require two
finite measurements, and ratios also require a nonzero baseline.
