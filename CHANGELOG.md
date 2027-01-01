# Changelog

All notable changes to flameox are documented in this file.

## [0.2.12] - 2027-01-01

### Bug Fixes

- **pstats:** Flag negative timings before filtering and ranking (#1018) ([#1018](https://github.com/morluto/flameox/pull/1018))
- **inference:** Compare vLLM traffic and declared goodput objectives (#1015) ([#1015](https://github.com/morluto/flameox/pull/1015))

### Features

- **benchmarks:** Compare native metrics by planned work-matched blocks (#1016) ([#1016](https://github.com/morluto/flameox/pull/1016))
- **trace:** Align PyTorch host steps across distributed ranks (#1017) ([#1017](https://github.com/morluto/flameox/pull/1017))
## [0.2.11] - 2026-12-28

### Bug Fixes

- **nsight:** Preserve source filenames and stable launch locations (#1004) ([#1004](https://github.com/morluto/flameox/pull/1004))
- **execution:** Keep follow-up process receipts bound to the observed identity (#1000) ([#1000](https://github.com/morluto/flameox/pull/1000))
- **v8:** Identify missing ranking inputs and distinguish empty samples (#999) ([#999](https://github.com/morluto/flameox/pull/999))
- **benchmark:** Preserve workload coordinates in the scaling capture example (#997) ([#997](https://github.com/morluto/flameox/pull/997))
- **inference:** Preserve selected vLLM client queue latencies and scientific percentile keys (#993) ([#993](https://github.com/morluto/flameox/pull/993))
- **perf:** Check sampling access and preserve specific collector denials (#986) ([#986](https://github.com/morluto/flameox/pull/986))
- **nvbench:** Qualify the bound benchmark before supplying output arguments (#984) ([#984](https://github.com/morluto/flameox/pull/984))
- **pytest:** Validate fixture identities before ranking hides malformed events (#981) ([#981](https://github.com/morluto/flameox/pull/981))
- **capture:** Check dependency admission in the declared Python interpreter across five providers (#979) ([#979](https://github.com/morluto/flameox/pull/979))
- **update:** Restore legacy uv requirement parsing and handle malformed editable metadata (#973) ([#973](https://github.com/morluto/flameox/pull/973))
- **runtime:** Keep failed progress notifications from discarding completed capture receipts (#972) ([#972](https://github.com/morluto/flameox/pull/972))
- **evidence:** Recover paired experiment outcomes on redacted inspection (#962) ([#962](https://github.com/morluto/flameox/pull/962))
- **benchmark:** Preserve constant fits and explain inconclusive scaling results (#960) ([#960](https://github.com/morluto/flameox/pull/960))
- **setup:** Show the pinned runtime and interactive handoff (#953) ([#953](https://github.com/morluto/flameox/pull/953))
- **update:** Reject partial release metadata before environment preparation (#952) ([#952](https://github.com/morluto/flameox/pull/952))
- **memray:** Preserve bounded allocation rankings and release decoded stacks (#951) ([#951](https://github.com/morluto/flameox/pull/951))
- **inference:** Accept SGLang aggregate metadata and declare metric units (#948) ([#948](https://github.com/morluto/flameox/pull/948))
- **capture:** Preserve collector failures for empty perf profiles (#947) ([#947](https://github.com/morluto/flameox/pull/947))
- **sanitizer:** Classify XML records by provider kind and flag unknown evidence (#946) ([#946](https://github.com/morluto/flameox/pull/946))
- **cli:** Expose server instructions and verify preparation and recovery contracts (#944) ([#944](https://github.com/morluto/flameox/pull/944))
- **storage:** Bound metadata reads and verify artifact reuse and redaction (#943) ([#943](https://github.com/morluto/flameox/pull/943))
- **perfetto:** Retain ROCprof memory transfers and sampled byte tracks (#1003) ([#1003](https://github.com/morluto/flameox/pull/1003))
- **nsight:** Use spare report capacity for kernel measurements (#985) ([#985](https://github.com/morluto/flameox/pull/985))
- **perfetto:** Retain ROCprof correlation, agent and stream identifiers (#983) ([#983](https://github.com/morluto/flameox/pull/983))
- **inference:** Read selected vLLM latency metrics and nullable SGLang aggregates (#976) ([#976](https://github.com/morluto/flameox/pull/976))
- **nvbench:** Retrieve complete sample series in bounded windows (#971) ([#971](https://github.com/morluto/flameox/pull/971))
- **nsight:** Preserve counter permission diagnostics through recovery (#965) ([#965](https://github.com/morluto/flameox/pull/965))
- **nsight:** Resolve kernel names and duration from native launch tables (#968) ([#968](https://github.com/morluto/flameox/pull/968))
- **perfetto:** Surface PyTorch GPU activity and native launch links (#963) ([#963](https://github.com/morluto/flameox/pull/963))
- **benchmark:** Qualify GPU event timing and reuse stream-bound events (#961) ([#961](https://github.com/morluto/flameox/pull/961))
- **inference:** Preserve vLLM failures and reject incomplete request comparisons (#939) ([#939](https://github.com/morluto/flameox/pull/939))
- **pyperf:** Preserve literal workload arguments and validate benchmark names (#934) ([#934](https://github.com/morluto/flameox/pull/934))
- **gpu:** Preserve integer rule metrics and classify InitcheckApiError records (#941) ([#941](https://github.com/morluto/flameox/pull/941))
- **sarif:** Preserve SmokingGun confidence and report incomplete coverage (#935) ([#935](https://github.com/morluto/flameox/pull/935))

### Documentation

- **testing:** Include provider extras needed by the default test selection (#956) ([#956](https://github.com/morluto/flameox/pull/956))

### Performance

- **storage:** Reduce evidence query allocations and test recovery after interrupted publication (#967) ([#967](https://github.com/morluto/flameox/pull/967))
- **runtime:** Reuse canonical provider projections and digests across pages (#959) ([#959](https://github.com/morluto/flameox/pull/959))
- **nsight:** Avoid duplicate JSON normalization of Parquet rows (#958) ([#958](https://github.com/morluto/flameox/pull/958))
- **perfetto:** Join thread and process metadata after bounding slice rows (#988) ([#988](https://github.com/morluto/flameox/pull/988))
- **mcp:** Avoid repeated schema checks and verify CLI and tool contracts (#937) ([#937](https://github.com/morluto/flameox/pull/937))
- **experiments:** Sort exact bootstrap numerators before projecting endpoints (#924) ([#924](https://github.com/morluto/flameox/pull/924))

### Testing

- Preserve primary SARIF locations and unsigned ROCprof stream identities (#991) ([#991](https://github.com/morluto/flameox/pull/991))
- **execution:** Observe root exit before draining paused pipes (#1006) ([#1006](https://github.com/morluto/flameox/pull/1006))
- **filesystem:** Exercise nested file reads across native and Windows link policies (#1002) ([#1002](https://github.com/morluto/flameox/pull/1002))
- **sdk:** Check incomplete Torch schedules even when shutdown writes both traces (#1001) ([#1001](https://github.com/morluto/flameox/pull/1001))
- **update:** Check automatic update pins across PEP 440 release boundaries (#998) ([#998](https://github.com/morluto/flameox/pull/998))
- **memray:** Check scratch admission at the combined capture and worker budget (#995) ([#995](https://github.com/morluto/flameox/pull/995))
- **gpu:** Exercise device clock warnings and Nsight kernel joins across batch boundaries (#994) ([#994](https://github.com/morluto/flameox/pull/994))
- **preview:** Check native JSON section collisions across preview pages (#992) ([#992](https://github.com/morluto/flameox/pull/992))
- Distinguish decoded client keys and bind inventory cursors to filters (#990) ([#990](https://github.com/morluto/flameox/pull/990))
- **broker:** Cancel during root-exit cleanup and verify a single settled receipt (#989) ([#989](https://github.com/morluto/flameox/pull/989))
- **workers:** Catch temporary input changes before final revalidation (#982) ([#982](https://github.com/morluto/flameox/pull/982))
- **perfetto:** Verify PyTorch kernel attribution with repeated IDs and unrelated flows (#980) ([#980](https://github.com/morluto/flameox/pull/980))
- **nvbench:** Check empty comparisons and decimal sidecar counts against declared limits (#978) ([#978](https://github.com/morluto/flameox/pull/978))
- **mcp:** Verify selector bounds at both ends of each list (#977) ([#977](https://github.com/morluto/flameox/pull/977))
- **capture:** Check fresh CLI handoffs and MCP partial capture recovery across limits (#974) ([#974](https://github.com/morluto/flameox/pull/974))
- **gpu:** Verify unsigned Nsight metrics and per-cache Triton winner identity (#970) ([#970](https://github.com/morluto/flameox/pull/970))
- **experiments:** Verify partial receipts and executable changes across admission stages (#969) ([#969](https://github.com/morluto/flameox/pull/969))
- **runtime:** Exercise queued cancellation and native profiler exit across request lifetimes (#966) ([#966](https://github.com/morluto/flameox/pull/966))
- Generate regressions for continuations, reader changes and CLI input boundaries (#964) ([#964](https://github.com/morluto/flameox/pull/964))
- **pyperf:** Document process startup and verify loop boundaries (#957) ([#957](https://github.com/morluto/flameox/pull/957))
- **evidence:** Keep equal-content selectors bound to their original manifests (#955) ([#955](https://github.com/morluto/flameox/pull/955))
- **validation:** Verify discriminator diagnostics across every operation (#954) ([#954](https://github.com/morluto/flameox/pull/954))
- **evidence:** Distinguish producer fields and claims from verified results (#950) ([#950](https://github.com/morluto/flameox/pull/950))
- **nsight:** Keep symbol resolution disabled across capture configurations (#949) ([#949](https://github.com/morluto/flameox/pull/949))
- **analysis:** Generalize paired estimates, benchmark aggregation and pytest evidence (#945) ([#945](https://github.com/morluto/flameox/pull/945))
- **benchmark:** Isolate simulated event clocks from host GPU availability (#987) ([#987](https://github.com/morluto/flameox/pull/987))
- **conversion:** Consolidate perf cache publication fault coverage (#940) ([#940](https://github.com/morluto/flameox/pull/940))
- **workers:** Isolate request faults and exercise both reply outcomes (#938) ([#938](https://github.com/morluto/flameox/pull/938))
- **evidence:** Generalize provider, recovery and pagination regressions (#936) ([#936](https://github.com/morluto/flameox/pull/936))
- **workers:** Consolidate same-length input replacement checks (#930) ([#930](https://github.com/morluto/flameox/pull/930))
- **execution:** Isolate FIFO blocking deadlines from process startup (#933) ([#933](https://github.com/morluto/flameox/pull/933))
- **pytest:** Enumerate terminal outcomes across retry histories (#932) ([#932](https://github.com/morluto/flameox/pull/932))
- **runtime:** Wait for child PID contents before cancellation (#929) ([#929](https://github.com/morluto/flameox/pull/929))
- **memray:** Enumerate publication faults and share scratch retries (#931) ([#931](https://github.com/morluto/flameox/pull/931))
- **execution:** Verify environment policy through the child process (#925) ([#925](https://github.com/morluto/flameox/pull/925))
- **workers:** Exercise sticky input rejection at buffer boundaries (#928) ([#928](https://github.com/morluto/flameox/pull/928))
- **requests:** Enumerate page-limit and clock-fold boundaries (#927) ([#927](https://github.com/morluto/flameox/pull/927))
- **providers:** Make input substitution and malformed report checks deterministic (#923) ([#923](https://github.com/morluto/flameox/pull/923))
- **sarif:** Separate path and ordering cases from repeated large inputs (#922) ([#922](https://github.com/morluto/flameox/pull/922))
- **nvbench:** Share decode checks and enumerate sidecar ambiguity (#921) ([#921](https://github.com/morluto/flameox/pull/921))
- **storage:** Exercise publication retry faults in one capture workflow (#920) ([#920](https://github.com/morluto/flameox/pull/920))
- **nsight:** Consolidate admitted reader capture and continuation scenarios (#919) ([#919](https://github.com/morluto/flameox/pull/919))
- **setup:** Check probe cleanup directly and share CLI update stubs (#917) ([#917](https://github.com/morluto/flameox/pull/917))
- **v8:** Compare shared and distinct frames on the same deep profile (#916) ([#916](https://github.com/morluto/flameox/pull/916))
- **execution:** Share cancellation cleanup across diagnostic workloads (#915) ([#915](https://github.com/morluto/flameox/pull/915))
- Consolidate identity and cursor corruption checks (#914) ([#914](https://github.com/morluto/flameox/pull/914))
- **conversion:** Consolidate export reuse and input-context checks (#918) ([#918](https://github.com/morluto/flameox/pull/918))
## [0.2.10] - 2026-12-02

### Bug Fixes

- **ci:** Authenticate git-cliff when building the release PR body (#912) ([#912](https://github.com/morluto/flameox/pull/912))
- **perf:** Close unpublished conversion outputs on storage failure (#832) ([#832](https://github.com/morluto/flameox/pull/832))
- **traces:** Combine conversion cache, decoder identity, and reliability verification (#840) ([#840](https://github.com/morluto/flameox/pull/840))
- **sdk:** Validate torch durations before nanosecond rounding (#814) ([#814](https://github.com/morluto/flameox/pull/814))
- **sdk:** Release inherited benchmark writer locks after fork (#813) ([#813](https://github.com/morluto/flameox/pull/813))
- **perfetto:** Bind and settle Trace Processor execution (#841) ([#841](https://github.com/morluto/flameox/pull/841))
- **setup:** Serialize client configuration publication (#843) ([#843](https://github.com/morluto/flameox/pull/843))
- **nsight:** Bind the admitted Compute reader and preserve staging I/O (#845) ([#845](https://github.com/morluto/flameox/pull/845))
- **execution:** Settle reparented process groups and writable accounting (#842) ([#842](https://github.com/morluto/flameox/pull/842))
- **workers:** Bound AIPerf projection and classify worker I/O (#844) ([#844](https://github.com/morluto/flameox/pull/844))
- **coverage:** Admit private input and worker scratch together (#826) ([#826](https://github.com/morluto/flameox/pull/826))
- **providers:** Classify unusable versions at admission (#809) ([#809](https://github.com/morluto/flameox/pull/809))
- **traces:** Convert and decode admitted native inputs (#791) ([#791](https://github.com/morluto/flameox/pull/791))
- **providers:** Verify CPU, reliability and SARIF input bytes (#790) ([#790](https://github.com/morluto/flameox/pull/790))
- **preview:** Verify native bytes through page completion (#789) ([#789](https://github.com/morluto/flameox/pull/789))
- **capture:** Preserve launch scope on execution failures (#815) ([#815](https://github.com/morluto/flameox/pull/815))
- **nvbench:** Bind compared states to their declared GPU models (#715) ([#715](https://github.com/morluto/flameox/pull/715))
- **cli:** Reject duplicate JSON option members before dispatch (#579) ([#579](https://github.com/morluto/flameox/pull/579))
- **workers:** Stage verified Coverage and Memray inputs (#574) ([#574](https://github.com/morluto/flameox/pull/574))
- **providers:** Verify kernel, Triton and inference inputs (#788) ([#788](https://github.com/morluto/flameox/pull/788))
- **storage:** Project and decode admitted directory members (#787) ([#787](https://github.com/morluto/flameox/pull/787))
- **providers:** Keep admitted sources together through benchmark decoding (#823) ([#823](https://github.com/morluto/flameox/pull/823))
- **workers:** Bind V8, pstats and sanitizer decoders to admitted bytes (#783) ([#783](https://github.com/morluto/flameox/pull/783))
- **storage:** Keep inspection replay handoffs within the source limit (#746) ([#746](https://github.com/morluto/flameox/pull/746))
- **setup:** Edit JSON tokens with the client grammar (#725) ([#725](https://github.com/morluto/flameox/pull/725))
- **pytest:** Attribute subtest reports to their enclosing attempt (#720) ([#720](https://github.com/morluto/flameox/pull/720))
- **storage:** Make directory digests portable across operating systems (#709) ([#709](https://github.com/morluto/flameox/pull/709))
- **perfetto:** Stream only verified native input to Trace Processor (#786) ([#786](https://github.com/morluto/flameox/pull/786))
- **otlp:** Bind worker decoding to the admitted source bytes (#782) ([#782](https://github.com/morluto/flameox/pull/782))
- **release:** Retain the branch lease through preparation (#778) ([#778](https://github.com/morluto/flameox/pull/778))
- **readers:** Report streaming numeric failures as decode errors (#777) ([#777](https://github.com/morluto/flameox/pull/777))
- **sanitizer:** Validate numeric fields before truncating reports (#774) ([#774](https://github.com/morluto/flameox/pull/774))
- **capture:** Validate native cwd traversal before canonicalizing (#772) ([#772](https://github.com/morluto/flameox/pull/772))
- **capture:** Bound stream hashing by the settled receipt (#771) ([#771](https://github.com/morluto/flameox/pull/771))
- **sarif:** Preserve native location identity and bounded diagnostics (#770) ([#770](https://github.com/morluto/flameox/pull/770))
- **pytest:** Validate Unicode identities before projection (#769) ([#769](https://github.com/morluto/flameox/pull/769))
- **workers:** Reject nonfinite wire measurements (#768) ([#768](https://github.com/morluto/flameox/pull/768))
- **workers:** Bind verified native input and output bytes (#767) ([#767](https://github.com/morluto/flameox/pull/767))
- **providers:** Preserve known readiness failures after malformed versions (#766) ([#766](https://github.com/morluto/flameox/pull/766))
- **runtime:** Revalidate sources within their admitted bounds (#765) ([#765](https://github.com/morluto/flameox/pull/765))
- **execution:** Give each subprocess one teardown task (#757) ([#757](https://github.com/morluto/flameox/pull/757))
- **paths:** Respect native parent traversal for configured stores and clients (#764) ([#764](https://github.com/morluto/flameox/pull/764))
- **devcontainer:** Install the locked development environment (#762) ([#762](https://github.com/morluto/flameox/pull/762))
- **release:** Reuse the verified tag on workflow retry (#761) ([#761](https://github.com/morluto/flameox/pull/761))
- **update:** Report release versions outside the interpreter digit limit (#760) ([#760](https://github.com/morluto/flameox/pull/760))
- **perfetto:** Require device and stream aliases to agree (#759) ([#759](https://github.com/morluto/flameox/pull/759))
- **sdk:** Reset the observation writer lock after fork (#758) ([#758](https://github.com/morluto/flameox/pull/758))
- **xctrace:** Account for omitted text after nested XML elements (#756) ([#756](https://github.com/morluto/flameox/pull/756))
- **pyperf:** Validate native warmups before projecting results (#755) ([#755](https://github.com/morluto/flameox/pull/755))
- **update:** Reject incomplete release metadata responses (#754) ([#754](https://github.com/morluto/flameox/pull/754))
- **speedscope:** Normalize time weights before float conversion (#753) ([#753](https://github.com/morluto/flameox/pull/753))
- **storage:** Respect filesystem traversal for rescue destinations (#751) ([#751](https://github.com/morluto/flameox/pull/751))
- **storage:** Reject directory filenames that cannot encode as UTF-8 (#750) ([#750](https://github.com/morluto/flameox/pull/750))
- **capture:** Preserve request PATH entries during executable binding (#749) ([#749](https://github.com/morluto/flameox/pull/749))
- **pyperf:** Round scaled native seconds once (#747) ([#747](https://github.com/morluto/flameox/pull/747))
- **capture:** Validate every environment before executable binding (#744) ([#744](https://github.com/morluto/flameox/pull/744))
- **storage:** Validate queries and classify changed input at publication (#742) ([#742](https://github.com/morluto/flameox/pull/742))
- **gpu:** Preserve exact kernel deltas and native Triton winners (#741) ([#741](https://github.com/morluto/flameox/pull/741))
- **perfetto:** Sum and rank call-graph durations exactly (#740) ([#740](https://github.com/morluto/flameox/pull/740))
- **setup:** Validate remote transport at the active registration (#739) ([#739](https://github.com/morluto/flameox/pull/739))
- **execution:** Retain failed startup attempts and remove unused scope handling (#738) ([#738](https://github.com/morluto/flameox/pull/738))
- **cpu:** Require native Speedscope weights for timed samples (#737) ([#737](https://github.com/morluto/flameox/pull/737))
- **otlp:** Admit only valid native intervals to trace windows (#736) ([#736](https://github.com/morluto/flameox/pull/736))
- **nvbench:** Select the root report from preserved file membership (#735) ([#735](https://github.com/morluto/flameox/pull/735))
- **torch:** Preserve thread and device settings in benchmark series (#734) ([#734](https://github.com/morluto/flameox/pull/734))
- **aiperf:** Round measured durations once when converting units (#733) ([#733](https://github.com/morluto/flameox/pull/733))
- **storage:** Let concurrent cleaners claim abandoned staging once (#732) ([#732](https://github.com/morluto/flameox/pull/732))
- **parquet:** Preserve historical offsets and extreme zoned instants (#731) ([#731](https://github.com/morluto/flameox/pull/731))
- **otlp:** Keep whole-nanosecond operation means exact (#730) ([#730](https://github.com/morluto/flameox/pull/730))
- **pyperf:** Validate native benchmark names before capture (#729) ([#729](https://github.com/morluto/flameox/pull/729))
- **setup:** Reject configuration files needed as parent directories (#728) ([#728](https://github.com/morluto/flameox/pull/728))
- **nsight:** Page over a portable inventory of Parquet tables (#727) ([#727](https://github.com/morluto/flameox/pull/727))
- **sarif:** Bind continuations to resolved candidates (#726) ([#726](https://github.com/morluto/flameox/pull/726))
- **coverage:** Preserve literal capture selector boundaries (#724) ([#724](https://github.com/morluto/flameox/pull/724))
- **pyperf:** Forward the admitted environment to benchmark workers (#723) ([#723](https://github.com/morluto/flameox/pull/723))
- **memray:** Credit each allocation once per recursive location (#722) ([#722](https://github.com/morluto/flameox/pull/722))
- **benchmarks:** Count excluded measurements across aggregate series (#721) ([#721](https://github.com/morluto/flameox/pull/721))
- **update:** Report interrupted release metadata reads (#667) ([#667](https://github.com/morluto/flameox/pull/667))
- **readers:** Reject unpaired Unicode escapes in streaming JSON (#689) ([#689](https://github.com/morluto/flameox/pull/689))
- **cpu:** Preserve integral Speedscope count weights across JSON spellings (#680) ([#680](https://github.com/morluto/flameox/pull/680))
- **capture:** Count existing writable files once in oracle allowances (#675) ([#675](https://github.com/morluto/flameox/pull/675))
- **coverage:** Preserve native branch measurement contexts (#673) ([#673](https://github.com/morluto/flameox/pull/673))
- **storage:** Bound directory publication by the admitted member count (#669) ([#669](https://github.com/morluto/flameox/pull/669))
- **kernel:** Preserve native measurement states and coverage in comparisons (#625) ([#625](https://github.com/morluto/flameox/pull/625))
- **execution:** Preserve readable RSS when process-tree sampling is partial (#612) ([#612](https://github.com/morluto/flameox/pull/612))
- **triton:** Distinguish incomplete sources from withheld selections (#607) ([#607](https://github.com/morluto/flameox/pull/607))
- **compute-sanitizer:** Count records only in the native report list (#719) ([#719](https://github.com/morluto/flameox/pull/719))
- **sdk:** Reject ambiguous benchmark controls before invoking the workload (#717) ([#717](https://github.com/morluto/flameox/pull/717))
- **nsight:** Recognize device activity in CUDA graph exports (#713) ([#713](https://github.com/morluto/flameox/pull/713))
- **setup:** Recognize native OpenCode MCP registration tables (#707) ([#707](https://github.com/morluto/flameox/pull/707))
- **evidence:** Validate and expose process timing and limit receipts (#690) ([#690](https://github.com/morluto/flameox/pull/690))
- **pyperf:** Preserve fractional byte and count measurements (#685) ([#685](https://github.com/morluto/flameox/pull/685))
- **workers:** Classify failures at the request, decoder and result boundaries (#718) ([#718](https://github.com/morluto/flameox/pull/718))
- **sdk:** Preserve workload exceptions when profiler cleanup fails (#716) ([#716](https://github.com/morluto/flameox/pull/716))
- **sarif:** Retain findings when invocation provenance is malformed (#714) ([#714](https://github.com/morluto/flameox/pull/714))
- **pyperf:** Retain the selected scaling axis for each native run (#712) ([#712](https://github.com/morluto/flameox/pull/712))
- **runtime:** Bind native conversion reuse to decoder limits (#711) ([#711](https://github.com/morluto/flameox/pull/711))
- **storage:** Validate recorded working directories independently of the reader host (#710) ([#710](https://github.com/morluto/flameox/pull/710))
- **setup:** Validate remote transports before configuring local MCP launchers (#708) ([#708](https://github.com/morluto/flameox/pull/708))
- **storage:** Verify manifest identity before field coercion (#706) ([#706](https://github.com/morluto/flameox/pull/706))
- **v8:** Distinguish unnamed frames from the anonymous display label (#705) ([#705](https://github.com/morluto/flameox/pull/705))
- **pyperf:** Read compressed benchmarks after preservation (#704) ([#704](https://github.com/morluto/flameox/pull/704))
- **runtime:** Retain the session through concurrent provider preparation (#703) ([#703](https://github.com/morluto/flameox/pull/703))
- **paths:** Keep platform directory defaults outside the working tree (#701) ([#701](https://github.com/morluto/flameox/pull/701))
- **evidence:** Reject unrepresentable replay layouts before caching (#700) ([#700](https://github.com/morluto/flameox/pull/700))
- **sdk:** Report actual accelerator synchronization in host benchmarks (#699) ([#699](https://github.com/morluto/flameox/pull/699))
- **perfetto:** Reconcile allocation size aliases per slice (#698) ([#698](https://github.com/morluto/flameox/pull/698))
- **otlp:** Diagnose all-zero span and link identifiers (#697) ([#697](https://github.com/morluto/flameox/pull/697))
- **kernel:** Validate numbers and collection bounds before projection (#696) ([#696](https://github.com/morluto/flameox/pull/696))
- **runtime:** Retain rescue pagination after analysis eviction (#695) ([#695](https://github.com/morluto/flameox/pull/695))
- **setup:** Reject ambiguous release and collector receipts (#694) ([#694](https://github.com/morluto/flameox/pull/694))
- **aiperf:** Compare request populations independently of arrival order (#693) ([#693](https://github.com/morluto/flameox/pull/693))
- **nvbench:** Validate schema and state fields before reading samples (#692) ([#692](https://github.com/morluto/flameox/pull/692))
- **experiments:** Retain paired timings when artifact analysis fails (#691) ([#691](https://github.com/morluto/flameox/pull/691))
- **storage:** Distinguish missing evidence from corrupt path types (#688) ([#688](https://github.com/morluto/flameox/pull/688))
- **setup:** Preserve unchanged Codex launcher tokens (#687) ([#687](https://github.com/morluto/flameox/pull/687))
- **evidence:** Validate experiment receipt block order (#686) ([#686](https://github.com/morluto/flameox/pull/686))
- **pytest:** Bound fixture and test identities by encoded event size (#684) ([#684](https://github.com/morluto/flameox/pull/684))
- **pstats:** Validate native function keys before projection (#683) ([#683](https://github.com/morluto/flameox/pull/683))
- **sarif:** Classify findings independently of driver field order (#681) ([#681](https://github.com/morluto/flameox/pull/681))
- **rocprof:** Advertise the admitted trace domain combinations (#679) ([#679](https://github.com/morluto/flameox/pull/679))
- **xml:** Classify unavailable native encodings as malformed input (#678) ([#678](https://github.com/morluto/flameox/pull/678))
- **v8:** Enforce the native source coordinate range (#677) ([#677](https://github.com/morluto/flameox/pull/677))
- **preview:** Validate every logical CSV record against its header (#676) ([#676](https://github.com/morluto/flameox/pull/676))
- **sglang:** Keep measured concurrency out of workload identity (#672) ([#672](https://github.com/morluto/flameox/pull/672))
- **update:** Reject explicitly null client registrations (#668) ([#668](https://github.com/morluto/flameox/pull/668))
- **nsight:** Exclude lookup rows from trace operation counts (#666) ([#666](https://github.com/morluto/flameox/pull/666))
- **benchmarks:** Pool positive measurements before fitting scaling curves (#636) ([#636](https://github.com/morluto/flameox/pull/636))
- **benchmarks:** Reject ambiguous native samples before import or append (#658) ([#658](https://github.com/morluto/flameox/pull/658))
- **pagination:** Validate continuation tokens at one wire boundary (#654) ([#654](https://github.com/morluto/flameox/pull/654))
- **preview:** Retain exact decimal measurements in JSON and JSONL (#642) ([#642](https://github.com/morluto/flameox/pull/642))
- **sdk:** Expire PyTorch session handles when the profiler exits (#630) ([#630](https://github.com/morluto/flameox/pull/630))
- **update:** Validate saved MCP server arguments before release lookup (#620) ([#620](https://github.com/morluto/flameox/pull/620))
- **sarif:** Validate URI syntax before decoding filenames (#611) ([#611](https://github.com/morluto/flameox/pull/611))
- **providers:** Retain server ceilings across dependency reconnects (#608) ([#608](https://github.com/morluto/flameox/pull/608))
- **otlp:** Rank operation and lifecycle projections before bounding (#598) ([#598](https://github.com/morluto/flameox/pull/598))
- **capture:** Admit terminal provenance before starting workloads (#588) ([#588](https://github.com/morluto/flameox/pull/588))
- **nvbench:** Reject ambiguous sidecar declarations (#572) ([#572](https://github.com/morluto/flameox/pull/572))
- **validation:** Omit rejected discriminator values from diagnostics (#582) ([#582](https://github.com/morluto/flameox/pull/582))
- **readers:** Bound JSON member tracking and reject ambiguous fields (#560) ([#560](https://github.com/morluto/flameox/pull/560))
- **experiments:** Validate paired decisions and persisted schedules (#546) ([#546](https://github.com/morluto/flameox/pull/546))
- **compute-sanitizer:** Count classifications across the full report (#545) ([#545](https://github.com/morluto/flameox/pull/545))
- **execution:** Report observed bytes on console budget overflow (#661) ([#661](https://github.com/morluto/flameox/pull/661))
- **sarif:** Preserve failed invocations and signed exit status (#657) ([#657](https://github.com/morluto/flameox/pull/657))
- **v8:** Distinguish scripts at coincident source locations (#651) ([#651](https://github.com/morluto/flameox/pull/651))
- **workers:** Reject ambiguous request and response members (#650) ([#650](https://github.com/morluto/flameox/pull/650))
- **setup:** Decode client environment names and values before launch (#648) ([#648](https://github.com/morluto/flameox/pull/648))
- **storage:** Resolve bare evidence references from recorded analysis inputs (#635) ([#635](https://github.com/morluto/flameox/pull/635))
- **runtime:** Own startup limits across requests and reconnects (#632) ([#632](https://github.com/morluto/flameox/pull/632))
- **capture:** Reserve and prepare scratch from bound invocations (#629) ([#629](https://github.com/morluto/flameox/pull/629))
- **aiperf:** Scope request metrics and identity to the observed population (#628) ([#628](https://github.com/morluto/flameox/pull/628))
- **analysis:** Enforce declared profile cardinality before file access (#626) ([#626](https://github.com/morluto/flameox/pull/626))
- **execution:** Preserve failed process launch receipts (#624) ([#624](https://github.com/morluto/flameox/pull/624))
- **execution:** Use host path semantics when binding executable names (#622) ([#622](https://github.com/morluto/flameox/pull/622))
- **perfetto:** Distinguish indexed PyTorch input shapes from missing data (#621) ([#621](https://github.com/morluto/flameox/pull/621))
- **storage:** Release transient rescue materializations (#619) ([#619](https://github.com/morluto/flameox/pull/619))
- **vllm:** Bind each aggregate percentile rank to one value (#617) ([#617](https://github.com/morluto/flameox/pull/617))
- **query:** Order evidence time bounds by instant (#615) ([#615](https://github.com/morluto/flameox/pull/615))
- **storage:** Bind recorded commands to the declared experiment (#614) ([#614](https://github.com/morluto/flameox/pull/614))
- **capture:** Snapshot caller-owned inputs at admission (#613) ([#613](https://github.com/morluto/flameox/pull/613))
- **pytest:** Validate imported reports before reducing session state (#604) ([#604](https://github.com/morluto/flameox/pull/604))
- **pstats:** Preserve count-only caller edge measurements (#603) ([#603](https://github.com/morluto/flameox/pull/603))
- **providers:** Compare release reports by package version (#602) ([#602](https://github.com/morluto/flameox/pull/602))
- **pytest:** Model fixture phases before accounting for measured work (#601) ([#601](https://github.com/morluto/flameox/pull/601))
- **storage:** Validate manifest data and native format declarations (#597) ([#597](https://github.com/morluto/flameox/pull/597))
- **mooncake:** Bound timestamp regression diagnostics across the trace (#596) ([#596](https://github.com/morluto/flameox/pull/596))
- **execution:** Bind executables with pre-epoch modification times (#595) ([#595](https://github.com/morluto/flameox/pull/595))
- **preview:** Decode preserved pytest and observation event streams by record (#594) ([#594](https://github.com/morluto/flameox/pull/594))
- **benchmarks:** Pool native measurements without intermediate rounding (#589) ([#589](https://github.com/morluto/flameox/pull/589))
- **coverage:** Account for allocations without stacks and distinguish source gaps (#565) ([#565](https://github.com/morluto/flameox/pull/565))
- **execution:** Distinguish writable scan failures from byte limits (#548) ([#548](https://github.com/morluto/flameox/pull/548))
- **nsight-compute:** Report truncation only for omitted observations (#543) ([#543](https://github.com/morluto/flameox/pull/543))
- **setup:** Preserve unrelated client JSON tokens during edits (#542) ([#542](https://github.com/morluto/flameox/pull/542))
- **sarif:** Validate same-line regions and URI encoding (#541) ([#541](https://github.com/morluto/flameox/pull/541))
- **runtime:** Give captures independent evidence handles (#593) ([#593](https://github.com/morluto/flameox/pull/593))
- **runtime:** Keep inferred preview formats admissible on continuation (#591) ([#591](https://github.com/morluto/flameox/pull/591))
- **setup:** Validate client environments before planning launchers (#580) ([#580](https://github.com/morluto/flameox/pull/580))
- **otlp:** Preserve native JSON identities and lifecycle order (#554) ([#554](https://github.com/morluto/flameox/pull/554))
- **triton:** Preserve listener populations and validate elapsed measurements (#568) ([#568](https://github.com/morluto/flameox/pull/568))
- **storage:** Validate inventory against immutable evidence sources (#570) ([#570](https://github.com/morluto/flameox/pull/570))
- **benchmarks:** Retain native integer ratio observations (#581) ([#581](https://github.com/morluto/flameox/pull/581))
- **traces:** Count native projections and include left-boundary instants (#558) ([#558](https://github.com/morluto/flameox/pull/558))
- **release:** Checksum assets by their download names (#556) ([#556](https://github.com/morluto/flameox/pull/556))
- **pytest:** Preserve selected tests and originating collection failures (#583) ([#583](https://github.com/morluto/flameox/pull/583))
- **preview:** Preserve ordered entries in native Parquet maps (#573) ([#573](https://github.com/morluto/flameox/pull/573))
- **inference:** Select named metrics and assess each candidate pair (#569) ([#569](https://github.com/morluto/flameox/pull/569))
- **runtime:** Reject impossible reservations before evicting session evidence (#562) ([#562](https://github.com/morluto/flameox/pull/562))
- **storage:** Validate directory member names before analysis (#552) ([#552](https://github.com/morluto/flameox/pull/552))
- **cpu:** Validate native call trees and recursive counts (#557) ([#557](https://github.com/morluto/flameox/pull/557))
- **sglang:** Preserve Unicode inside aggregate JSONL records (#571) ([#571](https://github.com/morluto/flameox/pull/571))
- **nsight-systems:** Distinguish lifecycle events from inventory (#575) ([#575](https://github.com/morluto/flameox/pull/575))
- **sdk:** Validate benchmark series before running callbacks (#544) ([#544](https://github.com/morluto/flameox/pull/544))
- **perf:** Attribute samples to the exact native leaf symbol (#549) ([#549](https://github.com/morluto/flameox/pull/549))
- **deps:** Update the npm formatter to a patched worker pool (#551) ([#551](https://github.com/morluto/flameox/pull/551))
- **update:** Compare pinned releases by package version (#553) ([#553](https://github.com/morluto/flameox/pull/553))
- **pytest:** Classify retries and fixture phases in execution order (#555) ([#555](https://github.com/morluto/flameox/pull/555))
- **capture:** Preserve signalled workload and oracle return codes (#567) ([#567](https://github.com/morluto/flameox/pull/567))
- **rescue:** Validate the supplied literal destination before publication (#578) ([#578](https://github.com/morluto/flameox/pull/578))
- **npm:** Retain child failure for signals handled specially by Node (#577) ([#577](https://github.com/morluto/flameox/pull/577))
- **pyperf:** Preserve integral series through comparison (#563) ([#563](https://github.com/morluto/flameox/pull/563))
- **xctrace:** Retain XML name identity and report omitted fields (#559) ([#559](https://github.com/morluto/flameox/pull/559))
- **runtime:** Expire session operations when the runtime closes (#566) ([#566](https://github.com/morluto/flameox/pull/566))
- **runtime:** Enforce JSON option types at request admission (#564) ([#564](https://github.com/morluto/flameox/pull/564))
- **parquet:** Reject ambiguous fields before decoding records (#539) ([#539](https://github.com/morluto/flameox/pull/539))
- **benchmarks:** Preserve sample populations and comparison precision (#547) ([#547](https://github.com/morluto/flameox/pull/547))
- **pytest:** Let the controller own the run lifecycle (#540) ([#540](https://github.com/morluto/flameox/pull/540))
- **preview:** Reject lossy CSV records at the format boundary (#538) ([#538](https://github.com/morluto/flameox/pull/538))
- **providers:** Verify the active release and collector before reporting readiness (#537) ([#537](https://github.com/morluto/flameox/pull/537))
- **providers:** Retain native precision in verdicts and mean ratios (#535) ([#535](https://github.com/morluto/flameox/pull/535))
- **repository:** Enforce page bounds and bind filters to cursors (#536) ([#536](https://github.com/morluto/flameox/pull/536))
- **runtime:** Enforce capture, replay, and request limit invariants (#532) ([#532](https://github.com/morluto/flameox/pull/532))
- **deps:** Update four transitive pins flagged by the release audit (#534) ([#534](https://github.com/morluto/flameox/pull/534))
- **providers:** Preserve native measures and model stream completion (#531) ([#531](https://github.com/morluto/flameox/pull/531))
- **setup:** Verify planned launchers before publishing client changes (#530) ([#530](https://github.com/morluto/flameox/pull/530))
- **capture:** Retain forked Node CPU and heap profiles

### Documentation

- Trim agent guidance and remove migration notes

### Features

- **update:** Upgrade uv tool, pipx, and pip --user CLI installs ([#913](https://github.com/morluto/flameox/pull/913))
- **setup:** Register Flameox with the harnesses REA supports (#911) ([#911](https://github.com/morluto/flameox/pull/911))

### Refactoring

- **storage:** Derive native directory counts from admitted members (#833) ([#833](https://github.com/morluto/flameox/pull/833))
- **otlp:** Reuse the shared worker input verifier (#817) ([#817](https://github.com/morluto/flameox/pull/817))
- **capture:** Derive terminal evidence from one attempt (#784) ([#784](https://github.com/morluto/flameox/pull/784))
- **execution:** Settle one console retention mode per process (#674) ([#674](https://github.com/morluto/flameox/pull/674))
- **capture:** Derive admission and execution from one schedule (#550) ([#550](https://github.com/morluto/flameox/pull/550))
- **sdk:** Share canonical Torch benchmark controls with capture (#634) ([#634](https://github.com/morluto/flameox/pull/634))
- **traces:** Share native export staging and cache admission (#561) ([#561](https://github.com/morluto/flameox/pull/561))

### Testing

- **benchmarks:** Exercise exact scaling boundaries as properties (#785) ([#785](https://github.com/morluto/flameox/pull/785))
- **aiperf:** Exercise unavailable reader as a worker property (#781) ([#781](https://github.com/morluto/flameox/pull/781))
- **storage:** Exercise detached continuation handoffs as a property (#780) ([#780](https://github.com/morluto/flameox/pull/780))
- **preview:** Consolidate JSON projection and replay properties (#779) ([#779](https://github.com/morluto/flameox/pull/779))
- **release:** Cover MCP Registry propagation retries (#776) ([#776](https://github.com/morluto/flameox/pull/776))
- **release:** Verify checksum manifests against flat downloads (#775) ([#775](https://github.com/morluto/flameox/pull/775))
- Consolidate SDK and pytest plugin isolation coverage (#763) ([#763](https://github.com/morluto/flameox/pull/763))
- Consolidate coverage pagination and Node validation checks (#752) ([#752](https://github.com/morluto/flameox/pull/752))
- **mcp:** Consolidate capture validation at the stdio boundary (#748) ([#748](https://github.com/morluto/flameox/pull/748))
- **v8:** Consolidate native CPU profile coverage (#743) ([#743](https://github.com/morluto/flameox/pull/743))
- **mcp:** Check every advertised stdio response through replay (#702) ([#702](https://github.com/morluto/flameox/pull/702))
- **npm:** Verify runtime selection and retire an unused environment override (#682) ([#682](https://github.com/morluto/flameox/pull/682))
- **cli:** Execute filtered inventory handoffs after restart (#670) ([#670](https://github.com/morluto/flameox/pull/670))
- **pytest:** Bind long test identities to the full native node ID (#664) ([#664](https://github.com/morluto/flameox/pull/664))
- **sdk:** Cover observation import bounds and phase cleanup failures (#609) ([#609](https://github.com/morluto/flameox/pull/609))
- **execution:** Verify cancellation during subprocess acquisition (#606) ([#606](https://github.com/morluto/flameox/pull/606))
- **preview:** Verify fragment positions across preserved pages (#660) ([#660](https://github.com/morluto/flameox/pull/660))
- **npm:** Exercise the installed archive before publication (#656) ([#656](https://github.com/morluto/flameox/pull/656))
- **pytest:** Check session completion across both public projections (#649) ([#649](https://github.com/morluto/flameox/pull/649))
- **update:** Check the inclusive release metadata read bound (#637) ([#637](https://github.com/morluto/flameox/pull/637))
- **workers:** Cover request routing at the admission boundary (#623) ([#623](https://github.com/morluto/flameox/pull/623))
- **experiments:** Verify paired intervals retain measured variation (#616) ([#616](https://github.com/morluto/flameox/pull/616))
- **storage:** Verify replayed directory manifests against native members (#610) ([#610](https://github.com/morluto/flameox/pull/610))
- **v8:** Verify node and sample ceilings at the reader boundary (#605) ([#605](https://github.com/morluto/flameox/pull/605))
- **update:** Exercise rollback and intervening edits through installed CLI (#600) ([#600](https://github.com/morluto/flameox/pull/600))
- **otlp:** Check projected identities against native span and link bytes (#599) ([#599](https://github.com/morluto/flameox/pull/599))
- **cli:** Execute pagination handoffs after rescuing input (#585) ([#585](https://github.com/morluto/flameox/pull/585))
- **v8:** Verify global hotspot ranking through runtime pagination (#587) ([#587](https://github.com/morluto/flameox/pull/587))
- **cpu:** Check admission races and cache recovery at the provider boundary (#576) ([#576](https://github.com/morluto/flameox/pull/576))
## [0.2.9] - 2026-10-10

### Bug Fixes

- **setup:** Honor active client profiles and review interactive changes
- **runtime:** Avoid following workload links during scratch accounting
- **inference:** Include prefix reuse hashes in workload identity
- **cpu:** Reject unresolved pstats callers
- **runtime:** Bind cached projections to external reader identity
- **readers:** Bind native parser reads to regular files
- **runtime:** Reject source-kind changes during decoding
- **execution:** Tolerate disappearing scratch files during accounting
- **evidence:** Retain source kind and reject incomplete directory inputs
- **setup:** Verify final launcher environments with bounded installers
- **traces:** Preserve native OTLP encoding and source-table provenance
- **providers:** Validate unresolved weights and report omitted stack frames
- **comparison:** Retain wide identities and check infinite kernel metrics
- **parsers:** Preserve literal JSON structure and native SARIF coordinates
- **inference:** Retain failed records and enforce native input bounds
- **pytest:** Preserve bounded test identities and worker outcomes
- **mcp:** Retain live recovery and redact native decoder diagnostics
- **preview:** Preserve native fields and canonicalize bounded values
- **runtime:** Publish verified projections and tolerate stale cache inputs
- **capture:** Retain admitted identities and completed experiment evidence
- **setup:** Bound configuration reads and verify preparation responses
- **repository:** Validate layouts before initializing evidence storage
- **pstats:** Reject invalid native measurements before projection
- **runtime:** Detach continuation handoffs from cached provenance
- **files:** Bind native reads to regular-file descriptors
- **identity:** Preserve wide native integers without tag collisions
- **triton:** Average finite timings without sum overflow
- **repository:** Reject special metadata files without blocking
- **setup:** Reject null MCP sections consistently
- **benchmarks:** Exclude empty series from mean comparisons
- **kernel:** Validate rows before comparing consistency
- **pytest:** Use one outcome classifier for metrics and rows
- **setup:** Reject ambiguous duplicate JSON keys
- **mcp:** Advertise and enforce selector item bounds
- **nsight:** Classify malformed Parquet tables as decoding failures
- **cpu:** Preserve sample counts and reject weight overflow
- **filesystem:** Reject special files without blocking
- **setup:** Preserve scalar comments and reject ambiguous configuration
- **evidence:** Rescue preserved bundles from unusable store metadata
- **inference:** Preserve exact AIPerf values and share finite comparisons
- **nvbench:** Enforce sample bounds before integer conversion
- **runtime:** Contain recursive artifact and metadata decoding failures
- **evidence:** Retain completed captures when publication fails
- **providers:** Validate native boundaries and preserve exact counts
- **runtime:** Reject recursive continuation tokens safely
- **trace:** Preserve exact epoch nanosecond windows
- **runtime:** Enforce capture admission and scratch ownership
- **providers:** Bound and validate native profile inputs
- **benchmarks:** Preserve semantic series identity

### Chores

- **deps:** Update AIPerf and vulnerable transitive packages

### Documentation

- **adapters:** State collector admission limits accurately
- Remove historical release and performance records
- **testing:** Record audit regression coverage
- Record audited evidence contracts and native regression proofs
- **testing:** Record native-read and handoff regression proofs
- **testing:** Record native edge-case regressions
- **testing:** Record retained comparison and failure proofs
- **testing:** Record retained execution and boundary coverage

### Features

- **npm:** Expose MCP update through the uvx bootstrap
- **cli:** Verify releases before updating MCP client pins
- **mcp:** Return bounded evidence inline and remove resource receipts

### Performance

- **memray:** Filter bounded frames before fetching rows
- **pytest:** Index workers with teardown failures
- **v8:** Reuse frame identities within extraction
- **repository:** Reuse validated inventory traversal
- **runtime:** Reuse model validators and validated results
- **mcp:** Reuse schemas and inspect contracts directly

### Refactoring

- **setup:** Remove legacy launcher compatibility
- **api:** Use task names directly across runtime and transports
- **execution:** Remove unused contracts and normalize path failures
- **memray:** Bound extraction to the requested frame population
- **benchmarks:** Share bounded series comparison
- **setup:** Reuse external provider requirements
- **contracts:** Share source-kind normalization
- **v8:** Share CPU and heap worker orchestration
- **workers:** Keep one request-owned session path
- **execution:** Use one bounded subprocess lifecycle
- **setup:** Reuse unchanged client configuration without rendering
- **setup:** Import environment contracts from their owner

### Testing

- **setup:** Measure bounded diagnostics independently of terminal styling
- **inference:** Prove line limits with valid native control records
- **performance:** Retain scale workloads and measured evidence
- **transports:** Isolate evidence stores and normalize terminal styling
# Changelog

Release notes are published on the [GitHub releases page](https://github.com/morluto/flameox/releases).
