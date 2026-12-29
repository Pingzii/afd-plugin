---
title: GLM-5.4 on Ascend 950 - Stage 2 Mega FFN batching plan
kind: design
status: draft
owners:
  - "@Pingzii"
primary_code_paths: []
related_code_paths:
  - "afd_plugin/connectors/npu/async_mega/connector.py"
  - "afd_plugin/connectors/npu/async_mega/mega_layers.py"
  - "afd_plugin/connectors/npu/async_mega/mega_runtime.py"
  - "csrc/npu/ascend_kernels/mega_utils/mega_pair_plan_contract.h"
depends_on:
  - "../module/connector_contracts.md"
  - "../module/execution_platforms.md"
  - "mega_pair_plan_contract.md"
validation_paths: []
upstream_refs:
  - "RFC #778; Stage 2 implementation proposal"
  - "Public synchronous adapter reference: 90a6a1140a0ff0d530e9848ea5108589bb72ccc4"
  - "Public host contract reference: fb2550ca78ab0c02b4c0863575f53efe5f91cf70"
verified_platform_refs:
  - "Plan only: P0 not started; W8A8-first; 8A16F unverified; W4A4 deferred; target-Mega GLM single-source and batching device execution unqualified"
related_issues:
  - "#778"
  - "#780"
  - "#781"
last_reviewed: 2026-12-28
---

# GLM-5.4 on Ascend 950: Stage 2 Mega FFN batching plan

This is the implementation proposal for
[RFC #778 Stage 2](https://github.com/vllm-project/afd-plugin/issues/778).
**P0 has not started. No target-Mega topology, bank-format, compute-interface,
or capacity gate has passed.** Publication of this plan is documentation
delivery, not implementation or hardware qualification.

## Public implementation references and evidence boundaries

| Reference | Public code / evidence boundary |
| --- | --- |
| [#780 synchronous adapters](https://github.com/vllm-project/afd-plugin/pull/780) at [`90a6a114`](https://github.com/Pingzii/afd-plugin/commit/90a6a1140a0ff0d530e9848ea5108589bb72ccc4) | PR-reported host result: 621 passed / 10 skipped. This plan does not rerun or extend that test report. |
| Historical synchronous device reference [`370d120c`](https://github.com/Pingzii/afd-plugin/commit/370d120c19553c0ae783c58382abaa28c7bc2990) | #780 reports synchronous eager 8A8F and GSM8K results on the native GLM backport stack. They do not qualify `90a6a114`, Mega, C2 transport, or ready batching. |
| [#781 host contract](https://github.com/vllm-project/afd-plugin/pull/781) at [`fb2550ca`](https://github.com/Pingzii/afd-plugin/commit/fb2550ca78ab0c02b4c0863575f53efe5f91cf70) | Guarded 17/22-value host ABI. Explicit 22-value device execution remains rejected, including single-source plans. No C++/CANN compilation or multi-source device pass is asserted. |

Both implementation PRs are open and non-draft at this documentation snapshot;
that GitHub state does not establish merge readiness or runtime support.
Unpublished work is excluded from delivered-code claims. For the existing ABI,
see the [host contract](mega_pair_plan_contract.md). The document below describes
planned extensions, not features supplied by that contract.

The working runtime reference is vLLM 0.34.0 at
[`62d4bc3c`](https://github.com/vllm-project/vllm/tree/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca)
and vLLM-Ascend
[`7dcdb690`](https://github.com/vllm-project/vllm-ascend/tree/7dcdb690caf879a17ab07382880d5773f5202e20)
plus a separately maintained native GLM backport. The unmodified Ascend pin
does not provide that GLM implementation. Exact native/API-delta reproduction
and current-head device qualification remain external integration work; see
RFC #778 and #780. Repository-wide runtime and support documentation remains
authoritative in [installation](../../installation.md) and
[support](../../support.md); this draft does not add a support-matrix entry.

## 0. W8A8-first execution order

The implementation order is revised: **use a W8A8/MXFP8 checkpoint to prove the
GLM Mega adaptation and batching protocol first; replace only the compute and
format path with W4A4 later for the 8-card target.** This supersedes the
W4A4-first prerequisite and the C2-first communication choice in the earlier
draft.

- W8A8 8A8F has been reported not to fit; **8A16F (three machines) is only a
  candidate topology**, not an accepted configuration. Its 24-rank
  same-supernode MTE topology, expert partition, and per-rank capacity have not
  been verified. Synchronous CAMP2P results do not establish Mega MTE support.
- The candidate Phase 1 checkpoint is `GLM-5.4-OPD-MXFP8` (reported
  `quant_method=mxfp8`, `fmt=e4m3`, weight block `[1,32]`, about 726.654 GiB).
  INT8 per-channel W8A8 is a different format and is not assumed compatible.
  Actual checkpoint reads and runtime qualification remain with the site that
  has access to the weights.
- The target Mega kernel has an A8W8/FP8 branch and `SplitBuffer` already
  accepts FP8 dispatch. The target Mega model admission/weight extractor is
  currently W4A8-specific; GLM W8A8 weight extraction and admission must be
  implemented rather than assuming the DeepSeek extractor.
- Phase 1 uses the existing FP8 dispatch. **C2 BF16 transport is deferred to
  the W4A4 phase** and is not a prerequisite for W8A8.
- The shared model/protocol parts are reused: GLM loop/attention/KV, remote
  proxies, logical/physical/canonical mapping, A router/shared and F
  routed-only placement, source descriptors, `BatchPlanV1`, ready selection,
  return ownership, and lifecycle.
- W4A4 replaces and is accepted through the compute/format portions; it does
  not require a second GLM adapter or batching rewrite.
- The sync CAMP2P W4A4 Graph performance track is independent: its success or
  failure does not automatically gate async development. Joint handling is
  required only for a native model-correctness problem shared by both paths.
- Blue-zone manifest analysis may use exported config, safetensors headers, and
  quantization metadata. Actual checkpoint reads require the site with weight
  access; this analysis does not need model loading or an NPU.

## 0.1 W4A8-MXFP single-source validation track

The available W4A8 checkpoint makes a single-source async Mega model-adaptation
pass the immediate next step; it does not replace the W8A8 batching work or its
evidence.

- Target the single-source `CAMAsyncMegaAFDConnector` GLM-5.4 path first. Do
  not start cross-loop batching until this path is constructed and loaded.
- Reuse the existing asynchronous GLM adapter work rather than building a second
  full adapter: the GLM `MegaModelSpec`, W8A8 F shell/weight extraction, and
  A-side router/shared wrapper provide the model layout and A/F framework. Add
  the W4A8 admission and weight-conversion branch alongside the retained W8A8
  branch.
- Port the asynchronous adapter separately onto the 0.36 sync base. The sync
  A/F adapter's 0.36 loop/layout/cycle-gate fixes must be preserved; do not
  reintroduce the removed 0.34 `apply_routed_scale_to_output`,
  `LoopConfig`, or `check_cycle_gate_weights` interfaces.
- Reject `enable_fused_mc2` and DeepGEMM MegaMoE backends that change the
  packed layer-weight layout. `enable_fused_mc2=0` alone is insufficient.
- Format confirmation must cover actual loaded tensors, not only config names:
  tensor dtype/shape, FP4 packing, group-32 E8M0 scales, and native post-load
  parameter layout. `expert_dtype="fp4"` is an existing DeepSeek admission
  condition, not a required GLM field; A8 is normally produced by runtime
  dynamic quantization and cannot be inferred from the checkpoint name alone.
- Order: confirm W4A8-MXFP format, capacity, and MTE topology; port the async
  adapter to 0.36; construct/load A/F; align single-source routed FFN; run the
  minimal async prefill/decode; only then admit batching.
- Single-source numerical alignment uses the same checkpoint with fixed hidden
  states and top-k, checking the routed output and that A-side shared/routed
  composition applies the routed scaling exactly once.
- Independent host protocol work may continue; device batching is deferred.

## 1. Decision

FFN cross-loop ready batching will be implemented on the **asynchronous Mega connector** (`CAMAsyncMegaAFDConnector`), not on synchronous CAMP2P.

- Synchronous CAMP2P W4A4 8A8F remains the separately selected Stage 1
  baseline. It receives no ready batching or automatic connector fallback in
  this plan.
- Phase 1 uses a W8A8/MXFP8 checkpoint to prove the GLM Mega adaptation and
  batching protocol. W4A4 compute/format support is Phase 2 and is no longer a
  prerequisite for the GLM adapter or host protocol.
- W8A8 work and evidence remain valid. A separate **W4A8-MXFP single-source
  validation track** is now the immediate priority for the available W4A8
  checkpoint; W4A8 remains a distinct format and is not a silent substitute for
  W8A8. Cross-loop batching still follows single-source correctness.
- The legacy W4A4 checkpoint name contains `prelude13-coda13-w8a8`. Its
  per-bank manifest remains required for the later W4A4 phase; legal mixed
  banks in that checkpoint must not be rejected merely because they are not
  pure W4A4.
- Do not switch connectors, checkpoints, or quantization formats silently when
  a gate fails. Stop and report the gate. 8A16F and same-supernode MTE remain
  unverified candidates, not achieved gates.

## 2. Target path disambiguation

There are two different “Mega” code paths. This plan targets only the first.

### Target: native Mega connector

- Connector: `CAMAsyncMegaAFDConnector`.
- Model spec: `MegaModelSpec` in `afd_plugin/connectors/npu/async_mega/mega_layers.py`.
- Expert weight contract: `LayerWeights` and the independent `mega_weights.convert_expert_weights()` / `pack_layer_weights()` path.
- Runtime/operator: `afd_plugin/connectors/npu/async_mega/mega_runtime.py` (`SplitBuffer`, `mega_ffn`) and `mega_pair_plan_contract`.
- Existing target Mega path uses packed FP4 expert weights with group-32 E8M0 scales and FP8 activation dispatch; its admission currently accepts the DeepSeek-V4/V4.1 family. The kernel has an A8W8/FP8 branch, but the GLM/W8A8 model admission and weight extraction are not implemented. W8A8 is the Phase 1 path; W4A4 is Phase 2.

### Non-target: Async CAM layered/Mega executor path

- `CAMAsyncAFDConnector` plus `AsyncCAMLayeredExecutor` / `AsyncCAMMegaExecutor` and `QuantizedExpertWeights` are the other async CAM path.
- Extending those classes does **not** give `CAMAsyncMegaAFDConnector` W4A4 support and is not evidence for this plan.
- The target path owns communication, source aggregation, and lifecycle even if native W4A4 operators are reused as compute primitives.

## 3. Scope

### In scope

- Phase 1: W8A8/MXFP8 expert computation with the existing FP8 dispatch in the target Mega path.
- Phase 2 (deferred): W4A4 compute/format replacement and acceptance, including C2 if selected for that phase.
- GLM-5.4 Mega A/F placement:
    - A keeps attention, KV, indexer, router, and shared experts.
    - F owns routed experts only (`shared_experts=0`), using the existing logical/physical/canonical mapping.
- Candidate 8A16F topology, subject to same-supernode MTE and capacity gates.
- Single-source target Mega correctness first.
- Up to two ready A-DP sources per combined routed-expert execution; first version only two **different** DPs.
- Same-pass and cross-pass readiness; loop pass is an attribution tag, not a compatibility condition.
- Versioned cluster plan/control structure, one authoritative F-domain coordinator, and fixed F-member set.
- Host selector/state-machine, early opportunity trace, and device multi-source PoC.
- Production selector behind a default-off option if the trace justifies it.

### Out of scope for Phase 1

- W4A4 compute/kernel work and C2 BF16 transport.
- Synchronous CAMP2P batching protocol changes.
- DBO/ubatching.
- Graph support for Mega.
- More than two sources in the first implementation.
- Replacing or modifying the checkpoint.
- Native baseline/parity work; it remains tracked separately on PR #780. Native/colocated comparison in P5 is an external dependency, not part of this plan’s implementation.
- Any fallback to a different connector, W4A8 checkpoint, or pure W8A8 release when a gate fails.

## 4. Architecture

### 4.1 Model placement

Add a Mega-specific GLM adapter layer rather than changing `AFDGlm54SyncFFN`:

- A Mega wrapper:
    - reuses existing GLM attention/KV/indexer/loop execution;
    - runs the native router and shared experts;
    - submits hidden rows and top-k IDs/weights for the routed branch to F; shared-expert execution stays on A.
- F Mega wrapper:
    - constructs only canonical routed expert owners;
    - extends the target Mega weight contract/extraction for each required bank format and loads its original weights/scales;
    - follows an accepted ready-source plan instead of the fixed sync layer/stage protocol.
- Reuse from the current adapter:
    - `glm54_weights.py` layout and logical/physical/canonical mapping;
    - role filtering;
    - GLM config/quantization admission;
    - loop/coda and role ownership manifest.
- Extend `MegaModelSpec` admission and target weight extraction for GLM; do not use the non-target `QuantizedExpertWeights` path as the target implementation.

### 4.2 Source descriptor and ready queues

A source is **one A-DP submission to one physical expert bank for one FFN invocation**; it may contain multiple requests. A source is not one request, and not one A DP.

Minimum source descriptor fields:

- source id and descriptor reference;
- session id;
- per-DP sequence/generation;
- DP index;
- physical expert bank id;
- logical slot and loop-pass attribution;
- token rows, route rows, expert ids;
- geometry and quant/activation format;
- publication ordinal;
- participating A/F consumers.

Each physical bank has a ready queue. A descriptor is ready only after every required A-TP member has published its input, routes, and metadata and the data is visible.

First implementation accepts at most two **distinct DP** sources. Duplicate DP indices remain rejected, consistent with the existing contract.

### 4.3 Selector, coordinator, and fairness

At each selection point:

1. discard unpublished, incompatible, or already claimed descriptors;
2. if a protected descriptor exists, anchor on it and add a compatible partner if ready;
3. otherwise prefer a compatible ready pair;
4. if no pair exists, execute the single ready source immediately;
5. never wait solely to form a pair;
6. use a count-based bypass threshold, not wall-clock fairness;
7. include **cross-bank arbitration**, not only per-bank queue order.

First implementation uses one authoritative **F-domain coordinator** and a fixed F-member set:

- the coordinator selects one plan and publishes its epoch;
- every fixed F member, including zero-row ranks, accepts/acknowledges the same plan;
- no rank independently observes ready state and substitutes its own selection;
- only after plan acceptance does the coordinator publish the kernel launch configuration.

The existing 22-value configuration is only a **kernel/transport launch descriptor** for `source_count` and two `(DP, sequence)` pairs. It is not a complete plan carrier: it has no session, bank, epoch, or descriptor reference. Add a versioned control structure separate from the launch configuration, e.g.:

```text
BatchPlanV1 {
  version, epoch, coordinator_id, bank_id, source_count,
  sources[] {
    source_id, session_id, dp_index, sequence, descriptor_ref,
    rows, geometry, quant_format
  },
  consumer_mask, plan_digest
}
```

Plan state machine:

```text
PROPOSE -> all fixed F members ACK -> COMMIT -> COMPLETE/RETIRE
        \-> ABORT (failed/missing ACK before COMMIT)
```

- `ACK` means that rank has validated the plan and retained/reserved the resources required for execution;
- `COMMIT` freezes the selected sources and forbids reselection;
- a missing/failed ACK transitions the uncommitted proposal to `ABORT` without executing it;
- `ABORT` revokes the resource reservations of every F member that already ACKed, and the sources may re-enter selection only after revocation is acknowledged complete;
- every fixed F member, including zero-row ranks, must ACK the same epoch;
- the launch configuration encodes the selected sources only after `COMMIT`;
- the first implementation does not require automatic fault recovery; if revocation cannot be completed, stop that session explicitly instead of reusing state.

The exact control transport and versioning are P0/P2 design gates. Loop pass is not part of the compatibility key; bank/version, expert ownership, geometry, and quant/activation semantics are.

### 4.4 Lifecycle and storage ownership

Implement explicit states with independent release events and acknowledgements:

```text
Prepared -> Fully Published -> Claimed by plan epoch
         -> Input Released
         -> F Route Copy Released
         -> Output Ready
         -> Output Consumed -> Retired
         -> A top-k ticket Released (independent of output readiness)
```

The release events are independent; no ordering implies that all route/top-k data must be released before `Output Ready`.

Required invariants:

- partial A-TP publication is not ready;
- every F consumer acknowledges input release before A may reuse input storage;
- **input release does not authorize early reclaim of routes, topk tensors, or descriptor metadata**; those need their own last-reader/release condition;
- F's routing copies/dispatch metadata are released after all required F consumers finish their last routing read;
- the A-side `DispatchTicket.topk_ids` and `topk_weights` are still read by `atten_recv()` on A; A releases those ticket tensors only after A-side combine/weighted merge finishes;
- every F consumer publishes output readiness before A may read;
- output space is reused only after all required readers acknowledge;
- zero-row F ranks still complete the protocol;
- cancelled/in-flight work drains before storage reuse;
- sequence wraparound and session reset cannot expose stale descriptors.

Storage ownership table:

| Storage | Last reader / owner | Reclamation condition |
| --- | --- | --- |
| Source hidden rows | all required F consumers | every F consumer acks input release |
| F route copy/dispatch metadata | all required F consumers | every F consumer acks route-copy release |
| A ticket top-k IDs/weights | A-side combine/weighted merge | A acks ticket-tensor release after combine completes |
| Descriptor/plan metadata | coordinator + all F consumers | plan retired, not merely input released |
| Plan epoch/control record | all fixed F members | all consumers ack plan completion/retirement |
| F output rows | required A readers | every A reader acks output consumed |
| Model weights/workspace | model/worker lifetime | process shutdown/reset only |
| Sequence/session slot | source owner + consumers | generation retired and no outstanding claim |

### 4.5 Target Mega execution: W8A8 first, W4A4 phase deferred

**Phase 1 (W8A8/MXFP8):** the target Mega kernel already has an A8W8/FP8
branch, and `SplitBuffer` already uses FP8 dispatch. The existing `mega_ffn()`
call and the host-only explicit-plan guard remain the execution base. The open
Phase 1 work is the W8A8 model/weight path, not a new A8W8 kernel:

- a GLM W8A8 weight extractor and model admission path;
- per-bank W8A8 manifest and scale/weight layout validation;
- 8A16F same-supernode MTE and per-rank capacity gates;
- GLM Mega A/F placement using the shared model/protocol code.

The Phase 1 path uses existing FP8 dispatch. It does not use C2 BF16 transport.

**Phase 2 (W4A4):** the earlier staged native W4A4 interface below is deferred
and becomes relevant only after the GLM W8A8 Mega path and batching protocol
are established. Current target behavior: F submits one `mega_ffn()` call; the
device side chooses the source and performs the computation. Native W4A4 is a
staged sequence: activation quantization, GMM1, intermediate activation
quantization, and GMM2. These are not directly interchangeable. Replacing the
target Mega kernel with separate Python native calls is not assumed.

The Phase 2 W4A4 PoC uses a **staged execution interface**:

```text
accept BatchPlanV1
  -> Mega dispatch / aggregate routed rows by expert
  -> native W4A4 compute
  -> Mega combine / return per source
```

Open interface items that P6 must close:

- how the dynamic bank, effective row count, and per-bank expert counts are passed to the compute operators;
- whether small control information may round-trip to host for the PoC;
- if the whole decision path must stay device-side, extend the target Mega kernel instead; do not assume native Python operators can be embedded directly.

The PoC may accept explicit host-control overhead if it is recorded as a PoC cost. It must not silently change the execution semantics or source ownership.

The existing `mega_pair_plan_contract` is host-only:

- `SplitBuffer.pair_configuration()` and `mega_ffn_pair()` are test-only;
- `ExplicitPlanUnsupported` rejects every explicit plan, including single-source;
- no production 22-value caller exists.

Implementation order:

1. device tiling/binding accept explicit one/two-source launch configurations after `BatchPlanV1` `COMMIT`;
2. dispatch/combine preserve source rows, routes, and output ownership;
3. sources are aggregated per expert **before** the expert computation;
4. combine scatters results to each source's original rows;
5. per-source completion and recycling;
6. remove `ExplicitPlanUnsupported` only after the above is qualified.

“One aggregated execution” does **not** mean only one kernel launch. The native staged path may launch several kernels; the requirement is that the two sources are aggregated per expert before computation, not that two separate FFN passes are executed. Actual HBM-traffic savings must be measured later.

### 4.6 Format phases: W8A8 first, W4A4 later

**Phase 1 (W8A8/MXFP8):** use the selected `GLM-5.4-OPD-MXFP8`-style checkpoint
with the existing FP8 dispatch and the target Mega A8W8/FP8 branch. Do not use
C2 BF16 transport in this phase. INT8 per-channel W8A8 is not the same format
and is not assumed compatible. The current `MegaModelSpec`/weight extractor is
W4A8-specific; GLM W8A8 admission and extraction are required.

The Phase 2 W4A4 compute and communication details below are retained for the
later replacement/acceptance phase; they do not gate Phase 1.

**Phase 2 compute format (W4A4 banks in target Mega):**

- weights are packed FP4 with group-32 E8M0 scales, as in the target Mega weight contract;
- activation semantics are A4W4: input is quantized to 4-bit MXFP4 on the required side;
- GMM1, intermediate activation quantization, GMM2, and output BF16 are separate steps;
- native W4A4/MXFP4 operators may be reused as compute primitives, but target Mega owns communication, source aggregation, and lifecycle;
- verify the actual checkpoint weight/scale layout against `mega_weights.convert_expert_weights()` before assuming compatibility;
- native W4A4 implementations use `dispose_tensor()`; reuse must not free communication windows, source inputs, or buffers still owned by the Mega protocol.

**Phase 2 mixed-bank execution:**

The manifest must map each bank to at least:

```text
bank -> weight format, scale format, activation quantization rule,
        compute entry point, workspace requirement
```

- If the original checkpoint contains both W4A4 and W8A8 banks, the Phase 2 implementation must cover the bank types that are actually traversed by the workload.
- Unsupported required execution formats must fail before startup with an explicit “unsupported bank execution format” error, including the bank identity.
- A legal checkpoint must not be rejected as malformed merely because it contains a format the first implementation has not added.
- Do not discover unsupported banks after startup or silently change the precision.

**Communication format (Phase 2 / W4A4):**

- Phase 1 W8A8 uses the existing FP8 dispatch and does not use C2.
- **C2 first (Phase 2)**: unified BF16 transport, with per-bank original activation quantization performed on the F side.
- **C1 later (Phase 2)**: FP4 payload plus scale transport, with target Mega support.
- C2 does not become W4A8 merely because transport is BF16; compute quantization remains per-bank original format.
- Current target `SplitBuffer` accepts only FP8 dispatch; C2 requires real communication-layout, capacity, buffer, and dispatch changes, not a configuration shortcut. C1 also requires target-protocol support.
- Record C2 bandwidth/workspace overhead separately; C2 is a PoC choice, not a performance claim.

Input quantization, intermediate activation quantization, and output combine must be documented separately.

## 5. Work packages and dependencies

P0-P6 are work packages within RFC #778 **Stage 2**. They do not replace the
RFC's three stages: model adaptation, ready batching, and DBO.

| Package | Dependency / permitted parallel work | Status |
| --- | --- | --- |
| P0 | First W8A8/MXFP8, topology, and capacity feasibility gate; independent host protocol design may start while its inputs are collected | **Not started; no PASS; 8A16F unverified** |
| P1 | Requires P0; W8A8/MXFP8 single-source GLM/transport/model correctness before real-model batching | Planned; no target-Mega W8A8 model qualification |
| P2 | Independent host design/tests may start now and run alongside P1; finalize contracts against P0 outputs | Planned; #781 is preliminary host ABI work, not this selector/state machine |
| P3 | After P0, synthetic data-path development may run alongside P1; device protocol acceptance requires the minimum P2 plan/lifecycle contract and its tests | Planned; no multi-source device qualification |
| P4 | Requires P1 single-source W8A8 GLM; collect opportunity traces early, without waiting for P3 to finish | Planned; no real GLM Mega opportunity evidence |
| P5 | Requires P2 protocol, P3 two-source correctness, and P4's proceed decision | Planned; no production selector or performance qualification |
| P6 | Phase 2 (deferred): W4A4 compute/format replacement and acceptance, only after the W8A8 model/protocol/batching path | Deferred; no W4A4 target-Mega qualification |

P0 decides whether the topology, supported bank formats, resource budget, and
compute/control interface provide a feasible route. A P0 PASS would not mean
that BF16 transport, the compute interface, or device support has already been
implemented. Their implementation and device qualification belong to P1/P3.
An unresolved or failed device feasibility gate stops dependent device work;
standalone host protocol work does not establish that the gate passed.

### P0. Go/no-go: W8A8/MXFP8 checkpoint, 8A16F topology, capacity, and model path

- Confirm the Phase 1 W8A8/MXFP8 checkpoint identity and format (candidate:
  `GLM-5.4-OPD-MXFP8`, reported `quant_method=mxfp8`, `fmt=e4m3`,
  weight block `[1,32]`, about 726.654 GiB). Do not substitute INT8 per-channel
  W8A8 or a pure W8A8 release without an explicit gate.
- Confirm the target Mega A8W8/FP8 kernel branch and `SplitBuffer` FP8 dispatch
  compatibility. Implement/validate the GLM W8A8 weight extractor and model
  admission; the existing target `mega_weights`/`MegaModelSpec` path is
  W4A8-specific and the DeepSeek extractor is not assumed reusable.
- 8A16F is only a **candidate** three-machine topology. Confirm the 24 ranks are
  one same-supernode MTE domain with `topo_type=0`. Existing public Mega device
  evidence is 2A2F/4A4F on a single node; historical A1/F12 W8A8 evidence is
  non-Mega, single-node A3. Synchronous CAMP2P success does not establish Mega
  MTE support. If the nodes are not one Mega MTE supernode, stop and report.
- Recompute per-rank capacity for A router/shared + F routed-only using the real
  W8A8 manifest: 726.654 GiB total and 699.032664 GiB F-owned are reported
  static figures; 8A16F gives 16 F ranks (about 43.7 GiB/F before overhead),
  while A=8 retains attention/router/shared and KV. Include activation,
  workspace, and communication buffers.
- Record the Phase 1 W8A8 checkpoint/format and topology gates. The legacy
  W4A4 `prelude13-coda13-w8a8` manifest and the A4W4 template audit are Phase 2
  gates (P6); they are not required to start the W8A8 model/protocol path.
- This is the first device go/no-go gate. It is **not started**; no 8A16F
  topology, W8A8 format, interface, or capacity PASS is claimed.

### P1. W8A8/MXFP8 single-source target Mega

- New GLM Mega A/F adapters with A router/shared and F routed-only placement.
- Implement GLM W8A8 weight extraction/model admission and load the Phase 1
  checkpoint manifest; use existing FP8 dispatch, not C2.
- Run single-source target Mega correctness. Freeze routed-branch row output,
  expert counts, routing, and output-ownership comparisons against the W8A8
  reference before batching.
- No batching, no selector yet. W4A4 compute is not a precondition.

### P2. Host selector and protocol

- Source descriptor, per-bank queues, cross-bank arbitration, versioned `BatchPlanV1`, `PROPOSE/ACK/COMMIT/COMPLETE/ABORT`, authoritative coordinator, plan epoch, lifecycle, and storage-release table.
- Tests for partial publication, pair/single selection, no active waiting, duplicate-DP rejection, same/cross-pass eligibility, cross-bank fairness, ACK/resource reservation, partial-ACK/rejected-ACK ABORT, revocation completion before source reuse, zero-row ranks, F route-copy release, A ticket-tensor release, wraparound, and cancellation.
- Regression: one F ACKs while another rejects; verify no resource leak, no duplicate claim, no stale-epoch execution, and sources wait for revocation-complete before rejoining selection.
- This can proceed in parallel with P1.

### P3. Device two-source PoC and plan enablement

- Extend target-Mega explicit-plan tiling/binding and dispatch/compute/combine path for one/two sources.
- Small multi-A/F synthetic fixture first; data-path development can run in parallel with P1 after P0. Protocol acceptance depends on the minimum P2 plan/lifecycle contract and tests.
- Verify aggregation before compute, row mapping, overflow/capacity, expert counts, single fallback, route/descriptor lifetime, and output ownership.
- Multiple kernel launches are allowed; two separate FFN passes are not.
- Remove the explicit-plan guard only after the PoC and regression checks pass.

### P4. GLM integration and early opportunity trace

- Run real GLM single-source target Mega and collect ready/wait/expert-overlap traces early.
- Record source DP, generation/sequence, logical slot, physical bank, pass, effective rows/expert counts, publication/readiness/claim timing, and F service time.
- Predeclare a proceed/defer criterion before investing in a production selector.
- If opportunities are insufficient, keep single-source and defer batching; do not add waits to inflate pairing.

### P5. Production selector and performance

Requires P2, P3, and the P4 proceed decision; a promising opportunity trace alone is not sufficient.

- Enable batching behind a default-off option.
- Compare:
    - single-source async Mega;
    - same-pass batching;
    - same+cross-pass batching;
    - native/colocated GLM comparison only when externally available (external dependency).
- Report pair rate, cross-pass share, expert overlap, queue delay, F idle, prefill tokens/s, TTFT, TPOT, and tails.
- Keep accuracy/lifecycle regressions gated separately from performance.

### P6. W4A4 compute/format replacement and acceptance (Phase 2, deferred)

This package is not a prerequisite for Phase 1 model/protocol/batching work.

- After the W8A8 model/protocol/batching path is established, replace only the
  compute/format portions with W4A4; retain the GLM adapter, placement, source
  descriptors, plan, selector, and batching lifecycle.
- Export the legacy W4A4 checkpoint's per-bank manifest and preserve legal mixed
  banks. Confirm the final 8-card target capacity, accuracy, and performance
  separately.
- Audit existing AFD async-Mega A4W4 template remnants before treating them as
  reusable: current W4 wave GMM1 calls `RunGmm1A8W4` (FP8 static assertion), the
  declared `ENABLE_A4W4` is not wired into that GMM1 path, and E2M1 mode
  promotes intermediate activation quantization to FP8 and uses GMM2 A8W4.
  Verify input quantization, post-SwiGLU activation quantization, and GMM2
  against the frozen native reference. This is not a runtime/tiling-only switch
  and the development estimate is not reduced before the audit passes.
- C2/C1 communication choices belong to this phase. FP4 send/recv verification
  is a C1 investigation, not a Phase 1 W8A8 or C2 prerequisite.

## 6. Acceptance gates

### 6.1 Two-layer numerical comparison

Synchronous F includes router, shared experts, and routed experts. Mega F returns only routed experts. Compare at two distinct boundaries.

**Operator/protocol layer (fixed routing):**

- use the same hidden states, top-k IDs, and top-k weights for both paths;
- compare only the routed branch;
- check each source's output, expert counts, row ownership, and writeback indices;
- expert counts, source identity, and writeback indices must be identical;
- floating-point outputs use a pre-frozen tolerance.

**Model layer:**

- preserve each path's own execution placement—do not move the sync path's shared/routed combination to A just for comparison;
- compare at the same semantic boundary after shared/routed combination and scaling are complete in both paths;
- compare the complete FFN output and teacher-forced logits;
- verify that routed scaling is applied exactly once;
- use a fixed-generation regression in addition to logits.

The 97.65% GSM8K result is a W4A4 task-level reference from the 126/128 eager
run. It is **not** the W8A8 Phase 1 accuracy contract and must not be relabeled
as W8A8 or Mega accuracy. Phase 1 needs its own W8A8 numerical reference
(fixed-routing FFN rows, expert counts, row ownership, and full FFN/logits
comparison against the appropriate W8A8 reference). Keep the original W4A4
`max_out_len=2048` contract and the two truncated samples for the later W4A4
phase; a full 4096-budget rerun is not required to start development. The
device reference was collected at `370d120c`; `90a6a114` has not completed an
NPU rerun. Record the distinction.

### 6.2 Protocol and device

- Source publication/claim/reclamation invariants pass, including zero-row F ranks, cancellation, route/descriptor lifetime, and cross-bank fairness.
- `BatchPlanV1` completes `PROPOSE -> ACK -> COMMIT` with exactly one authoritative plan epoch; failed/missing ACK enters `ABORT` without execution and revokes every successful ACK reservation before any source rejoins selection; COMMIT forbids reselection.
- Partial-ACK failure is tested: no resource leak, no duplicate claim, no stale-epoch execution; if revocation cannot complete, the session stops explicitly.
- ACK includes resource retention/reservation; no rank substitutes a different source.
- Device traces prove aggregation per expert before compute; multiple kernel launches are acceptable; two separate FFN passes are not.
- Single-source fallback remains equivalent to legacy behavior and never waits for a partner.
- Batching is default-off until functionally and numerically qualified.
- Performance claims compare identical resources, checkpoint, workload, profiler state, and latency targets.
- Native/colocated comparison is an external dependency and must not be counted as part of this plan’s acceptance evidence.

## 7. First-version choices

| Topic | First-version decision |
| --- | --- |
| Compute backend | Phase 1: W8A8/MXFP8 using the target Mega A8W8/FP8 branch; W4A4 compute is Phase 2 (P6). |
| Communication format | Phase 1: existing FP8 dispatch; C2 BF16/C1 FP4 are deferred to the W4A4 phase. |
| BatchPlanV1 | `PROPOSE -> all F ACK -> COMMIT -> COMPLETE/RETIRE`; failed/missing ACK goes to `ABORT`, which revokes successful ACK reservations before source reuse; ACK means validated and resources retained; COMMIT forbids reselection. |
| Accuracy contract | Phase 1 needs its own W8A8 reference; W4A4 97.65% GSM8K remains a later W4A4 task-level reference, not a W8A8 acceptance number. |
| Mixed banks | Phase 2 W4A4: select each bank’s original compute format; fail before startup with explicit “unsupported bank” error if a required format is not implemented. Phase 1 W8A8 uses the W8A8 manifest and existing FP8 dispatch. |

## 8. Open questions for P0/review

1. Phase 1 W8A8/MXFP8 checkpoint identity: is `GLM-5.4-OPD-MXFP8`
   (`mxfp8`, `fmt=e4m3`, block `[1,32]`) the selected Phase 1 weight set, and
   can the target Mega A8W8/FP8 branch consume its weight/scale layout? INT8
   per-channel is not assumed compatible.
2. 8A16F candidate: do the three machines/24 ranks form one same-supernode MTE
   domain (`topo_type=0`), and are the per-F-rank weights/scales, A
   router/shared/attention/KV, workspace, and communication buffers within
   capacity? No 8A16F AFD precedent is claimed.
3. Exactly which target Mega model admission and weight-extraction changes are
   needed for GLM W8A8; the current `MegaModelSpec`/`mega_weights` and DeepSeek
   extractor are W4A8-specific.
4. Exact `BatchPlanV1` control transport, ACK/COMMIT/ABORT implementation,
   partial-ACK revocation protocol, and reserved resource model; what must be
   device-resident versus host-mediated?
5. Phase 2 W4A4: the existing A4W4 template audit above; C2 BF16/C1 FP4
   communication choices; per-bank mixed-format manifest and 8-card
   capacity/accuracy/performance acceptance.
6. Frozen Phase 1 W8A8 row-level FFN tolerance, expert-count assertions, and
   fixed-input logits/generation regression set.
