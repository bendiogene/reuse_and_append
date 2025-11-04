# Reuse-and-Append Memory (RAM): A mechanistic interpretation of Latent Cause theory

## Core Principles:

The RAM principle posits:

1. **Neural Reuse**: Familiar features activate existing (lower-plasticity) neurons
2. **Novel Recruitment**: Novel aspects recruit more virgin (higher-plasticity) neurons in a graded, continuous fashion
3. **Episodic Uniqueness**: Time cells and context ensure each experience is unique: "we never swim in the same river twice"
4. **Sparse Binding**: Events form through conjunctive binding of co-active features
5. **Pattern Completion**: Partial cues trigger retrieval of the most related past event memories

---

## Current implementation

### 1. Feature-Level Representation

**Paper**: Features are learned representations that emerge from experience.
**Implementation**: Features are **pre-allocated random sparse sets** that live in disjoint index ranges.

The class layout is:

```python
# Disjoint index spaces (set up in __init__)
CS:      [idx_cs_start,  idx_cs_start  + n_cs)
Context: [idx_ctx_start, idx_ctx_start + n_ctx)
Time:    [idx_time_start,idx_time_start+ n_time)
Silence: [idx_sil_start, idx_sil_start + n_sil)
US:      [idx_us_start,  idx_us_start  + n_us)
No-US:   [idx_nous_start,idx_nous_start+ n_nous)  # disjoint from US
```

Typical schedule configuration (see `_common_kwargs_for_schedule`) uses:

```python
n_cs=16,  k_cs=2
n_ctx=64, k_ctx=16
n_time large (e.g., 100000), k_time=8
n_us=24,  k_us=6
n_sil=16, k_sil=4
n_nous=24, k_nous=6
```

**Time cells are now provided by a global non-wrapping `TimeTape`**:

```python
self.Tape = TimeTape(start_idx=self.idx_time_start, n_time=n_time, k_time=k_time)
active_time = self.Tape.get(global_step)  # k_time contiguous time indices
```

At global step `t`, the active time indices are a contiguous window `[start+t, start+t+k_time)`. There is no wrapping, so `n_time` must exceed the total planned steps.

This simplification isolates the core RAM dynamics (reuse, recruitment, binding) without implementing a full feature-learning system. Random sparse allocation preserves the key property that each feature family contributes distinct neurons to event representations. Context similarity is controlled by `ctx_overlap ∈ [0, 1]`:

* `ctx_overlap=0.0` → disjoint contexts (maximal renewal)
* `ctx_overlap=0.3` → 30% shared neurons (moderate renewal)
* `ctx_overlap=1.0` → identical contexts (no renewal)

---

### 2. Event-Level Representations

**Paper**:
[
E_t = f_{\text{sparse}}(x_t, r_t, c_t, \tau_t)
]

**Implementation**: Cues are built separately for external trials and for silence.

```python
# External trials: CS, context, time, optional US, and optional No‑US features
def make_external_cue(self, cs: bool, ctx_label: str, us_present: bool, step_index: int) -> Set[int]:
    cue = set()
    if cs:
        cue |= self.CS_tone
    cue |= self.context_features(ctx_label)     # CtxA or CtxB with controlled overlap
    cue |= self.time_cells(step_index)          # from TimeTape
    if us_present:
        cue |= self.US_shock
    # Optional No‑US marker injection controlled by the No‑US option (see below)
    # Delayed discovery governs when these markers appear
    return cue

# Silence: a stable "silence core", time cells, and an optional sample from a rehearsal target
def make_silence_cue(self, step_index: int, silence_core: Set[int], rehearsal_target: Optional[Event], allow_rehearsal: bool) -> Set[int]:
    cue = set(silence_core)
    cue |= self.time_cells(step_index)
    if allow_rehearsal and rehearsal_target is not None:
        # Sample a fraction of that event's neurons (see rehearsal_sample_frac which controls memory reconstruction "vividness")
        cue |= sample_subset(rehearsal_target.neurons)
    return cue
```

Each trial produces a **unique sparse pattern** because time cells shift every step and contexts differ in their neurons. Even identical CS + context pairs at different times are distinct due to the time tape.

---

### 3. Retrieval Dynamics

**Overlap modes** determine how similarity between a cue and an event is computed (details in a dedicated section below). Overlaps are converted to activations via one of two normalization rules:

* **Softmax** (paper-faithful):
  [
  P(E_k \mid \text{cue}) = \frac{\exp(\beta\cdot \text{overlap}_k)}{\sum_j \exp(\beta\cdot \text{overlap}_j)}
  ]
  Larger `beta` produces sharper competition.

* **Divisive normalization** (exploratory):
  [
  P(E_k \mid \text{cue}) = \frac{\text{overlap}_k}{\sigma + \sum_j \text{overlap}_j}
  ]
  Softer competition with a tunable offset `div_sigma`.

**Event-to-event links** add a retrieval bonus:

* **Co-activation links**: whenever two events are sufficiently co-active in the same step, a symmetric link increments by
  [
  \Delta L_{ij} = \text{link_alpha} \cdot a_i \cdot a_j
  ]
  This is a simple Hebbian rule gated by `coact_thresh`.

* **Sequential links in silence**: when the rehearsal mechanism activates event A then event B on consecutive silence steps, a symmetric link strengthens proportionally to the current activation of B:
  [
  \Delta L_{BA} = \text{link_alpha} \cdot a_B
  ]
  This is also a simple Hebbian rule.

During retrieval, link-derived bonuses are added and, if `renorm_after_link=True`, the activations are renormalized.

**Tags** (see section below) track salience for rehearsal and do not affect retrieval directly.

---

### 4. Event-to-Outcome Associations

All retrieved events contribute to the outcomes in proportion to their activations:

```python
EF = Σ_e   a_e * w_fear[e]
EN = Σ_e   a_e * w_no[e]
```

Weights are clipped so that `w_fear[e] + w_no[e] ≤ wmax`.

We **do not** connect for now features directly to outcomes. Only **event** neurons connect to outcome ensembles (can be explored in future work).

---

### 5. Outcome Competition

Fear and No-Fear are modeled as mutually inhibiting populations settled iteratively:

[
\begin{aligned}
F &\leftarrow \max\left(0, ; b_F + w_{US\to F}\cdot\mathbb{1}[US] + EF - \gamma N \right) \
N &\leftarrow \max\left(0, ; b_N + EN - \gamma F \right)
\end{aligned}
]

* `b_F`, `b_N` are baselines
* `w_USF` provides an innate US to Fear drive when the US is present
* `γ` controls mutual inhibition strength
* 6 iterations are used by default

---

### 6. Association Learning with **graded virginity** (novelty modulation)

When `novelty_modulated=True`, each event `E_i` carries a plasticity parameter `phi ∈ [0,1]` that modulates how much it learns. The learning rule follows the paper text:

[
\Delta W(E_i \to O_j) ;=; \eta \cdot \sigma(E_i) \cdot \sigma(O_j) \cdot \phi(E_i)
]

* `η` is the learning rate (`eta_ext` for external trials, `eta_imag` during silence)
* `σ(E_i)` is the event activation `a_i`
* `σ(O_j)` is the outcome activity (the code collapses this into channel choice)
* `φ(E_i)` is the graded plasticity of the event, initialized at `phi_init`, decays with use, and recovers with disuse

**Use-dependent decay and disuse recovery** of `φ`:

* If an event is active at a step, `φ ← max(phi_min, φ * (1 − phi_decay_use * a_i))`
* If inactive, `φ ← min(1, φ + phi_recovery)`

**Consolidation budget** (optional): if `consolidate_and_reset=True`, we accumulate a budget per event using the **raw** single-channel increment magnitude
[
\text{budget} ;{+}{=}; \left|\eta \cdot a_i \cdot \phi(E_i)\right|
]
before clipping. When the budget crosses `min_consolidation_budget`, the event becomes **permanent**. See next section for resets.

> Practical note
> In this implementation **all retrieved events** update their outcome weights in proportion to their activations and their `φ`. Recent events tend to have higher `φ`, so they learn more. Older events can still adapt if reactivated, but less so as their `φ` decays.

---

### 7. Allocation, reuse, consolidation, and reset

**Allocate or reuse**: On each step, we either reuse the most similr existing event or allocate a new one using **cue-centric coverage** for novelty detection:

* Compute **coverage** scores for all events (how much of the current cue is explained by each existing memory)
* If the best coverage ≥ `tau_merge`, **reuse** that event (cue is well-explained by existing memory)
* Otherwise **allocate** a new event with `φ = phi_init` (cue contains substantial novel features)

This is separate from retrieval, which uses **memory-centric overlap** in `get_activations()`.

`allocate_on_silence=True` applies the same policy during silence steps.

**Consolidate and reset** (only if `consolidate_and_reset=True`):

* Events whose consolidation budget reaches `min_consolidation_budget` become `permanent=True`
* Non-permanent events are **removed** if their age exceeds `virgin_reset_time` steps since birth

  * Removal deletes their neurons as a bound unit, their tags, and all links. This implements a simple "re-virginize by deletion" policy for representations that did not consolidate

**Defaults note**: the class defaults are `min_consolidation_budget=5.0` and `virgin_reset_time=20`. The demo schedules override to `min_consolidation_budget=1.0` to make consolidation visible in short runs.

---

### Silence, rehearsal, tags, and links

Silence periods let the model **rehearse** selected events and form links.

* At the start of a silence block, a **silence core** is sampled from the Silence pool.
* A **rehearsal pool** of up to `rehearsal_pool_size` events is chosen:

  * Prefer top events by **tag** value (if any tags exist)
  * Otherwise prefer most recent events by `last_active_step`
* On each silence step (up to `max_rehearsal_streak`), we cycle through the pool and optionally inject a **subset** of the target event's neurons into the cue. The subset size is `rehearsal_sample_frac × |event|`. This is meant to capture memory reconstruction vividness (how much of the original memory is brought back).
* **Sequential links** are formed between consecutive rehearsal targets.
* **Co-activation links** are formed within a step when activations exceed `coact_thresh`.

**Tags and what do they measure**

Tags are a scalar salience measure per event that supports rehearsal selection. They are **not** used directly in retrieval competition.

* Each step, tags decay: `tag[e] ← tag[e] * tag_decay`
* If an event's activation `a_e` exceeds `tag_update_thresh`, its tag increases by `tag_gain * a_e`
* Interpretation: a tag integrates **recent activation above threshold**, with exponential decay. This is a simple eligibility-like trace for prioritizing rehearsal.
* This is consistent with simple intuition: more active events during behavior get marked and are more likely to be rehearsed later.

---

### Handling the US and the **three No‑US options**

We always include an **innate** US to Fear drive via `w_USF * 1[US]`. In addition, the model can represent and use **No‑US** information in three ways. These options are controlled by `option_kwargs(option_id)`:

**Option 0: Baseline (no No‑US features, no δN)**

* `noUS_features=False`, `noUS_drive_to_NoFear=False`
* The model does not explicitly represent the absence of US and does not add any direct bump to No-Fear when US is absent. Only learned event->outcome weights matter.

**Option 1: External teacher δN (no features, δN whenever !US)**

* `noUS_features=False`, `noUS_drive_to_NoFear=True`
* When US is absent on an external step, a fixed bump `δN = w_NoUS_to_N` is added to the No-Fear input.
* This simulates an external teacher/detector of the absence of US without changing cues.
* Interpretation: External supervision signal that directly promotes No-Fear learning when US is objectively absent.

**Option 2: Internal No‑US discovery + δN (inhibitory rebound)**

* `noUS_features=True`, `noUS_drive_to_NoFear=True`
* **(candidate) biological mechanism**:
  1. CS reactivates the acquisition memory, causing top-down reactivation of US features
  2. Simultaneously, the current external cue has no US features (bottom-up mismatch)
  3. Release from inhibition causes No-US neurons to rebound above baseline
* **Implementation**: When US is **expected** (based on retrieval voting) but **absent**, No‑US marker features are injected into the cue
* **δN application**: The bump is applied whenever No-US memories dominate retrieval (`no_us_vote > us_vote`)
* **Key change from earlier versions**: No decay mechanism - the bump is applied consistently whenever the detection condition is met, not as a decaying rebound
* Expectation is computed from retrieval: `us_vote` vs `no_us_vote` derived from whether retrieved events contain US features
* No‑US markers participate in overlap (weight set by `noUS_in_overlap_weight`)
* Interpretation: Creates explicit No-US memories that compete with US-predicting memories

**Where δN is applied**

* By default, δN is applied on external steps (`noUS_on_external=True`)
* The code also supports applying δN during silence(`noUS_on_silence=True`, off by default) (but not sure yet it)

**Amplitudes**

* Class default `w_NoUS_to_N=0.07`. Demo options commonly use `0.65` to make the effect visible in short runs

---

### Dual-Metric Design: Overlap vs Coverage

The model uses **two distinct similarity metrics** for different purposes:

#### 1. OVERLAP (memory-centric) — for RETRIEVAL / pattern completion
**Question**: "How much of this stored memory is activated by the cue?"

**Formula**: `overlap = |cue ∩ memory| / |memory|`

**Use**: `get_activations()` - determining which memories are retrieved

**Intuition**: Pattern completion naturally asks how much of a stored memory is being triggered.

#### 2. COVERAGE (cue-centric) — for ALLOCATION / novelty detection
**Question**: "How much of this new experience is explained by existing memories?"

**Formula**: `coverage = |cue ∩ memory| / |cue|`

**Use**: `allocate_or_reuse()` - deciding whether experience is novel enough for new memory

**Intuition**: Novelty detection asks whether the current experience contains features not yet captured.

Both metrics respect the chosen `overlap_mode` (simple/weighted/content_only/twostage) for consistency:

1. **simple**
   Unweighted computation.
   - Overlap: `|cue ∩ event| / |event|`
   - Coverage: `|cue ∩ event| / |cue|`

2. **weighted**
   Weighted counts over disjoint pools (CS, Context, Time, US, and No‑US), using `w_cs, w_ctx, w_time, w_us` and `noUS_in_overlap_weight` for No‑US.
   - Overlap: weighted intersection / weighted event total
   - Coverage: weighted intersection / weighted cue total

3. **content_only**
   Ignores Time cells in both cue and event when scoring (same denominator logic applies).

4. **twostage**
   Stage 1: weighted content similarity (respecting memory-centric or cue-centric denominator).
   Stage 2: multiplicative temporal modulation:
   `score = content_sim * (1 − temporal_weight + temporal_weight * time_sim)`

---

### Parameters used in `_common_kwargs_for_schedule`

These are the main knobs, organized by role.

**Allocation and overlap**

* `overlap_mode`: `"simple" | "weighted" | "content_only" | "twostage"`
* `norm_mode`: `"softmax" | "divisive"`
* `allocate_on_silence`: also allocate or reuse during silence
* `k_time`: number of active time cells per step (from the global tape)
* `tau_merge`: reuse threshold. Reuse the best prior event if `max_overlap ≥ tau_merge`
* `ctx_overlap`: fraction of neurons shared between `CtxA` and `CtxB`
* If `weighted`: `w_cs, w_ctx, w_time, w_us`
* If `twostage`: `temporal_weight` controls how much time similarity modulates content similarity
* Softmax parameters: `beta`; divisive parameter: `div_sigma`

**Rehearsal**

* `rehearsal_sample_frac`: how much of a target event is injected during silence rehearsal
* `max_rehearsal_streak`: number of silence steps that may include rehearsal in a block
* `rehearsal_pool_size`: fixed at 3 in the class

**Links and tags**

* `link_alpha`, `link_gamma`: link growth and retrieval gain multiplier
* `coact_thresh`: minimum activation to consider co-activation
* `tag_gain`, `tag_decay`, `tag_update_thresh`: govern tag growth and decay

**Learning**

* `eta_ext`, `eta_imag`: learning rates for external vs silence
* `wmax`: cap for `w_fear + w_no` per event

**Outcomes**

* `b_F`, `b_N`: baselines for Fear and No‑Fear
* `g` (gamma): mutual inhibition
* `w_USF`: innate US drive to Fear

**Novelty modulation (graded virginity)**

* `novelty_modulated`: enable `φ` scaling of learning
* `phi_init`, `phi_min`: initialization and lower bound for plasticity
* `phi_decay_use`: use-dependent multiplicative decay per step scaled by activation
* `phi_recovery`: additive recovery per inactive step
* `phi_recovery_act_thresh`: what counts as inactive for recovery

**Consolidation and reset**

* `consolidate_and_reset`: enable budget tracking and removal of non-permanent events
* `min_consolidation_budget`: budget threshold for becoming permanent
* `virgin_reset_time`: remove non-permanent events after this age (in steps)

**No‑US handling**

* `noUS_features`: enable a dedicated No‑US feature channel (sparse marker)
* `n_nous, k_nous`: size and sparsity of the No‑US channel
* `noUS_in_overlap_weight`: weight for No‑US features in the weighted overlap mode
* `noUS_drive_to_NoFear`: add δN to No‑Fear input when conditions are met
* `w_NoUS_to_N`: magnitude of δN
* `noUS_on_external`, `noUS_on_silence`: where δN can be applied
* `us_expect_margin`: margin by which the US vote must exceed the No‑US vote to count as "US expected"

---

## Classical Phenomena spontaneously Emerge under certain conditions

### Extinction (Context B)

* **Mechanism**: New events bound to `CS + CtxB + time` acquire No‑Fear weights during extinction.
* **No overwrite**: Original `E_acq (CS + CtxA + early time)` remains intact.
* **Result**: Competing memories coexist, with retrieval governed by cue overlap, links, and learned weights.

### Renewal (Return to Context A)

* **Mechanism**: `CS + CtxA` cues overlap more with acquisition events than with B-extinction events.
* **Winner**: Acquisition events tend to dominate retrieval, so Fear returns.
* With `ctx_overlap=0.3`, context provides moderate discriminative power.

### MS effect


###  ⚠️ Spontaneous Recovery  (Not Yet tested)
Not explicitly implemented as a rule. The new consolidation/reset and silence rehearsal may create recovery-like effects under some regimes, but there is no dedicated bias toward older events yet.
[Placeholder: add a concrete recipe if we standardize settings that robustly show SR]

### ⚠️ Reinstatement (Not Yet Implemented)
US-alone trials can now leverage linking and the US vote, but we do not yet include a dedicated reinstatement protocol that biases retrieval to the original CS→US memory.
[Placeholder: add a minimal schedule and settings once finalized]




---

## Inspecting model state

* `model.events_df()` gives a table of events with `w_fear`, `w_no`, `phi`, `cons_budget`, `permanent`, and recency metrics.
* `model.logs` (list of dicts) records per-step diagnostics including:

  * overlaps, activations before and after links, link bonuses
  * winner id and overlap, rehearsal target, pool, and index
  * inputs to outcomes, settled `F`, `N`, and the chosen outcome
  * current tags, top events, count of events, allocation decisions
  * `us_vote`, `no_us_vote`, expected US, No‑US bump, and rebound state
  * plasticity `phi`, `cons_budget`, `permanent` flags, and which events consolidated or were removed at that step

---

## Notes and limitations

* Time cells do not wrap. Ensure `n_time` is larger than the total number of planned steps.
* Consolidation and reset are coarse: permanence is a threshold on a budget, and non-permanent events are deleted after a fixed age. This is a simple proxy (for now) for longer-term consolidation.
* "No‑US Option 3" uses a simple vote-based expectation and a geometric rebound. This is a compact heuristic rather than a detailed circuit model.

---

## Short glossary

* **Tag**: decaying salience used to pick events for rehearsal. Grows with above-threshold activation.
* **Link**: Hebbian association between events formed by *simultaneous within-step* co-activation or by *sequential* rehearsal. 
* **φ (phi)**: an event's plasticity. High when newly recruited, decreases with use, recovers with disuse. Scales learning updates.
* **Permanent event**: an event whose consolidation budget crossed the threshold. Not removed by the virgin reset policy.
* **Virgin reset**: non-permanent events older than `virgin_reset_time` are removed, freeing representational space.

---

### Pseudocode summary of a step

```python
# 1) Build cue (external or silence)
cue = make_external_cue(...)  or  make_silence_cue(...)

# 2) Allocate or reuse event for this cue (if allowed on this step)
event, allocated, best_overlap = allocate_or_reuse(cue, born_idx=global_step)

# 3) Retrieve
acts_base = normalize([overlap(cue, e) for e in events])
acts, link_bonus = augment_with_links(acts_base)

# 4) Outcome competition and No‑US handling
us_vote, no_us_vote, expected_us = compute_votes(acts)
delta_N = compute_noUS_bump(expected_us, us_present, options)
F, N = settle_outcomes(acts, us_present, delta_N)

# 5) Learning with graded virginity
hebbian_update(acts, outcome=("Fear" if F > N else "No-Fear"), eta)

# 6) Plasticity update and consolidation/reset
update_phi(acts)
consolidate_and_maybe_remove_old_events()

# 7) Tags and links
update_tags(acts)
form_links_from_coactivity(acts)
maybe_form_sequential_link_in_silence()

# 8) Logging
```

