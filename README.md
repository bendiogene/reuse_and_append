<div align="center">

# The Reuse-and-Append Memory principle

Code for the paper **"The Reuse-and-Append Memory Principle: Application to Latent Cause Inference"**<br>
Zied Ben Houidi and Samuel J. Gershman<br>
*Under review*

</div>

![RAM Model Overview](paper_figure_1.png)

Paper figures: `plot_realistic_schedules.ipynb` &nbsp;·&nbsp; Paper tables: `paper_tables.ipynb`<br>
Released under the MIT License (see [`LICENSE`](LICENSE)).

## Core Principles:

1. **Neural Reuse**: Familiar features activate existing (lower-plasticity) neurons
2. **Novel Recruitment**: Novel aspects recruit more virgin (higher-plasticity) neurons in a graded, continuous fashion
3. **Episodic Uniqueness**: Time cells and context ensure each experience is unique: "we never swim in the same river twice"
4. **Sparse Binding**: Events form through conjunctive binding of co-active features
5. **Pattern Completion**: Partial cues trigger retrieval of the most related past event memories

---

## Code Structure

| File | Description |
|------|-------------|
| `RAM_novelty_SR_newborn_schedule_real.py` | **Main model**: `RAM_Hebb_V16_Tape` class, realistic schedule builders, `evaluate_all_real()`, all config functions. |
| `plot_helper.py` | `plot_ram_v16_results()`: Fear/No-Fear dynamics visualization. |
| `plot_realistic_schedules.ipynb` | **Paper figures**: 5 schedules with paper-ready plots and event lifecycle analysis. |
| `Standard_schedules.ipynb` | **Standard schedule analysis**: acquisition, extinction, renewal, SR dynamics. |
| `Monfils_B.ipynb` | **Monfils-Schiller mechanism**: bridge event lifecycle, link ablation, counterfactual analysis. |
| `paper_tables.ipynb` | **Paper tables**: LaTeX tables for sensitivity, ablation, and results. |
| `dashboard.ipynb` | **Dashboard**: interactive parameter exploration. |
| `RAM_v1/` | Archive: prior model version (`RAM_novelty_SR_newborn.py`) + old notebooks + compressed-schedule tests. |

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

Typical feature pool sizes (see `real_base_config()`):

```python
n_cs=256,  k_cs=32
n_ctx=256, k_ctx=32
n_time=100000, k_time=40
n_us=256,  k_us=32
n_sil=256, k_sil=32
n_nous=256, k_nous=32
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

* **Sequential links in silence**: when the rehearsal mechanism activates event A then event B on consecutive silence steps, a bidirectional link strengthens:
  [
  \Delta L_{BA} = \Delta L_{AB} = \text{link_alpha} \cdot a_B
  ]
  This extends "neurons that fire together wire together" to sequential activation: concepts activated close in time (not just simultaneously) also form associations. Since the model uses discrete time steps where events can't persist across steps, sequential linking during rehearsal captures temporal contiguity that would naturally occur in continuous-time neural dynamics.

During retrieval, link-derived bonuses are added and, if `renorm_after_link=True`, the activations are renormalized.

**Tags** (see section below) track salience for rehearsal and do not affect retrieval directly.

---

### 4. Event-to-Outcome Associations

All retrieved events contribute to the outcomes in proportion to their activations:

```python
EF = Σ_e   a_e * w_fear[e]
EN = Σ_e   a_e * w_no[e]
```

**Weight clipping**: `w_fear[e] ≤ w_fear_max` and `w_no[e] ≤ w_no_max`. In the current config, all caps are equal: `w_fear_max = w_no_max = w_cs_fear_max = 1.0`. This eliminates asymmetry between pathways; the balance between Fear and NoFear is controlled by weight decay (see below) rather than cap tuning.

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
* **Metaplastic protection**: When an event becomes permanent, its plasticity φ is frozen at `phi_min`. This makes consolidated memories resistant to further modification - they become "stubborn" and learn very slowly even when reactivated.
* Non-permanent events are **removed** if their age exceeds `virgin_reset_time` steps since birth

  * Removal deletes their neurons as a bound unit, their tags, and all links. This implements a simple "re-virginize by deletion" policy for representations that did not consolidate

**Defaults note**: the class defaults are `min_consolidation_budget=5.0` and `virgin_reset_time=20`. The demo schedules override to `min_consolidation_budget=1.0` to make consolidation visible in short runs.

---

### 8. Retrieval-induced lability (reconsolidation)

When `lability_enabled=True`, consolidated (permanent) memories can temporarily become labile when strongly reactivated, allowing them to be modified before re-stabilizing. This implements reconsolidation.

**Parameters**:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `lability_enabled` | False | Master toggle for retrieval-induced lability |
| `lability_threshold` | 0.15 | Minimum activation to trigger lability |
| `lability_strength` | 0.5 | How much φ is restored on strong retrieval (0-1 scale) |
| `lability_decay` | 0.1 | Per-step decay of φ back toward phi_min after lability |

**Phase-based eligibility**: Events can only become labile if born in a **previous phase** (`born_phase < current_phase`). Phases increment on External↔Silence transitions. This ensures memories currently being encoded cannot become labile during their own formation (only past memories from previous behavioral episodes can undergo reconsolidation).

**Mechanism**:
* If a permanent event's activation ≥ `lability_threshold`, its φ is boosted (graded by activation strength) and it becomes, as a consequence, labile
* While labile, φ decays back toward `phi_min` each step when not strongly retrieved
* When φ reaches `phi_min`, the lability window closes

**Interaction with learning**: For lability to affect learning, `novelty_modulated=True` is required. When enabled, the boosted φ allows consolidated events to learn during reactivation.

**Biological interpretation**: Reconsolidation theory proposes that retrieved memories enter a labile state requiring re-stabilization. The phase constraint that we added here ensures that this applies only to past memories, not memories being actively formed.

---

### 9. CS Pathway (Direct Thalamo-Amygdala Route)

A direct CS→Fear / CS→NoFear pathway operates independently of event memories, corresponding to the thalamo-amygdala route (LeDoux). Controlled by `cs_pathway_enabled=True`.

* The CS pathway has its own weights (`w_cs_fear`, `w_cs_no`), plasticity, and consolidation.
* **Frozen after consolidation** (`cs_phi_min=0`): During acquisition, the CS pathway learns `w_cs_fear` with full plasticity. After consolidation, CS plasticity drops to zero; the CS pathway never changes again.
* Biology: Thalamic fear synapses resist extinction. Sleep promotes consolidation, not lability.
* **Essential for robust SR_long**: Without the CS pathway, spontaneous recovery of fear is fragile (see ablation results below).

Both `w_cs_fear` and `w_cs_no` are capped at `w_cs_fear_max=1.0` (symmetric with event-level caps).

---

### 10. Weight Decay (Episodic Forgetting)

Consolidated event weights decay slowly during silence, modeling synaptic turnover over weeks:

```python
for ev in self.events:
    if ev.permanent:
        rate = w_decay_rate_us if has_US_neurons else w_decay_rate
        ev.w_fear *= (1 - rate)
        ev.w_no   *= (1 - rate)
```

* `w_decay_rate=0.003`: Per-step decay for consolidated non-US events.
* `w_decay_rate_us=0.0`: US-bearing (traumatic) memories don't decay.
* **This is the asymmetric lever for SR**: At short delay (5 steps), extinction weights retain ~98.5%. At long delay (1500 steps), they decay to ~1.1%, and the frozen CS fear dominates → spontaneous recovery.

---

### Silence, rehearsal, tags, and links

Silence periods let the model **rehearse** selected events and form links.

* At the start of each silence block, a **fresh silence core** is randomly sampled from the Silence pool. Each silence block gets its own unique core. This serves two purposes: (1) prevents silence steps from becoming too repetitive across blocks, and (2) ensures silence representations are distinct from "live" stimulus representations.
* A **rehearsal pool** of up to `rehearsal_pool_size` events is chosen using a preference hierarchy:

  1. **Tagged events** (primary): If any events have non-zero tags, select top-k by tag value
  2. **Recent events** (fallback): If no tags exist, select events with highest `last_active_step`
  3. **Empty pool** (edge case): If no events have been active, no rehearsal occurs
* On each silence step (up to `max_rehearsal_streak`), we cycle through the pool and optionally inject a **subset** of the target event's neurons into the cue. The subset size is `rehearsal_sample_frac × |event|`. This is meant to capture memory reconstruction vividness (how much of the original memory is brought back).
* **Sequential links** are formed between consecutive rehearsal targets.
* **Co-activation links** are formed within a step when activations exceed `coact_thresh`.

**Silence-only links**: In the current model, inter-event links form **only during offline rehearsal** (silence steps with active replay), never during external trials. Biology: inter-event linking maps to offline replay-based co-allocation processes, and extinction actively suppresses fear engram reactivation during trials. This dramatically improved robustness: beta works across {1-12}, n_ext=100 is safe, and link_alpha is safe across its entire range.

**Tags and what do they measure**

Tags are a scalar salience measure per event that supports rehearsal selection. They are **not** used directly in retrieval competition.

* Each step, tags decay: `tag[e] ← tag[e] * tag_decay`
* If an event's activation `a_e` exceeds `tag_update_thresh`, its tag increases by `tag_gain * a_e`
* Interpretation: a tag integrates **recent activation above threshold**, with exponential decay. This is a simple eligibility-like trace for prioritizing rehearsal.
* This is consistent with simple intuition: more active events during behavior get marked and are more likely to be rehearsed later.

---

### Handling the US and the **three No‑US options**

> **Option 2 is used in the current model.** Options 0 and 1 are historical explorations kept for reference.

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

**Biological rationale for US omission detection (Option 2)**:

1. **Top-down prediction**: When CS reactivates acquisition memories, a top-down signal (e.g., hippocampus to cortical areas) attempts to reconstruct the US representation
2. **Bottom-up mismatch**: Simultaneously, the current sensory input contains no US features - creating a prediction error
3. **Inhibitory rebound**: The mismatch between predicted US (top-down) and absent US (bottom-up) causes No-US neurons to rebound above baseline through release from inhibition
4. **No-US memory formation**: This rebound activates No-US marker features, creating explicit "CS without US" memories that now compete with the original "CS with US" memories

**Implementation details**:

* **Newborn exclusion**: Events allocated on the current step are excluded from expectation voting. This prevents newly created events from immediately affecting the US expectation that triggered their creation.
* **Neutral events**: Events containing neither US nor No-US features do not vote - they are neutral.
* **Expectation formula**: `expected_us = (us_vote - no_us_vote) > us_expect_margin` (strict inequality - ties favor "no expectation")

**Where δN is applied**

* By default, δN is applied on external steps (`noUS_on_external=True`)
* The code also supports applying δN during silence (`noUS_on_silence=True`, off by default)

**Amplitudes**

* `w_NoUS_to_N=2.0` in the paper config (class default is 0.65; `real_base_config()` overrides to 2.0)

---

### Dual-Metric Design: Overlap vs Coverage

The model uses **two distinct similarity metrics** for different purposes:

#### 1. OVERLAP (memory-centric), for RETRIEVAL / pattern completion
**Question**: "How much of this stored memory is activated by the cue?"

**Formula**: `overlap = |cue ∩ memory| / |memory|`

**Use**: `get_activations()` - determining which memories are retrieved

**Intuition**: Pattern completion naturally asks how much of a stored memory is being triggered.

#### 2. COVERAGE (cue-centric), for ALLOCATION / novelty detection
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

### Parameters

The canonical config function is `real_base_config(**overrides)` in `RAM_novelty_SR_newborn_schedule_real.py`. Main knobs organized by role:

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

* `rehearsal_sample_frac`: how much of a target event's child neurons is injected during silence rehearsal: this somewhat mimics vividness of retrieved memories
* `max_rehearsal_streak`: number of silence steps that may include rehearsal in a block
* `rehearsal_pool_size`: fixed at 3 in the class

**Links and tags**

* `link_alpha`, `link_gamma`: link growth and retrieval gain multiplier
* `coact_thresh`: minimum activation to consider co-activation
* `tag_gain`, `tag_decay`, `tag_update_thresh`: govern tag growth and decay (fixed throughout and not swiped in the paper)
* `renorm_after_link`: True by default; activations are renormalized after adding link bonuses

**Learning**

* `eta_ext`, `eta_imag`: learning rates for external vs silence
* `w_fear_max`, `w_no_max`: individual weight caps (default: 1.0)

**CS Pathway**

* `cs_pathway_enabled`: enable direct CS→outcome pathway (default: True)
* `cs_phi_min`: CS plasticity floor after consolidation (default: 0 = frozen)
* `w_cs_fear_max`: cap for CS pathway weights (default: 1.0, equal to event caps)

**Weight Decay**

* `w_decay_rate`: per-step decay for consolidated non-US events (default: 0.003)
* `w_decay_rate_us`: per-step decay for US-bearing events (default: 0.0 = no decay) but tested up to 0.003

**Outcomes**

* `b_F`, `b_N`: baselines for Fear and No‑Fear
* `g` (gamma): mutual inhibition
* `w_USF`: innate US drive to Fear

**Novelty modulation (graded virginity)**

* `novelty_modulated`: True by default: enables `φ` scaling of learning
* `phi_init`, `phi_min`: initialization and lower bound for plasticity
* `phi_decay_use`: use-dependent multiplicative decay per step scaled by activation
* `phi_recovery`: additive recovery per inactive step # Not really played with for this version
* `phi_recovery_act_thresh`: what counts as inactive for recovery  # Not really played with for this version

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

## Target Phenomena

The model is evaluated on 7 phenomena grouped into 5 tests (3 individual + SR experiment + Monfils-Schiller experiment). Each experiment passes only if both its short and long delay conditions pass.

**Core 5:**

| # | Phenomenon | Expected | Mechanism |
|---|-----------|----------|-----------|
| 0 | **Acquisition** | Fear | CS+US → E0 learns w_fear, CS pathway learns w_cs_fear |
| 1 | **Extinction** | NoFear | CS-only in ctx B → NoUS detection → new events learn w_no |
| 2 | **Renewal** | Fear | Back to ctx A → E0 full context match, frozen CS fear bias |
| 3 | **SR short** (5 steps) | NoFear | Extinction weights fresh (~98.5% remaining) |
| 4 | **SR long** (1500 steps) | Fear | Extinction weights decayed (~1.1%), CS fear dominates |

**Monfils-Schiller** (retrieval in ctx B, original Monfils 2009 protocol):

| # | Phenomenon | Expected | Mechanism |
|---|-----------|----------|-----------|
| 5 | **MF_short** (delay=10) | NoFear | Bridge event E1 survives; links mediate E2 (NoUS carrier) activation at renewal |
| 6 | **MF_long** (delay=50) | Fear | Bridge dies (age > virgin_reset_time=20); no link relay |

### Experimental Schedules (Realistic)

All schedules use overnight gaps (`overnight_gap=100` steps) between experimental phases.

| Schedule | Protocol | Function |
|----------|----------|----------|
| **Standard** | Acq(A) → Night1 → Ext(B) → Night2 → Renewal(A) | `build_schedule_standard_real()` |
| **SR** | Standard + long silence delay before test | `build_schedule_sr_real(sr_delay=...)` |
| **Monfils-Schiller** | Acq(A) → Night → Retrieval(**B**) → delay → Ext(B) → Night → Renewal(A) | `build_schedule_original_monfils_real(delay_steps=...)` |

### Spontaneous Recovery

SR emerges naturally from weight decay; no special rule needed.

* **SR short** (delay=5 steps): Extinction weights retain `(1-0.003)^5 ≈ 98.5%` → full strength → NoFear wins over frozen CS fear.
* **SR long** (delay=1500 steps): Extinction weights retain `(1-0.003)^1500 ≈ 1.1%` → nearly zero → CS fear dominates → Fear.

### Monfils-Schiller Effect (Retrieval in Context B)

The original Monfils 2009 protocol: retrieval in context B.

* **Event roles**: E1 (born at retrieval trial 1) is a **neutral bridge** with no NoUS features and a mild fear bias. E2 (born at retrieval trial 2) is the **NoUS carrier**, born with NoUS features, learns w_no=1.0.
* **Short delay** (10 steps < `virgin_reset_time=20`): E1 survives → links form between E1↔E2 during offline rehearsal → at renewal in ctx A, E1 relays activation to E2, whose NoUS markers trigger the NoUS bump → NoFear.
* **Long delay** (50 steps > `virgin_reset_time=20`): E1 garbage-collected → no link relay → Fear.
* **Links are essential**: Without links (`link_alpha=0`), E2 has negligible activation at renewal → no Monfils-Schiller effect. The protocol is inherently fragile, a prediction consistent with the mixed replication record in the literature.
* **Binary threshold at la~0.275**: Below this, E2's linked activation is insufficient; above, the NoUS bump fires. At `link_alpha=0.30`, all 7/7 phenomena pass (5/5 grouped).


---

## Default paper Config

```python

cfg = real_base_config(
    beta=1, link_alpha=0.30,
    k_time=40, w_time=0.3,
    tau_merge=0.80,
    b_N=0.20, g=1.0,
    w_decay_rate=0.003, w_decay_rate_us=0.0,
    cs_pathway_enabled=True,
    cs_phi_min=0,
    w_cs_fear_max=1.0, w_fear_max=1.0, w_no_max=1.0,
)
# Eval: n_ext=50, sr_long_delay=1500, consolidation_silence=100
```

---

## Inspecting model state

* `model.events_df()` gives a table of events with `w_fear`, `w_no`, `phi`, `cons_budget`, `permanent`, `labile`, `lability_step`, `born_phase`, and recency metrics.
* `model.logs` (list of dicts) records per-step diagnostics including:

  * overlaps, activations before and after links, link bonuses
  * winner id and overlap, rehearsal target, pool, and index
  * inputs to outcomes, settled `F`, `N`, and the chosen outcome
  * current tags, top events, count of events, allocation decisions
  * `us_vote`, `no_us_vote`, expected US, No‑US bump, and rebound state
  * plasticity `phi`, `cons_budget`, `permanent` flags, and which events consolidated or were removed at that step
  * lability state: `labile`, `lability_step` (when `lability_enabled=True`)
  * phase tracking: `current_phase`, `born_phase` (for phase-based lability eligibility)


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
EF, EN = compute_event_drives(acts)         # Σ a_e * w_fear[e], Σ a_e * w_no[e]
cs_F, cs_N = cs_pathway_drives()             # direct CS→Fear, CS→NoFear (frozen after consolidation)
F, N = settle_outcomes(EF + cs_F, EN + cs_N, us_present, delta_N)

# 5) Learning with graded virginity
hebbian_update(acts, outcome=("Fear" if F > N else "No-Fear"), eta)
cs_pathway_learn(outcome, phi_cs)            # CS pathway learning (phi_cs=0 after consolidation → no update)

# 6) Plasticity update and consolidation/reset
update_phi(acts)
consolidate_and_maybe_remove_old_events()

# 7) Weight decay during silence
if is_silence:
    decay_consolidated_weights(w_decay_rate, w_decay_rate_us)

# 8) Tags and links (links form only during silence)
update_tags(acts)
if is_silence:
    form_links_from_coactivity(acts)
    maybe_form_sequential_link_in_silence()

# 9) Logging
```

