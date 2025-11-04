# Reuse-and-Append Memory (RAM): A mechanistic interpretation of Latent Cause theory

## Core Principles from the Paper

The RAM principle posits that:
1. **Neural Reuse**: Familiar features activate existing (low-plasticity) neurons
2. **Novel Recruitment**: Novel aspects recruit more virgin (high-plasticity) neurons in a graded continuous fashion
3. **Episodic Uniqueness**: Time cells and context ensure each experience is unique: We never swim in the same river twie
4. **Sparse Binding**: Events form through conjunctive binding of co-active features
5. **Pattern Completion**: Partial cues trigger retrieval of most related past event memories 

---

## Current (simplified) implementation

### 1. Feature-Level Representation

**Paper**: Features are learned representations that emerge from experience  
**Implementation**: Features are **pre-allocated random sparse sets**

```python
n_cs=16,  k_cs=2,
n_ctx=64, k_ctx=16,
n_time=80, k_time=8, time_sigma=6.0,
n_us=12,  k_us=2,
```

Which gives:
```python
# Each feature type occupies a disjoint index space:
CS neurons:      indices [0, 16)        → k_cs=2 active
Context neurons: indices [16, 80)       → k_ctx=16 active  
Time neurons:    indices [80, 160)      → k_time=8 active
US neurons:      indices [160, 172)     → k_us=2 active
```


This simplification allows to isolate core RAM dynamics (reuse, recruitment, binding) without implementing a full feature learning system (very difficult to tune). 
Random sparse allocation captures the essential property: each feature dimension contributes distinct neurons to event representations. Each events gets "votes" from its upstream features that get active.

We introduce `ctx_overlap ∈ [0,1]` to control similarity between contexts A and B:
- `ctx_overlap=0.0` → completely disjoint contexts (maximal renewal)
- `ctx_overlap=0.3` → 30% shared neurons (moderate renewal)  
- `ctx_overlap=1.0` → identical contexts (no renewal)

---

### 2. Event-Level Representations 

**Paper**:
```
E_t = f_sparse(x_t, r_t, c_t, τ_t)
```

**Implementation**:
```python
def make_cue(self, cs, ctx_label, t_scalar, us_present):
    cue = set()
    if cs: cue |= self.CS_tone              # CS features
    cue |= (self.CtxA if ctx_label=="A"     # Context features
            else self.CtxB)
    cue |= self.TB.get(t_scalar)            # Time features (Gaussian basis)
    if us_present: cue |= self.US_shock     # US features
    return cue
```

Each experience creates a **unique sparse pattern** because:
- Different time points → different time cell activations
- Different contexts → different context neurons
- Even identical CS+US+Context differs at t₁ vs t₂ due to time cells

"Never swim in the same river twice": This is enforced architecturally—no two trials produce identical neural patterns.

**Note However: as a simplification for now; consecutive trials get exactly the same "time cells", the decay happens between different experiments at this stage.**

---

### 3. Retrieval Dynamics (Extended)

**Paper Equation**:
```
P(activate E_k | cue) ∝ exp(β · overlap(cue, E_k))
```

**Implementation**: Two normalization modes

#### Softmax (like the paper):
```python
P(E_k | cue) = exp(β · overlap_k) / Σⱼ exp(β · overlap_j)
```
Gives sharp winner-takes-all when β is large, and all events compete globally

#### Divisive Normalization (exploratory):
```python  
P(E_k | cue) = overlap_k / (σ + Σⱼ overlap_j)
```
- Softer competition, perhaps more biological


---

### 4. Event-Outcome Associations

**Paper**: Hebbian learning between events and outcomes  
**Implementation**: 

```python
# All events contribute proportionally to their activation
EF = Σ P(E_k | cue) · w_fear[E_k]
EN = Σ P(E_k | cue) · w_no[E_k]
```

**Critical Design Choice BUT MIGHT CHANGE LATER**: We do **not** connect features directly to outcomes. Only Event neurons connect to outcome ensembles. This enforces the paper's architecture where memories are discrete event representations, not distributed feature-outcome associations. And hence, one alternative that is not implemented and that might change behavior: Direct CS→Fear connections that could bypass (or strengthen?) event-level competition.

It would be interesting to see if direct feature connection (without explicit events) can implement the same dynamics?

---

### 5. Outcome Competition: Fear and No fear mutually exclusive 

Mutual exclusivity of Fear/No-Fear seems to be a reasonable assumption. after a search, i found that Wilson-Cowan Dynamics can create such opponent dynamics (?)

Now :
```python
# Iterative settling (6 iterations):
F ← max(0, I_F + EF - γ·N)
N ← max(0, I_N + EN - γ·F)
```

Where:
- `I_F = b_F + w_USF·(US present)`  ; intrinsic activity + direct US drive ((innate if present)
- `I_N = b_N` ; intrinsic No-Fear baseline  
- `γ = 0.8` ; mutual inhibition strength

---

### 6. Learning Rules (Learning is activity dependent: event neurons learn proportional to their activities)

**Paper**: More "virgin" neurons have higher plasticity φ(E_i), while more mature neurons have lower plasticity  
**Implementation**: Currently not implemented in a graded manner (we should) but is rather activity dependent (which should give the same effect). For now, learning is activity-dependent. Since the most "recent" learner event is the winner, it learns more than the other events.

```python
learner = self.allocate_if_new(cue, born_idx=t_idx)  # Get/create event
self.hebb_update(learner, actual)                     # Update only this event
```

**NB**: Old events **never** get updated in practice because:
1. `allocate_if_new()` only returns an existing event if `ev.neurons == cue` (exact match)
2. Time cells ensure every trial has different temporal features
3. Therefore, every trial creates a **new** event and learns on that new event only
4. Old events remain frozen with their original associations


This implements the "always append" principle (perhaps too literally): New experiences → new events → learning happens on virgin neurons (that's why at this; no explicit φ(E_i) needed because the architecture prevents old event updates)

---

### 7. Always-Append Architecture

```python
def allocate_if_new(self, cue, born_idx):
    for ev in self.events:
        if ev.neurons == cue:  # Exact match
            return ev
    # Otherwise, create new event
    new_ev = Event(next_eid, set(cue), born_idx)
    self.events.append(new_ev)
    return new_ev
```

Exact pattern match → reuse existing event, and any difference (even one neuron) → create new event  

---

## Classical Phenomena Emerge?

### Extinction (Context B)
- **Mechanism**: New event E_ext binds CS+CtxB+t=10 → No-Fear
- **No overwrite**: Original E_acq (CS+CtxA+t=1 → Fear) remains intact
- **Result**: Two competing memories coexist

### Renewal (Return to Context A)  
- **Mechanism**: CS+CtxA cue has higher overlap with E_acq than E_ext
- **Winner**: E_acq dominates retrieval → Fear returns
- **Quantitative**: With `ctx_overlap=0.3`, context provides ~30% discriminative power

###  ⚠️ Spontaneous Recovery  (Not Yet Implemented)
NEXT 
Need to change the retrieval function to favour old when time is dijoint.
No mechanism that preferentially favors older/consolidated memories over recent ones

### ⚠️ Reinstatement (Not Yet Implemented)
Presenting the US alone should reactivate "shock events" that bias the network toward the original CS→shock memory, but our current implementation treats all events equally during retrieval (pure overlap-based competition) 
No mechanism that preferentially favors older/consolidated memories over recent ones

### ⚠️ MS (Not Yet Implemented)
Same, needs bridge neurons and reherasal during "silence"

---

## Parameters

- `norm_mode`: "softmax" (faithful) or "divisive" (exploratory)
- `ctx_overlap`: Controls A-B context similarity (0=disjoint, 1=identical)
- `beta`: Softmax temperature (higher = sharper winner-takes-all)
- `eta`: Learning rate (constant in current version)
- `g`: Mutual inhibition strength (Fear vs No-Fear)

