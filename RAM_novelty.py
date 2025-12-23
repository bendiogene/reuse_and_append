import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from dataclasses import dataclass
from typing import Set, List, Dict, Optional, Tuple
from plot_helper import *

np.random.seed(101)

# ---------------- Utilities ----------------

def softmax(xs, beta=6.0):
    xs = np.array(xs, dtype=float)
    if xs.size == 0:
        return []
    z = np.exp(beta * (xs - np.max(xs)))
    return (z / (np.sum(z) + 1e-12)).tolist()

def divisive_norm(xs, sigma=0.1):
    r = np.maximum(0.0, np.array(xs, dtype=float))
    denom = sigma + np.sum(r)
    return (r / (denom + 1e-12)).tolist()

# ---------------- Global time "tape" ----------------

class TimeTape:
    """
    Simplified global, large non-wrapping time tape. At step t, active time cells are
    { start_idx + t, ..., start_idx + t + k_time - 1 }.

    NOTE: n_time must be large enough for the planned experiment length (wrapping is not supported)
    """
    def __init__(self, start_idx: int, n_time: int = 100000, k_time: int = 16):
        self.start_idx = start_idx
        self.n_time = n_time
        self.k_time = k_time
        self.max_t = n_time - k_time

    def get(self, global_step: int) -> Set[int]:
        if global_step > self.max_t:
            raise ValueError(
                f"[TimeTape] global_step={global_step} exceeds capacity "
                f"(max_t={self.max_t}). Increase n_time or reduce steps."
            )
        base = self.start_idx + global_step
        return set(range(base, base + self.k_time))

# ---------------- Core structures ----------------

@dataclass
class Event:
    id: int
    neurons: Set[int]
    born: int
    born_phase: int = 0  # Which behavioral phase was this event created in?
    w_fear: float = 0.0
    w_no: float = 0.0
    win_count: int = 0
    last_active_step: int = -1  # for recency

    # NEW: plasticity & consolidation bookkeeping
    phi: float = 1.0                  # [0, 1], higher = more plastic
    cons_budget: float = 0.0          # accumulated |eta * a * phi|
    permanent: bool = False           # True once consolidated (never reset)

    # Lability (reconsolidation) state
    labile: bool = False              # True if currently in labile state
    lability_step: int = -1           # Step when lability was last triggered

@dataclass
class StepSpec:
    role: str            # "External" or "Silence"
    tag: str
    cs: bool = False
    ctx_label: str = "A"
    us_present: bool = False

class RAM_Hebb_V16_Tape:
    def __init__(self,
                # Feature spaces
                n_cs=16,  k_cs=2,
                n_ctx=64, k_ctx=16,
                n_time=100000, k_time=8,
                n_sil=16,  k_sil=4,
                n_us=24,   k_us=6,
                ctx_overlap=0.30,

                # Retrieval normalization
                norm_mode="softmax", beta=5.0, div_sigma=0.3,

                # Links & tags
                link_alpha=0.08, link_gamma=1.0, coact_thresh=0.12,
                tag_gain=0.8, tag_decay=0.9,
                tag_update_thresh=0.05,

                # Learning
                eta_ext=0.3, eta_imag=0.08, wmax=2.5,
                w_fear_max=3.0, w_no_max=3.0,  # individual weight caps (high default to preserve existing behavior)

                # Outcomes
                b_F=0.15, b_N=0.25, g=0.8, w_USF=2.5,
                mutual_inhibition=True,  # If False, skip Wilson-Cowan iterations (raw scores)

                # Allocation
                tau_merge=0.80,               # reuse if max coverage >= tau_merge (cue-centric novelty threshold)
                allocate_on_silence=True,     # still unified

                # Rehearsal (simple)
                rehearsal_sample_frac=0.25,
                max_rehearsal_streak=10,

                #  overlap modes & weights
                overlap_mode="simple",        # "simple" | "weighted" | "content_only" | "twostage"
                w_cs=2.0, w_ctx=1.5, w_time=0.3, w_us=2.0,  # used if overlap_mode="weighted"
                temporal_weight=0.05,         # used if overlap_mode="twostage"

                # Misc
                renorm_after_link=True,
                verbose=False,

                #  No‑US toggles and params
                noUS_features=False,                   # master toggle for explicit No‑US feature channel
                n_nous=24, k_nous=6,                   # size and sparsity for the No‑US channel
                noUS_in_overlap_weight=3.5,            # weight for No‑US in weighted overlap
                noUS_drive_to_NoFear=False,            # add δN when No‑US is detected
                w_NoUS_to_N=0.65,                      # magnitude of δN
                noUS_on_external=True,                 # apply No‑US mechanisms on external steps
                noUS_on_silence=False,                 # apply No‑US δN during silence based on internal retrieval
                us_expect_margin=0.0,                  # >0 requires US vote to exceed No‑US vote by this margin

                # --- NEW: Novelty modulation (φ) ---
                novelty_modulated=False,
                phi_init=1.0, phi_min=0.05,
                phi_decay_use=0.03,           # multiplicative decay per step scaled by activation
                phi_recovery=0.01,            # additive recovery per step when inactive
                phi_recovery_act_thresh=1e-6, # ≤ this => considered inactive

                # --- NEW: Consolidate & reset ---
                consolidate_and_reset=False,
                min_consolidation_budget=1.0, # sum of weight changes until considered consolidated
                virgin_reset_time=20,         # after 20 steps without being consolidated; reset.

                # --- NEW: Retrieval-induced lability (reconsolidation) ---
                lability_enabled=False,       # Master toggle for retrieval-induced lability
                lability_threshold=0.15,      # Min activation to trigger lability
                lability_strength=0.5,        # How much phi is restored (0-1 scale)
                lability_decay=0.1            # Per-step decay back to phi_min
                ):

        #  store No‑US config early
        self.nous_features = bool(noUS_features)
        self.w_nous = float(noUS_in_overlap_weight)
        self.noUS_drive_to_NoFear = bool(noUS_drive_to_NoFear)
        self.w_NoUS_to_N = float(w_NoUS_to_N)
        self.noUS_on_external = bool(noUS_on_external)
        self.noUS_on_silence = bool(noUS_on_silence)
        self.us_expect_margin = float(us_expect_margin)

        # Layout / index ranges
        self.idx_cs_start   = 0
        self.idx_ctx_start  = self.idx_cs_start + n_cs
        self.idx_time_start = self.idx_ctx_start + n_ctx
        self.idx_sil_start  = self.idx_time_start + n_time
        self.idx_us_start   = self.idx_sil_start + n_sil
        self.n_total        = n_cs + n_ctx + n_time + n_sil + n_us

        #  optional No‑US slice extends the layout
        self.idx_nous_start = self.idx_us_start + n_us
        self.n_nous = n_nous
        if self.nous_features:
            self.n_total = self.n_total + n_nous

        # Pools
        self.cs_pool   = set(range(self.idx_cs_start,   self.idx_cs_start   + n_cs))
        self.ctx_pool  = set(range(self.idx_ctx_start,  self.idx_ctx_start  + n_ctx))
        self.time_pool = set(range(self.idx_time_start, self.idx_time_start + n_time))
        self.sil_pool  = set(range(self.idx_sil_start,  self.idx_sil_start  + n_sil))
        self.us_pool   = set(range(self.idx_us_start,   self.idx_us_start   + n_us))
        #  No‑US pool
        self.nous_pool = set(range(self.idx_nous_start, self.idx_nous_start + (n_nous if self.nous_features else 0)))

        # CS exemplar
        self.k_cs = k_cs
        self.CS_tone = set(np.random.choice(list(self.cs_pool), k_cs, replace=False).tolist())

        # Contexts with controlled overlap
        self.k_ctx = k_ctx
        ctx_space = list(self.ctx_pool)
        A = set(np.random.choice(ctx_space, k_ctx, replace=False).tolist())
        shared = int(round(ctx_overlap * k_ctx)); shared = min(shared, len(A))
        B_shared = set(np.random.choice(list(A), shared, replace=False).tolist()) if shared > 0 else set()
        rest = [i for i in ctx_space if i not in A]
        need = k_ctx - shared
        B_new = set(np.random.choice(rest, need, replace=False).tolist()) if need > 0 else set()
        self.CtxA = A; self.CtxB = B_shared | B_new

        # US exemplar
        self.k_us = k_us
        self.US_shock = set(np.random.choice(list(self.us_pool), k_us, replace=False).tolist())

        #  No‑US exemplar (a fixed sparse marker like US_shock)
        self.k_nous = k_nous
        self.NoUS_marker = set()
        if self.nous_features and len(self.nous_pool) > 0 and self.k_nous > 0:
            self.NoUS_marker = set(np.random.choice(list(self.nous_pool), self.k_nous, replace=False).tolist())

        # Silence features
        self.k_sil = k_sil

        # Time tape
        self.k_time = k_time
        self.Tape = TimeTape(start_idx=self.idx_time_start, n_time=n_time, k_time=k_time)

        # Retrieval normalization
        self.norm_mode = norm_mode; self.beta = beta; self.div_sigma = div_sigma

        # Links & tags
        self.links: Dict[int, Dict[int, float]] = {}
        self.link_alpha = link_alpha; self.link_gamma = link_gamma; self.coact_thresh = coact_thresh
        self.tags: Dict[int, float] = {}
        self.tag_gain = tag_gain; self.tag_decay = tag_decay
        self.tag_update_thresh = tag_update_thresh

        # Learning / outcome
        self.eta_ext = eta_ext; self.eta_imag = eta_imag; self.wmax = wmax
        self.w_fear_max = w_fear_max; self.w_no_max = w_no_max
        self.b_F = b_F; self.b_N = b_N; self.g = g; self.w_USF = w_USF
        self.mutual_inhibition = bool(mutual_inhibition)

        # Allocation
        self.tau_merge = tau_merge
        self.allocate_on_silence = allocate_on_silence

        # Rehearsal (pool-based sequential)
        self.rehearsal_sample_frac = rehearsal_sample_frac
        self.max_rehearsal_streak = max_rehearsal_streak
        self.rehearsal_pool_size = 3  # Number of events to include in rehearsal pool
        self.rehearsal_pool: List[int] = []  # Event IDs to rehearse
        self.rehearsal_pool_index: int = 0  # Current position in pool

        # Overlap mode params
        self.overlap_mode = overlap_mode
        self.w_cs = w_cs; self.w_ctx = w_ctx; self.w_time = w_time; self.w_us = w_us
        self.temporal_weight = temporal_weight

        # Misc
        self.renorm_after_link = renorm_after_link; self.verbose = verbose

        # State
        self.events: List[Event] = []; self.next_eid = 0
        self.logs: List[Dict] = []
        self.global_step: int = 0
        self.current_phase: int = 0  # Tracks current behavioral phase (increments on silence transitions)
        self.previous_rehearsal_id: Optional[int] = None  # For sequential co-activation

        #  state for sustained conditional No‑US bump & expectation tracking
        self.nous_bump_armed: bool = False  # Should we apply No-US bump at THIS step?
        self.last_us_vote: float = 0.0
        self.last_no_us_vote: float = 0.0
        self.last_expected_us: bool = False

        # --- NEW: Novelty & plasticity config ---
        self.novelty_modulated = bool(novelty_modulated)
        self.phi_init = float(phi_init)
        self.phi_min = float(phi_min)
        self.phi_decay_use = float(phi_decay_use)
        self.phi_recovery = float(phi_recovery)
        self.phi_recovery_act_thresh = float(phi_recovery_act_thresh)

        # --- NEW: Consolidation & reset config ---
        self.consolidate_and_reset = bool(consolidate_and_reset)
        self.min_consolidation_budget = float(min_consolidation_budget)
        self.virgin_reset_time = int(virgin_reset_time)

        # --- NEW: Lability (reconsolidation) config ---
        self.lability_enabled = bool(lability_enabled)
        self.lability_threshold = float(lability_threshold)
        self.lability_strength = float(lability_strength)
        self.lability_decay = float(lability_decay)

    # ---------------- Cue builders ----------------

    def time_cells(self, step_index: int) -> Set[int]:
        return self.Tape.get(step_index)

    def context_features(self, ctx_label: str) -> Set[int]:
        return self.CtxA if ctx_label == "A" else self.CtxB

    def make_external_cue(self, cs: bool, ctx_label: str, us_present: bool, step_index: int) -> Set[int]:
        cue = set()
        if cs: cue |= self.CS_tone
        cue |= self.context_features(ctx_label)
        cue |= self.time_cells(step_index)
        if us_present: cue |= self.US_shock

        #  No-US feature injection:
        #  If armed from previous step (US was expected but absent), inject No-US marker neurons
        #  This creates a new memory type: "CS in this context WITHOUT the expected US"
        if self.nous_features and self.noUS_on_external and (not us_present):
            if self.nous_bump_armed:
                cue |= self.NoUS_marker
        return cue

    def make_silence_cue(self,
                        step_index: int,
                        silence_core: Set[int],
                        rehearsal_target: Optional[Event],
                        allow_rehearsal: bool) -> Set[int]:
        cue = set(silence_core)  # constant across the silence episode
        cue |= self.time_cells(step_index)
        if allow_rehearsal and (rehearsal_target is not None) and len(rehearsal_target.neurons) > 0:
            s = max(1, int(self.rehearsal_sample_frac * len(rehearsal_target.neurons)))
            s = min(s, len(rehearsal_target.neurons))
            cue |= set(np.random.choice(list(rehearsal_target.neurons), s, replace=False).tolist())
        return cue

    # ---------------- Overlap & retrieval ----------------
    #
    # DUAL-METRIC DESIGN:
    #
    # 1. OVERLAP (memory-centric) - for RETRIEVAL / pattern completion
    #    Question: "How much of this stored memory is activated by the cue?"
    #    Formula: |cue ∩ memory| / |memory|
    #    Use: get_activations() - determining which memories are retrieved
    #
    # 2. COVERAGE (cue-centric) - for ALLOCATION / novelty detection
    #    Question: "How much of this new experience is explained by existing memories?"
    #    Formula: |cue ∩ memory| / |cue|
    #    Use: allocate_or_reuse() - deciding whether experience is novel enough for new memory
    # Both metrics respect overlap_mode (simple/weighted/content_only/twostage) for consistency.

    def _overlap_simple(self, cue: Set[int], ev: Event) -> float:
        if len(ev.neurons) == 0: return 1.0
        return len(cue & ev.neurons) / (len(ev.neurons) + 1e-12)

    def _overlap_weighted(self, cue: Set[int], ev: Event) -> float:
        # weighted counts over disjoint pools
        cue_cs  = cue & self.cs_pool
        cue_ctx = cue & self.ctx_pool
        cue_time= cue & self.time_pool
        cue_us  = cue & self.us_pool
        #  No‑US split
        cue_nous = cue & self.nous_pool if self.nous_features else set()

        ev_cs   = ev.neurons & self.cs_pool
        ev_ctx  = ev.neurons & self.ctx_pool
        ev_time = ev.neurons & self.time_pool
        ev_us   = ev.neurons & self.us_pool
        #  No‑US split
        ev_nous = (ev.neurons & self.nous_pool) if self.nous_features else set()

        score = (self.w_cs  * len(cue_cs  & ev_cs)  +
                self.w_ctx * len(cue_ctx & ev_ctx) +
                self.w_time* len(cue_time& ev_time)+
                self.w_us  * len(cue_us  & ev_us) +
                (self.w_nous * len(cue_nous & ev_nous) if self.nous_features else 0.0))

        max_score = (self.w_cs  * len(ev_cs)  +
                    self.w_ctx * len(ev_ctx) +
                    self.w_time* len(ev_time)+
                    self.w_us  * len(ev_us)  +
                    (self.w_nous * len(ev_nous) if self.nous_features else 0.0))

        return score / (max_score + 1e-12)

    def _overlap_content_only(self, cue: Set[int], ev: Event) -> float:
        cue_content = (cue & self.cs_pool) | (cue & self.ctx_pool) | (cue & self.us_pool) | (cue & self.sil_pool)
        ev_content  = (ev.neurons & self.cs_pool) | (ev.neurons & self.ctx_pool) | (ev.neurons & self.us_pool) | (ev.neurons & self.sil_pool)
        #  include No‑US in "content"
        if self.nous_features:
            cue_content |= (cue & self.nous_pool)
            ev_content  |= (ev.neurons & self.nous_pool)
        if len(ev_content) == 0: return 0.0
        return len(cue_content & ev_content) / (len(ev_content) + 1e-12)

    def _overlap_twostage(self, cue: Set[int], ev: Event) -> float:
        # Stage 1: weighted content similarity (memory-centric)
        cue_cs  = cue & self.cs_pool
        cue_ctx = cue & self.ctx_pool
        cue_us  = cue & self.us_pool
        cue_nous = cue & self.nous_pool if self.nous_features else set()

        ev_cs   = ev.neurons & self.cs_pool
        ev_ctx  = ev.neurons & self.ctx_pool
        ev_us   = ev.neurons & self.us_pool
        ev_nous = (ev.neurons & self.nous_pool) if self.nous_features else set()

        # Weighted intersection score
        content_score = (self.w_cs  * len(cue_cs  & ev_cs)  +
                        self.w_ctx * len(cue_ctx & ev_ctx) +
                        self.w_us  * len(cue_us  & ev_us) +
                        (self.w_nous * len(cue_nous & ev_nous) if self.nous_features else 0.0))

        # Memory-centric denominator (max score if cue fully covers event's content)
        max_content_score = (self.w_cs  * len(ev_cs)  +
                            self.w_ctx * len(ev_ctx) +
                            self.w_us  * len(ev_us)  +
                            (self.w_nous * len(ev_nous) if self.nous_features else 0.0))

        content_sim = content_score / (max_content_score + 1e-12) if max_content_score > 0 else 0.0

        # Stage 2: temporal modulation
        ev_time = ev.neurons & self.time_pool
        if len(ev_time) == 0:
            return content_sim
        cue_time = cue & self.time_pool
        time_sim = len(cue_time & ev_time) / (len(ev_time) + 1e-12)
        return content_sim * (1 - self.temporal_weight + self.temporal_weight * time_sim)

    def overlap(self, cue: Set[int], ev: Event) -> float:
        if self.overlap_mode == "simple":
            return self._overlap_simple(cue, ev)
        elif self.overlap_mode == "weighted":
            return self._overlap_weighted(cue, ev)
        elif self.overlap_mode == "content_only":
            return self._overlap_content_only(cue, ev)
        elif self.overlap_mode == "twostage":
            return self._overlap_twostage(cue, ev)
        else:
            raise ValueError(f"Unknown overlap_mode: {self.overlap_mode}")

    # ---------------- Coverage (cue-centric) for allocation ----------------

    def _coverage_simple(self, cue: Set[int], ev: Event) -> float:
        """Cue-centric coverage: |cue ∩ memory| / |cue|"""
        if len(cue) == 0: return 1.0
        return len(cue & ev.neurons) / (len(cue) + 1e-12)

    def _coverage_weighted(self, cue: Set[int], ev: Event) -> float:
        """Weighted coverage: how much of the cue's weighted feature mass is explained?"""
        # Split features by type
        cue_cs  = cue & self.cs_pool
        cue_ctx = cue & self.ctx_pool
        cue_time= cue & self.time_pool
        cue_us  = cue & self.us_pool
        cue_nous = cue & self.nous_pool if self.nous_features else set()

        ev_cs   = ev.neurons & self.cs_pool
        ev_ctx  = ev.neurons & self.ctx_pool
        ev_time = ev.neurons & self.time_pool
        ev_us   = ev.neurons & self.us_pool
        ev_nous = (ev.neurons & self.nous_pool) if self.nous_features else set()

        # Intersection score (same as overlap)
        score = (self.w_cs  * len(cue_cs  & ev_cs)  +
                self.w_ctx * len(cue_ctx & ev_ctx) +
                self.w_time* len(cue_time& ev_time)+
                self.w_us  * len(cue_us  & ev_us) +
                (self.w_nous * len(cue_nous & ev_nous) if self.nous_features else 0.0))

        # Cue's total weighted size (NEW: denominator is cue, not memory)
        cue_score = (self.w_cs  * len(cue_cs)  +
                    self.w_ctx * len(cue_ctx) +
                    self.w_time* len(cue_time)+
                    self.w_us  * len(cue_us)  +
                    (self.w_nous * len(cue_nous) if self.nous_features else 0.0))

        return score / (cue_score + 1e-12)

    def _coverage_content_only(self, cue: Set[int], ev: Event) -> float:
        """Coverage ignoring temporal features"""
        cue_content = (cue & self.cs_pool) | (cue & self.ctx_pool) | (cue & self.us_pool) | (cue & self.sil_pool)
        ev_content  = (ev.neurons & self.cs_pool) | (ev.neurons & self.ctx_pool) | (ev.neurons & self.us_pool) | (ev.neurons & self.sil_pool)
        if self.nous_features:
            cue_content |= (cue & self.nous_pool)
            ev_content  |= (ev.neurons & self.nous_pool)
        if len(cue_content) == 0: return 1.0
        return len(cue_content & ev_content) / (len(cue_content) + 1e-12)

    def _coverage_twostage(self, cue: Set[int], ev: Event) -> float:
        """Two-stage coverage: weighted content coverage (cue-centric) modulated by temporal similarity"""
        # Stage 1: weighted content coverage (cue-centric)
        cue_cs  = cue & self.cs_pool
        cue_ctx = cue & self.ctx_pool
        cue_us  = cue & self.us_pool
        cue_nous = cue & self.nous_pool if self.nous_features else set()

        ev_cs   = ev.neurons & self.cs_pool
        ev_ctx  = ev.neurons & self.ctx_pool
        ev_us   = ev.neurons & self.us_pool
        ev_nous = (ev.neurons & self.nous_pool) if self.nous_features else set()

        # Weighted intersection score
        content_score = (self.w_cs  * len(cue_cs  & ev_cs)  +
                        self.w_ctx * len(cue_ctx & ev_ctx) +
                        self.w_us  * len(cue_us  & ev_us) +
                        (self.w_nous * len(cue_nous & ev_nous) if self.nous_features else 0.0))

        # Cue-centric denominator (how much of the CUE's content is explained?)
        cue_content_score = (self.w_cs  * len(cue_cs)  +
                            self.w_ctx * len(cue_ctx) +
                            self.w_us  * len(cue_us)  +
                            (self.w_nous * len(cue_nous) if self.nous_features else 0.0))

        content_cov = content_score / (cue_content_score + 1e-12) if cue_content_score > 0 else 1.0

        # Stage 2: temporal modulation (memory-centric is OK for temporal match)
        ev_time = ev.neurons & self.time_pool
        if len(ev_time) == 0:
            return content_cov
        cue_time = cue & self.time_pool
        time_sim = len(cue_time & ev_time) / (len(ev_time) + 1e-12)
        return content_cov * (1 - self.temporal_weight + self.temporal_weight * time_sim)

    def coverage(self, cue: Set[int], ev: Event) -> float:
        """
        Cue-centric coverage for novelty detection: "How much of THIS CUE is explained?"
        Used for allocation decisions. Separate from overlap() which is memory-centric for retrieval.
        """
        if self.overlap_mode == "simple":
            return self._coverage_simple(cue, ev)
        elif self.overlap_mode == "weighted":
            return self._coverage_weighted(cue, ev)
        elif self.overlap_mode == "content_only":
            return self._coverage_content_only(cue, ev)
        elif self.overlap_mode == "twostage":
            return self._coverage_twostage(cue, ev)
        else:
            raise ValueError(f"Unknown overlap_mode: {self.overlap_mode}")

    def get_activations(self, cue: Set[int]) -> Tuple[Dict[int, float], List[float], Optional[int], Optional[float]]:
        if len(self.events) == 0:
            return {}, [], None, None
        overlaps = [self.overlap(cue, ev) for ev in self.events]
        if self.norm_mode == "softmax":
            acts = softmax(overlaps, beta=self.beta)
        else:
            acts = divisive_norm(overlaps, sigma=self.div_sigma)
        best_idx = int(np.argmax(overlaps))
        winner_id = self.events[best_idx].id
        return ({self.events[i].id: acts[i] for i in range(len(self.events))},
                overlaps, winner_id, overlaps[best_idx])

    def augment_with_links(self, act_dict: Dict[int, float]):
        if len(act_dict) == 0 or len(self.links) == 0:
            return dict(act_dict), {}
        bonus = {eid: 0.0 for eid in act_dict}
        for i, ai in act_dict.items():
            for j, lij in self.links.get(i, {}).items():
                if j in bonus:
                    bonus[j] += ai * lij * self.link_gamma
        act2 = {eid: act_dict.get(eid, 0.0) + bonus.get(eid, 0.0) for eid in bonus}
        if self.renorm_after_link:
            s = sum(act2.values()) + 1e-12
            act2 = {k: v / s for k, v in act2.items()}
        return act2, bonus

    # ---------------- Allocation ----------------

    def allocate_or_reuse(self, cue: Set[int], born_idx: int) -> Tuple[Event, bool, float]:
        """
        Novelty-based allocation using cue-centric coverage.

        Coverage asks: "How much of THIS CUE is explained by existing memories?"
        - High coverage (≥ tau_merge): Cue is well-explained → REUSE existing memory
        - Low coverage (< tau_merge): Cue contains novel features → ALLOCATE new memory

        This is separate from retrieval, which uses memory-centric overlap in get_activations().

        Returns (event, allocated, best_coverage_score)
        """
        if len(self.events) == 0:
            new_ev = Event(self.next_eid, set(cue), born_idx, born_phase=self.current_phase)
            # init plasticity & consolidation
            new_ev.phi = self.phi_init
            new_ev.cons_budget = 0.0
            new_ev.permanent = False
            self.events.append(new_ev); self.next_eid += 1
            return new_ev, True, 0.0

        # Use cue-centric coverage for allocation decision
        coverages = [self.coverage(cue, ev) for ev in self.events]
        best_idx = int(np.argmax(coverages))
        best_ev = self.events[best_idx]
        best_cov = coverages[best_idx]

        if best_cov >= self.tau_merge:
            # Cue is sufficiently explained by existing memory → reuse
            return best_ev, False, best_cov
        else:
            # Cue contains substantial novel features → allocate new memory
            new_ev = Event(self.next_eid, set(cue), born_idx, born_phase=self.current_phase)
            # init plasticity & consolidation
            new_ev.phi = self.phi_init
            new_ev.cons_budget = 0.0
            new_ev.permanent = False
            self.events.append(new_ev); self.next_eid += 1
            return new_ev, True, best_cov

    # ---------------- Tags, links, outcomes, learning ----------------

    def update_tags(self, act_dict: Dict[int, float]):
        # decay
        for eid in list(self.tags.keys()):
            self.tags[eid] *= self.tag_decay
            if self.tags[eid] < 1e-6:
                del self.tags[eid]
        # update only above threshold
        for eid, a in act_dict.items():
            if a >= self.tag_update_thresh:
                self.tags[eid] = self.tags.get(eid, 0.0) + self.tag_gain * a

    def form_links_from_coactivity(self, act_dict: Dict[int, float]):
        active = [(eid, a) for eid, a in act_dict.items() if a >= self.coact_thresh]
        n = len(active)
        for i in range(n):
            ei, ai = active[i]
            for j in range(i + 1, n):
                ej, aj = active[j]
                self.links.setdefault(ei, {})
                self.links.setdefault(ej, {})
                self.links[ei][ej] = max(0.0, self.links[ei].get(ej, 0.0) + self.link_alpha * ai * aj)
                self.links[ej][ei] = max(0.0, self.links[ej].get(ei, 0.0) + self.link_alpha * ai * aj)

    def form_sequential_link(self, current_eid: int, previous_eid: int, current_act: float):
        """
        Form bidirectional link between sequentially rehearsed events.
        This allows events that are rehearsed in sequence ("almost" simultaneously) to strengthen associations.
        """
        if current_eid == previous_eid:
            return  # Don't link event to itself

        self.links.setdefault(current_eid, {})
        self.links.setdefault(previous_eid, {})

        # Strengthen links bidirectionally
        delta = self.link_alpha * current_act
        self.links[current_eid][previous_eid] = max(0.0, self.links[current_eid].get(previous_eid, 0.0) + delta)
        self.links[previous_eid][current_eid] = max(0.0, self.links[previous_eid].get(current_eid, 0.0) + delta)

    def _event_has_us(self, ev: Event) -> bool:
        return len(ev.neurons & self.us_pool) > 0

    def _event_has_nous(self, ev: Event) -> bool:
        """Check if event contains explicit No-US marker features."""
        return self.nous_features and len(ev.neurons & self.nous_pool) > 0

    def _votes_us_vs_no(self, act_dict: Dict[int, float]) -> Tuple[float, float]:
        """
        Compute US vs No-US expectation votes from active memories.

        us_vote: sum of activation from US-predicting memories (events with US features)
        no_us_vote: sum of activation from explicit No-US coded memories (events with No-US marker)

        NOTE: Events with neither US nor No-US features do NOT vote.
        """
        us_vote = 0.0
        no_us_vote = 0.0
        if len(act_dict) == 0:
            return 0.0, 0.0
        for eid, a in act_dict.items():
            ev = next(e for e in self.events if e.id == eid)
            if self._event_has_us(ev):
                us_vote += a
            elif self._event_has_nous(ev):
                no_us_vote += a
            # else: event votes for neither (neutral)
        return us_vote, no_us_vote

    def settle_outcomes(self, act_dict: Dict[int, float], us_present: bool, T_iter=6,
                        noUS_bump_to_N: float = 0.0):
        I_F = self.b_F + (self.w_USF if us_present else 0.0)
        I_N_base = self.b_N
        I_N = I_N_base + (noUS_bump_to_N if self.noUS_drive_to_NoFear else 0.0)

        EF = sum(act_dict[eid] * next(e for e in self.events if e.id == eid).w_fear for eid in act_dict)
        EN = sum(act_dict[eid] * next(e for e in self.events if e.id == eid).w_no   for eid in act_dict)

        if self.mutual_inhibition:
            # Wilson-Cowan dynamics: Fear and No-Fear compete via mutual inhibition
            F, N = 0.0, 0.0
            for _ in range(T_iter):
                F = max(0.0, I_F + EF - self.g * N)
                N = max(0.0, I_N + EN - self.g * F)
        else:
            # No mutual inhibition: raw scores without competition
            F = max(0.0, I_F + EF)
            N = max(0.0, I_N + EN)

        return F, N, dict(I_F=I_F, I_N=I_N, I_N_base=I_N_base, I_N_noUS=(I_N - I_N_base),
                        sum_EF=EF, sum_EN=EN)

    # --- NEW: novelty‑modulated learning + consolidation budget ---
    def hebbian_update(self, act_dict: Dict[int, float], outcome: str, eta: float):
        """
        Update event->outcome weights. If novelty_modulated is True, scale by phi.
        Always accumulate consolidation budget using |eta * a * phi| (pre-clip).
        """
        for eid, a in act_dict.items():
            if a <= 0.0: 
                continue
            ev = next(e for e in self.events if e.id == eid)

            # Learning magnitude
            mod = ev.phi if self.novelty_modulated else 1.0
            delta = eta * a * mod

            # Raw single-channel increment magnitude for consolidation budget (pre-clip)
            raw_budget_inc = abs(eta * a * ev.phi)

            if outcome == "Fear":
                ev.w_fear += delta
            else:
                ev.w_no += delta

            # clip individual weights first
            ev.w_fear = min(ev.w_fear, self.w_fear_max)
            ev.w_no = min(ev.w_no, self.w_no_max)

            # clip by total channel sum
            total = ev.w_fear + ev.w_no
            if total > self.wmax:
                ev.w_fear = ev.w_fear * self.wmax / total
                ev.w_no   = ev.w_no   * self.wmax / total

            # consolidation bookkeeping (freeze once permanent)
            if self.consolidate_and_reset and not ev.permanent:
                ev.cons_budget += raw_budget_inc

            # recency
            ev.last_active_step = self.global_step

    # ---------------- Plasticity & consolidation helpers (NEW) ----------------

    def _apply_lability(self, act_dict: Dict[int, float]):
        """
        Retrieval-induced lability for permanent events from previous phases.

        Based on reconsolidation theory: when a consolidated memory is strongly
        reactivated, it temporarily becomes labile (modifiable) before re-stabilizing.

        Any strong retrieval of a consolidated memory can trigger lability,
        whether during external trials (CS-only or CS+US) or internal replay
        (silence/dreams). The key constraint is PHASE-BASED ELIGIBILITY:

        - Events can only become labile if born in a PREVIOUS phase
        - This ensures memories being actively encoded (current phase) cannot
          become labile within that same phase
        - Reconsolidation affects PAST memories, not memories currently being formed

        This allows the Monfils-Schiller mechanism to work:
        - E0 is strongly retrieved during extinction (via links or direct)
        - Strong retrieval triggers lability → E0's phi increases
        - E0 can now learn (w_fear decreases) during extinction
        - After the lability window, E0 re-consolidates with updated weights
        """
        if not self.lability_enabled:
            return

        for ev in self.events:
            if not ev.permanent:
                continue  # Only affects consolidated events

            # PHASE-BASED ELIGIBILITY: Skip events born in current or later phase
            # This prevents E1 (extinction event) from becoming labile during extinction
            if ev.born_phase >= self.current_phase:
                continue  # Born in current phase - not eligible for lability

            a = act_dict.get(ev.id, 0.0)

            if a >= self.lability_threshold:
                # Strong retrieval triggers lability
                # Graded boost: higher activation = more lability
                boost = self.lability_strength * a * (self.phi_init - self.phi_min)
                ev.phi = min(1.0, ev.phi + boost)
                ev.labile = True
                ev.lability_step = self.global_step
            elif ev.labile:
                # Decay back toward phi_min if labile but not strongly retrieved
                ev.phi = max(self.phi_min, ev.phi - self.lability_decay)
                if ev.phi <= self.phi_min + 1e-6:
                    ev.labile = False  # Window closed

    def _update_plasticities(self, act_dict: Dict[int, float]):
        """
        Use-based decay and disuse-based recovery for φ.
        Higher activation => more decay this step. Inactive events slowly recover.

        METAPLASTIC PROTECTION: Permanent (consolidated) events have their phi frozen
        at phi_min - they become "stubborn" and resist any further modification.
        Unless lability is enabled, in which case permanent events are handled
        by _apply_lability() instead.
        """
        for ev in self.events:
            # When lability is enabled, permanent events are handled separately
            if self.lability_enabled and ev.permanent:
                continue

            a = act_dict.get(ev.id, 0.0)

            # Use: multiplicative decay scaled by activation
            if a > self.phi_recovery_act_thresh:
                ev.phi = max(self.phi_min, ev.phi * (1.0 - self.phi_decay_use * a))
            else:
                # Disuse: additive recovery
                ev.phi = min(1.0, ev.phi + self.phi_recovery)

    def _remove_event(self, eid: int):
        """Hard reset: remove event and all references (virginize by deletion)."""
        # drop from list
        self.events = [e for e in self.events if e.id != eid]
        # drop links
        if eid in self.links:
            del self.links[eid]
        for i in list(self.links.keys()):
            if eid in self.links[i]:
                del self.links[i][eid]
        # drop tags
        if eid in self.tags:
            del self.tags[eid]
        # drop from rehearsal bookkeeping
        self.rehearsal_pool = [x for x in self.rehearsal_pool if x != eid]
        if self.previous_rehearsal_id == eid:
            self.previous_rehearsal_id = None

    def _check_consolidate_and_reset(self) -> Tuple[List[int], List[int]]:
        """
        Promote events whose budget reached threshold to permanent.
        Remove non-permanent events that exceed virgin_reset_time.
        Returns (consolidated_now, removed_now).
        """
        consolidated_now: List[int] = []
        removed_now: List[int] = []

        if not self.consolidate_and_reset:
            return consolidated_now, removed_now

        # Mark newly consolidated AND clamp plasticity (metaplastic protection)
        for ev in self.events:
            if (not ev.permanent) and (ev.cons_budget >= self.min_consolidation_budget):
                ev.permanent = True
                ev.phi = self.phi_min  # Clamp to minimum - consolidated memories become stubborn
                consolidated_now.append(ev.id)

        # Remove expired non-permanent events
        to_remove = []
        for ev in self.events:
            if ev.permanent:
                continue
            age = self.global_step - ev.born
            if age >= self.virgin_reset_time:
                to_remove.append(ev.id)
        for eid in to_remove:
            self._remove_event(eid)
            removed_now.append(eid)

        return consolidated_now, removed_now

    # ---------------- Rehearsal selection (pool-based sequential) ----------------

    def select_rehearsal_pool(self, pool_size: int) -> List[int]:
        """
        Select top events by tag score (or recency if no tags).
        Returns list of event IDs to rehearse during this silence period.
        """
        if len(self.events) == 0:
            return []

        # Prefer tagged events
        if len(self.tags) > 0:
            # Get top-k by tag value
            sorted_by_tag = sorted(self.tags.items(), key=lambda kv: kv[1], reverse=True)
            candidates = [eid for eid, _ in sorted_by_tag[:pool_size]]
            return candidates

        # Fallback: most recently active events
        candidates = [e for e in self.events if e.last_active_step >= 0]
        if len(candidates) == 0:
            return []

        candidates.sort(key=lambda e: e.last_active_step, reverse=True)
        return [e.id for e in candidates[:pool_size]]


    def choose_rehearsal_target(self) -> Optional[Event]:
        """
        Returns the next event from the rehearsal pool (cycling through).
        Robust to pool shrinking after virgin resets.
        """
        # If pool is empty, nothing to rehearse
        if len(self.rehearsal_pool) == 0:
            return None

        # Clamp index in case the pool shrank since last step
        self.rehearsal_pool_index %= len(self.rehearsal_pool)

        # Safe access after clamping
        eid = self.rehearsal_pool[self.rehearsal_pool_index]

        # Advance cursor (wrap)
        self.rehearsal_pool_index = (self.rehearsal_pool_index + 1) % len(self.rehearsal_pool)

        # Return the actual event (if it somehow disappeared, just skip this step)
        ev = next((e for e in self.events if e.id == eid), None)
        return ev

    # ---------------- One step ----------------

    def step(self, step_index: int, tag: str, cue: Set[int], us_present: bool, is_silence: bool, rehearsal_target_id: Optional[int] = None):
        """
        Simultaneous allocation/reuse and retrieval:
        allocate_or_reuse -> retrieval -> learning (newborn participates if allocated)
        """
        # Allocate or reuse event first (if applicable)
        allocated_ev, allocated, best_ov = self.allocate_or_reuse(cue, born_idx=step_index) \
            if (not is_silence or self.allocate_on_silence) else (None, False, 0.0)

        # Retrieval / links / tags
        act_base, overlaps, winner_id, winner_overlap = self.get_activations(cue)

        if winner_id is not None:
            for ev in self.events:
                if ev.id == winner_id:
                    ev.win_count += 1
                    break

        act_linked, link_bonus = self.augment_with_links(act_base)
        self.update_tags(act_linked)

        # Only form co-activity links during external trials OR active rehearsal
        # This ensures max_rehearsal_streak limits ALL link formation during silence
        # (Sequential links below are already gated by rehearsal_target_id)
        if not is_silence or rehearsal_target_id is not None:
            self.form_links_from_coactivity(act_linked)

        # > NEW: Form sequential links during rehearsal
        if is_silence and rehearsal_target_id is not None:
            if self.previous_rehearsal_id is not None and self.previous_rehearsal_id != rehearsal_target_id:
                # Link current rehearsal target with the previous one
                current_act = act_linked.get(rehearsal_target_id, 0.0)
                if current_act > 0.0:  # Only form link if current event is actually retrieved
                    self.form_sequential_link(rehearsal_target_id, self.previous_rehearsal_id, current_act)
            # Update for next step
            self.previous_rehearsal_id = rehearsal_target_id

        # NEW: compute US vs No‑US votes for expectation excluding newborns of this very step
        us_vote_post, no_us_vote_post = self._votes_us_vs_no(act_linked)
        act_for_expect = {
            eid: a for eid, a in act_linked.items()
            if next(e for e in self.events if e.id == eid).born < step_index
        }
        us_vote, no_us_vote = self._votes_us_vs_no(act_for_expect)
        expected_us = (us_vote - no_us_vote) > self.us_expect_margin
        self.last_us_vote = us_vote_post
        self.last_no_us_vote = no_us_vote_post
        self.last_expected_us = expected_us

        #  No‑US bump to No‑Fear (δN):
        #  Two modes depending on whether explicit No-US features are used:
        #  - Without No-US features (Option 1): External teacher mode - bump whenever US is absent
        #  - With No-US features (Option 2): Internal detection - bump when No-US memories dominate
        noUS_bump = 0.0
        if self.noUS_drive_to_NoFear:
            if (not is_silence) and self.noUS_on_external:
                if not self.nous_features:
                    # Option 1: External teacher - apply δN whenever US is objectively absent
                    if not us_present:
                        noUS_bump += self.w_NoUS_to_N
                else:
                    # Option 2: Internal detection - apply δN when No-US memories dominate
                    if no_us_vote_post > us_vote_post:
                        noUS_bump += self.w_NoUS_to_N
            elif is_silence and self.noUS_on_silence:
                # During silence, only internal detection makes sense
                if no_us_vote_post > us_vote_post:
                    noUS_bump += self.w_NoUS_to_N

        # --- Apply lability BEFORE learning (so boosted phi is used) ---
        # Phase-based eligibility ensures only past events can become labile
        # Only apply during external trials or active rehearsal
        if not is_silence or rehearsal_target_id is not None:
            self._apply_lability(act_linked)

        # Outcomes & learning
        eta = self.eta_imag if is_silence else self.eta_ext
        F, N, breakdown = self.settle_outcomes(act_linked, us_present, noUS_bump_to_N=noUS_bump)
        outcome = "Fear" if F > N else "No-Fear"

        # Only learn during external trials or active rehearsal
        # Non-rehearsal silence is "quiet" - no learning, just time advancing
        if not is_silence or rehearsal_target_id is not None:
            self.hebbian_update(act_linked, outcome, eta)

        # --- NEW: evolve φ and apply consolidation/reset policy ---
        self._update_plasticities(act_linked)
        consolidated_now, removed_now = self._check_consolidate_and_reset()

        ## For logging
        event_weights = {e.id: {'w_fear': round(e.w_fear, 3), 'w_no': round(e.w_no, 3)}
                for e in self.events}

        #  No‑US feature creation arming (external stream only):
        #  Arm for NEXT step to CREATE No-US features when US is expected but absent
        #  (This is separate from applying δN, which happens whenever No-US memories are active)
        if (not is_silence) and self.noUS_on_external:
            if us_present:
                # US arrived → disarm (don't create No-US features)
                self.nous_bump_armed = False
            else:
                # US absent → arm if expected (create No-US features next time)
                self.nous_bump_armed = expected_us

        # top-5 for logging
        topk = sorted(act_linked.items(), key=lambda kv: kv[1], reverse=True)[:5]
        topk = [(eid, round(a, 3)) for eid, a in topk]

        #  convenience flags for log
        nous_in_cue = 1 if (self.nous_features and len(cue & self.nous_pool) > 0) else 0

        self.logs.append(dict(
            trial=step_index,
            tag=tag,
            Silence=is_silence,
            norm=self.norm_mode,
            overlap_mode=self.overlap_mode,
            overlaps=[round(x, 3) for x in overlaps] if len(overlaps) > 0 else [],
            activations_base={eid: round(a, 3) for eid, a in act_base.items()},
            activations_linked={eid: round(a, 3) for eid, a in act_linked.items()},
            link_bonus={eid: round(b, 3) for eid, b in link_bonus.items()},
            winner_id=winner_id,
            winner_overlap=(round(winner_overlap, 3) if winner_overlap is not None else None),
            rehearsal_target_id=rehearsal_target_id,
            rehearsal_occurred=(rehearsal_target_id is not None),
            rehearsal_pool=list(self.rehearsal_pool) if is_silence and len(self.rehearsal_pool) > 0 else None,
            rehearsal_pool_index=self.rehearsal_pool_index if is_silence and len(self.rehearsal_pool) > 0 else None,
            I_F=round(breakdown["I_F"], 3),
            I_N=round(breakdown["I_N"], 3),
            I_N_base=round(breakdown["I_N_base"], 3),
            I_N_noUS=round(breakdown["I_N_noUS"], 3),
            sum_EF=round(breakdown["sum_EF"], 3),
            sum_EN=round(breakdown["sum_EN"], 3),
            F=round(F, 3),
            N=round(N, 3),
            outcome=outcome,
            tags={k: round(v, 3) for k, v in self.tags.items()},
            top5=topk,
            n_events=len(self.events),
            allocated=allocated,
            event_weights=event_weights,
            alloc_best_coverage=round(best_ov, 3) if (allocated or best_ov > 0) else None,
            us_vote=round(us_vote, 3),
            no_us_vote=round(no_us_vote, 3),
            expected_us=expected_us,
            us_vote_post=round(us_vote_post, 3),
            no_us_vote_post=round(no_us_vote_post, 3),
            noUS_bump=round(noUS_bump, 3),
            noUS_features_in_cue=bool(nous_in_cue),
            noUS_bump_armed=self.nous_bump_armed,

            # NEW diagnostics
            phi={e.id: round(e.phi, 3) for e in self.events},
            cons_budget={e.id: round(e.cons_budget, 3) for e in self.events},
            permanent={e.id: e.permanent for e in self.events},
            consolidated_now=consolidated_now,
            removed_now=removed_now,

            # Lability (reconsolidation) diagnostics
            labile={e.id: e.labile for e in self.events} if self.lability_enabled else {},
            lability_step={e.id: e.lability_step for e in self.events if e.labile} if self.lability_enabled else {},

            # Phase-based lability eligibility diagnostics
            current_phase=self.current_phase,
            born_phase={e.id: e.born_phase for e in self.events},
        ))

    # ---------------- Run schedule ----------------

    def run_schedule(self, steps: List['StepSpec']):
        self.logs.clear()
        self.global_step = 0
        self.current_phase = 0  # Reset phase counter at start

        in_silence = False
        silence_core: Set[int] = set()
        streak = 0

        for s in steps:
            if s.role == "Silence":
                if not in_silence:
                    # Transition: External → Silence = new phase
                    self.current_phase += 1
                    silence_core = set(np.random.choice(list(self.sil_pool), self.k_sil, replace=False).tolist()) if self.k_sil > 0 else set()
                    streak = 0
                    in_silence = True
                    self.nous_bump_armed = False  # Reset inhibitory rebound state on entering silence

                    # Select pool of events to rehearse during this silence period
                    self.rehearsal_pool = self.select_rehearsal_pool(self.rehearsal_pool_size)
                    self.rehearsal_pool_index = 0  # Start at beginning
                    self.previous_rehearsal_id = None  # Reset sequential co-activation

                allow_rehearsal = (streak < self.max_rehearsal_streak)
                target = self.choose_rehearsal_target() if allow_rehearsal else None
                target_id = target.id if target is not None else None

                cue = self.make_silence_cue(step_index=self.global_step,
                                            silence_core=silence_core,
                                            rehearsal_target=target,
                                            allow_rehearsal=allow_rehearsal)

                self.step(step_index=self.global_step, tag=s.tag, cue=cue,
                        us_present=False, is_silence=True,
                        rehearsal_target_id=target_id)

                streak += 1
                self.global_step += 1

            else:  # External
                if in_silence:
                    # Transition: Silence → External = new phase
                    self.current_phase += 1
                    in_silence = False
                    # Reset sequential linking when exiting silence
                    self.previous_rehearsal_id = None

                cue = self.make_external_cue(cs=s.cs, ctx_label=s.ctx_label,
                                            us_present=s.us_present,
                                            step_index=self.global_step)

                self.step(step_index=self.global_step, tag=s.tag, cue=cue,
                        us_present=s.us_present, is_silence=False)

                self.global_step += 1

    # ---------------- Convenience ----------------

    def events_df(self):
        return pd.DataFrame([dict(E=e.id, born=e.born, born_phase=e.born_phase, size=len(e.neurons),
                                w_fear=round(e.w_fear,3), w_no=round(e.w_no,3),
                                phi=round(e.phi,3),
                                cons_budget=round(e.cons_budget,3),
                                permanent=e.permanent,
                                labile=e.labile,
                                lability_step=e.lability_step,
                                win_count=e.win_count, last_active=e.last_active_step)
                            for e in self.events]).sort_values("E").reset_index(drop=True)


# ---------------- Schedules ----------------

def build_schedule_standard_nosilence() -> List[StepSpec]:
    steps: List[StepSpec] = []
    for _ in range(8):
        steps.append(StepSpec(role="External", tag="Acquisition A\n (CS+US)", cs=True, ctx_label="A", us_present=True))
    for _ in range(12):
        steps.append(StepSpec(role="External", tag="Extinction B\n (CS-only)", cs=True, ctx_label="B", us_present=False))
    steps.append(StepSpec(role="External", tag="Test B (CS-only)", cs=True, ctx_label="B", us_present=False))
    steps.append(StepSpec(role="External", tag="Renewal A (CS-only)", cs=True, ctx_label="A", us_present=False))
    return steps

def build_schedule_standard() -> List[StepSpec]:
    steps: List[StepSpec] = []
    # Acquisition A, 8 steps, CS+US
    for _ in range(8):
        steps.append(StepSpec(role="External", tag="Acquisition A \n(CS+US)", cs=True, ctx_label="A", us_present=True))
    # Silence delay
    for _ in range(20):
        steps.append(StepSpec(role="Silence", tag="Silence"))
    # Extinction B, 12 steps, CS-only
    for _ in range(12):
        steps.append(StepSpec(role="External", tag="Extinction B \n(CS-only)", cs=True, ctx_label="B", us_present=False))
    for _ in range(20):
        steps.append(StepSpec(role="Silence", tag="Silence"))
    # Renewal A (only after silence)
    steps.append(StepSpec(role="External", tag="Renewal A \n(CS-only)", cs=True, ctx_label="A", us_present=False))
    steps.append(StepSpec(role="External", tag="Renewal A \n(CS-only)", cs=True, ctx_label="A", us_present=False))
    steps.append(StepSpec(role="External", tag="Renewal A \n(CS-only)", cs=True, ctx_label="A", us_present=False))
    return steps

def build_schedule_monfils(delay_steps=15) -> List[StepSpec]:
    steps: List[StepSpec] = []
    # Day 1: Acquisition
    for _ in range(8):
        steps.append(StepSpec(role="External", tag="Acquisition A \n(CS+US)", cs=True, ctx_label="A", us_present=True))
    # simulate one day of silence
    for _ in range(20):
        steps.append(StepSpec(role="Silence", tag="Silence"))
    # day 2: single CS presentation (3 time units)
    steps.append(StepSpec(role="External", tag="Retrieval A \n (CS-only)", cs=True, ctx_label="A", us_present=False))
    steps.append(StepSpec(role="External", tag="Retrieval A \n (CS-only)", cs=True, ctx_label="A", us_present=False))
    steps.append(StepSpec(role="External", tag="Retrieval A \n (CS-only)", cs=True, ctx_label="A", us_present=False))
    for _ in range(delay_steps):
        steps.append(StepSpec(role="Silence", tag="Silence"))
    # Extinction in  B
    for _ in range(12):
        steps.append(StepSpec(role="External", tag="Extinction B \n (CS-only)", cs=True, ctx_label="B", us_present=False))
    # Silence before renewal (consistent with standard schedule)
    for _ in range(20):
        steps.append(StepSpec(role="Silence", tag="Silence"))
    steps.append(StepSpec(role="External", tag="Renewal A \n(CS-only)", cs=True, ctx_label="A", us_present=False))
    steps.append(StepSpec(role="External", tag="Renewal A \n(CS-only)", cs=True, ctx_label="A", us_present=False))
    return steps

def build_schedule_monfils_morecorrect(delay_steps=15) -> List[StepSpec]:
    steps: List[StepSpec] = []
    # Day 1: Acquisition
    for _ in range(8):
        steps.append(StepSpec(role="External", tag="Acquisition A \n(CS+US)", cs=True, ctx_label="A", us_present=True))
    # simulate one day of silence
    for _ in range(20):
        steps.append(StepSpec(role="Silence", tag="Silence"))
    # day 2: single CS presentation (3 time units)
    steps.append(StepSpec(role="External", tag="Retrieval B \n (CS-only)", cs=True, ctx_label="B", us_present=False))
    steps.append(StepSpec(role="External", tag="Retrieval B \n (CS-only)", cs=True, ctx_label="B", us_present=False))
    steps.append(StepSpec(role="External", tag="Retrieval B \n (CS-only)", cs=True, ctx_label="B", us_present=False))

    for _ in range(delay_steps):
        steps.append(StepSpec(role="Silence", tag="Silence"))
    # Extinction in  B
    for _ in range(12):
        steps.append(StepSpec(role="External", tag="Extinction B \n (CS-only)", cs=True, ctx_label="B", us_present=False))
    # Silence before renewal (consistent with standard schedule)
    for _ in range(20):
        steps.append(StepSpec(role="Silence", tag="Silence"))
    steps.append(StepSpec(role="External", tag="Renewal A \n(CS-only)", cs=True, ctx_label="A", us_present=False))
    steps.append(StepSpec(role="External", tag="Renewal A \n(CS-only)", cs=True, ctx_label="A", us_present=False))
    return steps

