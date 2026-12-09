import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from dataclasses import dataclass
from typing import Set, List, Dict, Optional, Tuple
import math
from plot_helper import *

np.random.seed(101)

# ---------------- Utilities ----------------

GRADED_RULES = ("graded", "graded_silenced")   # the two forms of graded inhibition (values of no_us_rule)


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
                n_time=100000, k_time=32,
                n_sil=16,  k_sil=4,
                n_us=24,   k_us=6,
                ctx_overlap=0.30,

                # Retrieval normalization
                norm_mode="softmax", beta=5.0, div_sigma=0.3,

                # Links & tags
                link_alpha=0.12, link_gamma=1.0, coact_thresh=0.12,
                tag_gain=0.8, tag_decay=0.9,
                tag_update_thresh=0.05,

                # Learning
                eta_ext=0.3, eta_imag=0.03, wmax=2.5,  
                w_fear_max=3.0, w_no_max=3.0,  # individual weight caps 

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
                overlap_mode="simple",        # "simple" | "weighted" | "content_only" | "twostage" | "recency_primacy"
                w_cs=2.0, w_ctx=1.5, w_time=0.3, w_us=2.0,  # used if overlap_mode="weighted"
                temporal_weight=0.05,         # used if overlap_mode="twostage"

                # recency_primacy mode parameters (additive: content + recency + primacy)
                w_recency=0.5,                # weight for time overlap term (favors recent)
                w_primacy=0.2,                # weight for age^2 term (favors old, consolidated)
                primacy_scale=50.0,           # age normalization constant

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
                min_consolidation_budget=0.8, # sum of weight changes until considered consolidated (0.8 for E1-survival)
                virgin_reset_time=25,         # after 25 steps without being consolidated; reset.

                # --- NEW: Retrieval-induced lability (reconsolidation) ---
                lability_enabled=False,       # Master toggle for retrieval-induced lability
                lability_threshold=0.15,      # Min activation to trigger lability
                lability_strength=0.5,        # How much phi is restored (0-1 scale)
                lability_decay=0.1,           # Per-step decay back to phi_min

                # --- NEW: Direct CS pathway ---
                cs_pathway_enabled=False,     # Master toggle 
                w_cs_fear_max=None,           # Separate cap for CS pathway fear (None = use w_fear_max)
                cs_phi_min=None,              # Post-consolidation plasticity for CS pathway (None = use phi_min; set lower for slower thalamic learning)

                # --- NEW: Slow episodic weight decay (Direction A+B) ---
                w_decay_rate=0.0,             # Per-step decay for consolidated non-US events (0 = off)
                w_decay_rate_us=0.0,          # Per-step decay for consolidated US-bearing events (0 = no decay)

                # --- Revision: appendix "Other Forms of Recovery from Extinction" (defaults = submitted model) ---
                ctx_C=False,                  # Draw a third context C, by the rule that drew B from A
                ctx_C_shared_with_B=None,     # None: C is drawn without regard to B. n: C has exactly n neurons of B outside A
                no_us_rule="fixed",           # "fixed": fixed No-US bump w_NoUS_to_N when the safety vote leads (main text)
                                              # "proportional": bump = no_us_gain * safety vote (a tie counts as a lead)
                                              # "graded": graded inhibition. The bump only teaches (its size: no_us_teaching
                                              #           below); at the CS, when the safety vote leads or ties, the No-US
                                              #           neurons that the events recall join the cue and the events are
                                              #           recalled again, and the safety recalled by all events inhibits the
                                              #           same fraction of the input to Fear
                                              # "graded_silenced": earlier form of graded inhibition, not used in the paper.
                                              #           No second recall: at the CS the events that hold US neurons are
                                              #           silent, and the other events share the activity
                no_us_gain=6.0,
                no_us_teaching="fixed",       # Graded inhibition only: the bump that teaches No-Fear at an omitted shock.
                                              # "fixed": size w_NoUS_to_N, when the safety vote leads (a tie counts as a lead)
                                              # "fear": the input to Fear at the CS (the shock was expected that much), on
                                              #         every trial without the US where the events recall an outcome
                bounded_links=False,          # Not used in the paper
                one_way_links=False,          # Links grow only from the older event to the newer one
                links_need_fear=False,        # Links grow only in a silence that follows a Fear response
                no_us_needs_surprise=False,   # True: No-US enters the cue only after an expected shock is omitted, and then
                                              #       stays while it wins the vote. False (submitted): it also starts whenever
                                              #       it wins the vote, which did not affect the main-text results
                # --- Explorations of appendix part 5 (what moves the size of renewal); all off in every other part ---
                budget_for_event_in_use_only=False,  # Not used in the paper. True: an event earns consolidation budget only on the steps where it
                                              #       is the event written or reused (none when it is only co-active on a
                                              #       trial; none in replay, where no event is written or reused)
                trial_links=False,            # True: a link also grows during trials. After a Fear response, the event in
                                              #       use on one trial and the event in use on the next trial, if they
                                              #       differ, are linked from the older to the newer; growth = link_alpha x
                                              #       activation of the current event. A silence breaks the succession.
                                              #       bounded_links, one_way_links and links_need_fear do not apply to it
                outcome_in_trial_event=False, # True: on a trial without shock that ends with the No-US neurons armed for
                                              #       the next cue (an expected shock was omitted, or No-US stays), the
                                              #       event written on that trial takes them. False: they enter the cue,
                                              #       and the events, from the next trial on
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
        # recency_primacy mode params
        self.w_recency = w_recency
        self.w_primacy = w_primacy
        self.primacy_scale = primacy_scale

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

        # --- NEW: Direct CS pathway ---
        self.cs_pathway_enabled = bool(cs_pathway_enabled)
        self.w_cs_fear_max = float(w_cs_fear_max) if w_cs_fear_max is not None else self.w_fear_max
        self.cs_phi_min = float(cs_phi_min) if cs_phi_min is not None else self.phi_min
        self.w_cs_fear = 0.0       # CS→Fear weight (starts at zero)
        self.w_cs_no = 0.0         # CS→NoFear weight (starts at zero)

        # --- NEW: Slow episodic weight decay ---
        self.w_decay_rate = float(w_decay_rate)
        self.w_decay_rate_us = float(w_decay_rate_us)
        self.cs_phi = self.phi_init # Plasticity (starts fully plastic)
        self.cs_cons_budget = 0.0   # Consolidation accumulator
        self.cs_permanent = False   # Consolidated?
        self.cs_labile = False      # Currently labile?
        self.cs_lability_step = -1  # When lability was last triggered
        self.cs_born_phase = -1     # Lazy init: set on first learning

        # --- Revision ---
        self.no_us_rule = no_us_rule
        self.no_us_gain = float(no_us_gain)
        if no_us_teaching not in ("fixed", "fear"):
            raise ValueError(f"no_us_teaching must be 'fixed' or 'fear', got {no_us_teaching!r}")
        self.no_us_teaching = no_us_teaching
        self.bounded_links = bool(bounded_links)
        self.one_way_links = bool(one_way_links)
        self.links_need_fear = bool(links_need_fear)
        self.no_us_needs_surprise = bool(no_us_needs_surprise)
        self.budget_for_event_in_use_only = bool(budget_for_event_in_use_only)
        self.trial_links = bool(trial_links)
        self.outcome_in_trial_event = bool(outcome_in_trial_event)
        self._event_in_use = None            # id of the event written or reused on the current step (None in a silence)
        self._previous_event_in_use = None   # the same on the previous trial (None after a silence)
        self.in_fear = False        # Response on the last external step
        if ctx_C:
            # C shares round(ctx_overlap * k_ctx) neurons with A, like B; drawn last
            cA = set(np.random.choice(sorted(self.CtxA - self.CtxB), shared, replace=False).tolist())
            if ctx_C_shared_with_B is None:
                rest = sorted(set(self.ctx_pool) - self.CtxA)
                cB = set()
            else:
                rest = sorted(set(self.ctx_pool) - self.CtxA - self.CtxB)
                cB = set(np.random.choice(sorted(self.CtxB - self.CtxA), int(ctx_C_shared_with_B), replace=False).tolist())
            cN = set(np.random.choice(rest, k_ctx - len(cA) - len(cB), replace=False).tolist())
            self.CtxC = cA | cB | cN

    # ---------------- Cue builders ----------------

    def time_cells(self, step_index: int) -> Set[int]:
        return self.Tape.get(step_index)

    def context_features(self, ctx_label: str) -> Set[int]:
        if ctx_label == "C":
            return self.CtxC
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

    # ---------------- Direct CS pathway activation ----------------

    def get_cs_activation(self, cue: Set[int]) -> float:
        """Fraction of the original CS_tone neurons currently active in the cue.

        - External trial with cs=True: cue contains all CS_tone → returns 1.0
        - Silence with CS-event rehearsal: partial CS_tone sampled → returns ~0.25
        - Silence without CS rehearsal: no CS neurons → returns 0.0
        """
        if len(self.CS_tone) == 0:
            return 0.0
        return len(cue & self.CS_tone) / len(self.CS_tone)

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

    def _compute_content_overlap(self, cue: Set[int], ev: Event) -> float:
        """
        Compute weighted content overlap, excluding time features.
        Used by recency_primacy mode to separate content from temporal factors.

        Returns weighted overlap in [0, 1] range using memory-centric denominator.
        """
        # Extract feature sets (excluding time)
        cue_cs = cue & self.cs_pool
        cue_ctx = cue & self.ctx_pool
        cue_us = cue & self.us_pool
        cue_nous = cue & self.nous_pool if self.nous_features else set()

        ev_cs = ev.neurons & self.cs_pool
        ev_ctx = ev.neurons & self.ctx_pool
        ev_us = ev.neurons & self.us_pool
        ev_nous = (ev.neurons & self.nous_pool) if self.nous_features else set()

        # Weighted intersection score
        numer = (self.w_cs * len(cue_cs & ev_cs) +
                 self.w_ctx * len(cue_ctx & ev_ctx) +
                 self.w_us * len(cue_us & ev_us) +
                 (self.w_nous * len(cue_nous & ev_nous) if self.nous_features else 0.0))

        # Memory-centric denominator (max score if cue fully covers event's content)
        denom = (self.w_cs * len(ev_cs) +
                 self.w_ctx * len(ev_ctx) +
                 self.w_us * len(ev_us) +
                 (self.w_nous * len(ev_nous) if self.nous_features else 0.0))

        return numer / (denom + 1e-12)

    def _overlap_recency_primacy(self, cue: Set[int], ev: Event) -> float:
        """
        Additive overlap with GATED primacy: content + recency + gate * primacy

        Neural dynamics interpretation:
        - Content: external sensory input (always active)
        - Recency: internal time cell overlap (active when memory is recent)
        - Primacy: fallback when time neurons have drifted (gated by 1-time_sim)

        The gating mechanism ensures primacy only kicks in when recency doesn't help:
        - time_sim ≈ 1: gate ≈ 0, primacy OFF (recent memory dominates)
        - time_sim ≈ 0: gate ≈ 1, primacy ON (old memory can compete)

        This solves the Monfils vs SR conflict:
        - Monfils: recent extinction events keep some recency, primacy gated off, links work
        - SR long: all events have recency ~ 0, primacy kicks in, oldest memory wins

        Formula: score = content + w_r * time_sim + w_p * (1-time_sim)^2 * (age/scale)^2
        """
        # Content overlap (no time features)
        content = self._compute_content_overlap(cue, ev)

        # Recency from time neuron overlap
        cue_time = cue & self.time_pool
        ev_time = ev.neurons & self.time_pool
        time_sim = len(cue_time & ev_time) / (len(ev_time) + 1e-12)

        # Primacy from age, GATED by absence of time overlap
        age = self.global_step - ev.born
        primacy = (age / self.primacy_scale) ** 2
        gate = (1 - time_sim) ** 2  # q=2 hardcoded

        return content + self.w_recency * time_sim + self.w_primacy * gate * primacy

    def overlap(self, cue: Set[int], ev: Event) -> float:
        if self.overlap_mode == "simple":
            return self._overlap_simple(cue, ev)
        elif self.overlap_mode == "weighted":
            return self._overlap_weighted(cue, ev)
        elif self.overlap_mode == "content_only":
            return self._overlap_content_only(cue, ev)
        elif self.overlap_mode == "twostage":
            return self._overlap_twostage(cue, ev)
        elif self.overlap_mode == "recency_primacy":
            return self._overlap_recency_primacy(cue, ev)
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
        elif self.overlap_mode == "recency_primacy":
            # For allocation, use twostage coverage (primacy only affects retrieval, not allocation)
            return self._coverage_twostage(cue, ev)
        else:
            raise ValueError(f"Unknown overlap_mode: {self.overlap_mode}")

    def get_activations(self, cue: Set[int]) -> Tuple[Dict[int, float], List[float], Optional[int], Optional[float]]:
        if len(self.events) == 0:
            return {}, [], None, None
        overlaps = [self.overlap(cue, ev) for ev in self.events]
        if self.norm_mode == "softmax":
            acts = softmax(overlaps, beta=self.beta)
        elif self.norm_mode == "none":
            acts = list(overlaps)  # raw overlap IS the activation (Hebbian: fire ∝ match)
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
        if self.renorm_after_link and self.norm_mode != "none":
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
                self._grow_link(ei, ej, self.link_alpha * ai * aj)
                self._grow_link(ej, ei, self.link_alpha * ai * aj)

    def _grow_link(self, i: int, j: int, x: float):
        """Grow link i -> j (what event i sends to event j at recall) by x. Event ids increase with time of birth."""
        self.links.setdefault(i, {})
        if self.one_way_links and not i < j:
            x = 0.0
        if self.links_need_fear and not self.in_fear:
            x = 0.0
        l = self.links[i].get(j, 0.0)
        if self.bounded_links:
            self.links[i][j] = 1.0 - (1.0 - l) * math.exp(-x)   # dl = x (1 - l), integrated over the step
        else:
            self.links[i][j] = max(0.0, l + x)

    def form_sequential_link(self, current_eid: int, previous_eid: int, current_act: float):
        """
        Form bidirectional link between sequentially rehearsed events.
        This allows events that are rehearsed in sequence ("almost" simultaneously) to strengthen associations.
        """
        if current_eid == previous_eid:
            return  # Don't link event to itself

        # Strengthen links bidirectionally
        delta = self.link_alpha * current_act
        self._grow_link(current_eid, previous_eid, delta)
        self._grow_link(previous_eid, current_eid, delta)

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

        Consolidated events whose learned weights have decayed to near-zero
        are skipped: a dead memory has no opinion about what should happen.
        This prevents consolidated-but-decayed events from triggering
        the NoUS bump indefinitely via their mere existence.

        Non-permanent events (e.g. newborns) are allowed to vote even at
        zero weights: they carry valid feature signals (US/NoUS markers)
        but haven't had a chance to learn yet. Weight decay only applies
        to permanent events, so only permanent events can truly "decay to
        dead."

        NOTE: Events with neither US nor No-US features do NOT vote.
        """
        DEAD_THRESHOLD = 0.01  # below this total weight, event is considered dead
        us_vote = 0.0
        no_us_vote = 0.0
        if len(act_dict) == 0:
            return 0.0, 0.0
        for eid, a in act_dict.items():
            ev = next(e for e in self.events if e.id == eid)
            if (ev.w_fear + ev.w_no) < DEAD_THRESHOLD and ev.permanent:
                continue  # dead consolidated memory, skip vote
            if self._event_has_us(ev):
                us_vote += a
            elif self._event_has_nous(ev):
                no_us_vote += a
            # else: event votes for neither (neutral)
        return us_vote, no_us_vote

    def settle_outcomes(self, act_dict: Dict[int, float], us_present: bool, T_iter=6,
                        noUS_bump_to_N: float = 0.0,
                        cs_fear_drive: float = 0.0, cs_no_drive: float = 0.0,
                        no_us_shares: Optional[Dict[int, float]] = None):
        I_N_base = self.b_N
        I_N = I_N_base + (noUS_bump_to_N if self.noUS_drive_to_NoFear else 0.0) + cs_no_drive
        events = {e.id: e for e in self.events}
        inhibited_fraction = 0.0
        if no_us_shares:
            if self.no_us_rule == "graded_silenced":
                # Earlier form: the events that hold US neurons are silent, and the other events share the activity
                act = {eid: a for eid, a in no_us_shares.items() if not self._event_has_us(events[eid])}
                total = sum(act.values())
                act = {eid: a / total for eid, a in act.items()} if total > 0 else {}
            else:
                # Every event acts with its activation; the recall already holds the recalled No-US neurons
                act = dict(no_us_shares)
            # The safety that these events recall inhibits that fraction of Fear's input
            EN = sum(a * events[eid].w_no for eid, a in act.items())
            inhibited_fraction = min(1.0, EN)
            I_F = self.b_F + (1.0 - inhibited_fraction) * cs_fear_drive
            EF = (1.0 - inhibited_fraction) * sum(a * events[eid].w_fear for eid, a in act.items())
        else:
            I_F = self.b_F + (self.w_USF if us_present else 0.0) + cs_fear_drive
            EF = sum(act_dict[eid] * events[eid].w_fear for eid in act_dict)
            EN = sum(act_dict[eid] * events[eid].w_no   for eid in act_dict)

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

        return F, N, dict(I_F=I_F, I_N=I_N, I_N_base=I_N_base,
                        I_N_noUS=(I_N - I_N_base - cs_no_drive),
                        sum_EF=EF, sum_EN=EN,
                        cs_fear_drive=cs_fear_drive, cs_no_drive=cs_no_drive, inhibited_fraction=inhibited_fraction)

    # --- NEW: novelty‑modulated learning + consolidation budget ---
    def hebbian_update(self, act_dict: Dict[int, float], outcome: str, eta: float,
                       cs_activation: float = 0.0):
        """
        Update event->outcome weights. If novelty_modulated is True, scale by phi.
        Always accumulate consolidation budget using |eta * a * phi| (pre-clip).
        Also updates CS pathway weights if cs_pathway_enabled.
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
                if (not self.budget_for_event_in_use_only) or eid == self._event_in_use:
                    ev.cons_budget += raw_budget_inc

            # recency
            ev.last_active_step = self.global_step

        # --- CS pathway Hebbian update ---
        if self.cs_pathway_enabled and cs_activation > 0.0:
            # Track CS born phase (lazy init; set on first actual learning)
            if self.cs_born_phase < 0:
                self.cs_born_phase = self.current_phase

            mod_cs = self.cs_phi if self.novelty_modulated else 1.0
            delta_cs = eta * cs_activation * mod_cs
            raw_budget_cs = abs(eta * cs_activation * self.cs_phi)

            if outcome == "Fear":
                self.w_cs_fear += delta_cs
            else:
                self.w_cs_no += delta_cs

            # Clip individual weights (symmetric CS caps -> both capped at w_cs_fear_max)
            self.w_cs_fear = min(self.w_cs_fear, self.w_cs_fear_max)
            self.w_cs_no = min(self.w_cs_no, self.w_cs_fear_max)

            # Clip by total channel sum (same as events)
            total_cs = self.w_cs_fear + self.w_cs_no
            if total_cs > self.wmax:
                self.w_cs_fear *= self.wmax / total_cs
                self.w_cs_no *= self.wmax / total_cs

            # Consolidation budget (freeze once permanent)
            if self.consolidate_and_reset and not self.cs_permanent:
                self.cs_cons_budget += raw_budget_cs

    # ---------------- Plasticity & consolidation helpers (NEW) ----------------

    def _apply_lability(self, act_dict: Dict[int, float], cs_activation: float = 0.0):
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

        This allows the reconsolidation mechanism to work:
        - E0 is strongly retrieved during extinction (via links or direct)
        - Strong retrieval triggers lability → E0's phi increases
        - E0 can now learn (w_no increases) during extinction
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

        # --- CS pathway lability (uses cs_phi_min) ---
        if self.cs_pathway_enabled and self.cs_permanent:
            # Phase-gated eligibility (same rule as events)
            if self.cs_born_phase >= 0 and self.cs_born_phase < self.current_phase:
                if cs_activation >= self.lability_threshold:
                    boost = self.lability_strength * cs_activation * (self.phi_init - self.cs_phi_min)
                    self.cs_phi = min(1.0, self.cs_phi + boost)
                    self.cs_labile = True
                    self.cs_lability_step = self.global_step
                elif self.cs_labile:
                    self.cs_phi = max(self.cs_phi_min, self.cs_phi - self.lability_decay)
                    if self.cs_phi <= self.cs_phi_min + 1e-6:
                        self.cs_labile = False

    def _update_plasticities(self, act_dict: Dict[int, float], cs_activation: float = 0.0):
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

        # --- CS pathway plasticity (uses cs_phi_min —> "slower" thalamic route) ---
        if self.cs_pathway_enabled:
            if self.lability_enabled and self.cs_permanent:
                pass  # Handled by _apply_lability
            else:
                if cs_activation > self.phi_recovery_act_thresh:
                    self.cs_phi = max(self.cs_phi_min,
                                     self.cs_phi * (1.0 - self.phi_decay_use * cs_activation))
                else:
                    self.cs_phi = min(1.0, self.cs_phi + self.phi_recovery)

    def _apply_weight_decay(self):
        """Slow episodic weight decay for consolidated events (Direction A+B).
        Applied during silence only. US-bearing events decay slower (traumatic durability).
        CS pathway does NOT decay and plays the "permanent fear" background signal.
        """
        if self.w_decay_rate <= 0 and self.w_decay_rate_us <= 0:
            return
        for ev in self.events:
            if not ev.permanent:
                continue
            has_us = len(ev.neurons & self.us_pool) > 0
            rate = self.w_decay_rate_us if has_us else self.w_decay_rate
            if rate > 0:
                ev.w_fear *= (1.0 - rate)
                ev.w_no *= (1.0 - rate)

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

    def _check_consolidate_and_reset(self) -> Tuple[List[int], List[int], bool]:
        """
        Promote events whose budget reached threshold to permanent.
        Remove non-permanent events that exceed virgin_reset_time.
        Returns (consolidated_now, removed_now, cs_consolidated_now).
        """
        consolidated_now: List[int] = []
        removed_now: List[int] = []

        if not self.consolidate_and_reset:
            return consolidated_now, removed_now, False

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

        # --- CS pathway consolidation (no virgin reset as CS is "persistent") ---
        cs_consolidated_now = False
        if self.cs_pathway_enabled:
            if (not self.cs_permanent) and (self.cs_cons_budget >= self.min_consolidation_budget):
                self.cs_permanent = True
                self.cs_phi = self.cs_phi_min  # Metaplastic protection (thalamic is slower than cortical)
                cs_consolidated_now = True

        return consolidated_now, removed_now, cs_consolidated_now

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
        self._event_in_use = allocated_ev.id if allocated_ev is not None else None
        was_in_fear = self.in_fear   # response on the last external step before this one

        # Retrieval / links / tags
        act_base, overlaps, winner_id, winner_overlap = self.get_activations(cue)
        act_linked, link_bonus = self.augment_with_links(act_base)

        # US vote and safety vote of this recall (the event allocated on this step included). These two votes decide
        # the step: the No-US bump, graded inhibition, and the No-US neurons of the next cue.
        us_vote_post, no_us_vote_post = self._votes_us_vs_no(act_linked)
        # The expectation of the US leaves out the event allocated on this very step
        act_for_expect = {
            eid: a for eid, a in act_linked.items()
            if next(e for e in self.events if e.id == eid).born < step_index
        }
        us_vote, no_us_vote = self._votes_us_vs_no(act_for_expect)
        expected_us = (us_vote - no_us_vote) > self.us_expect_margin
        self.last_us_vote = us_vote_post
        self.last_no_us_vote = no_us_vote_post
        self.last_expected_us = expected_us

        # Graded inhibition applies on a trial without the US where the safety vote leads (a tie counts as a lead)
        safety_leads = (self.no_us_rule in GRADED_RULES and (not is_silence) and (not us_present)
                        and no_us_vote_post >= us_vote_post)
        recalled_again = False
        if self.no_us_rule == "graded" and safety_leads and no_us_vote_post > 0.0:
            # The No-US neurons that the events recall join the cue, and the events are recalled again. From here on,
            # every event acts and learns with this second activation. The event allocated on this step was written
            # from the original cue and keeps its neurons.
            act_base, overlaps, winner_id, winner_overlap = self.get_activations(set(cue) | set(self.NoUS_marker))
            act_linked, link_bonus = self.augment_with_links(act_base)
            recalled_again = True
        us_vote_recalled, no_us_vote_recalled = (self._votes_us_vs_no(act_linked) if recalled_again
                                                 else (us_vote_post, no_us_vote_post))

        if winner_id is not None:
            for ev in self.events:
                if ev.id == winner_id:
                    ev.win_count += 1
                    break

        self.update_tags(act_linked)

        # --- CS pathway activation ---
        cs_activation = self.get_cs_activation(cue) if self.cs_pathway_enabled else 0.0

        # Only form co-activity links during silence rehearsal (offline replay).
        # Inter-event links map to co-allocation/replay-based linking,
        # which is explicitly offline.  Online experience updates
        # event weights (Hebbian E-LTP) but does NOT create inter-event links.
        # NOTE: Use act_base (raw overlap) for link formation, not act_linked.
        # With norm_mode="none", act_linked includes unbounded link bonuses which
        # would create a feedback loop (bonus→bigger acts→stronger links→bigger bonus).
        # Link formation should reflect direct co-activation by the cue (Hebbian).
        act_for_links = act_base if self.norm_mode == "none" else act_linked
        if is_silence and rehearsal_target_id is not None:
            self.form_links_from_coactivity(act_for_links)

        # > NEW: Form sequential links during rehearsal
        if is_silence and rehearsal_target_id is not None:
            if self.previous_rehearsal_id is not None and self.previous_rehearsal_id != rehearsal_target_id:
                # Link current rehearsal target with the previous one
                current_act = act_for_links.get(rehearsal_target_id, 0.0)
                if current_act > 0.0:  # Only form link if current event is actually retrieved
                    self.form_sequential_link(rehearsal_target_id, self.previous_rehearsal_id, current_act)
            # Update for next step
            self.previous_rehearsal_id = rehearsal_target_id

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
                    if self.no_us_rule == "fixed":
                        if no_us_vote_post > us_vote_post:
                            noUS_bump += self.w_NoUS_to_N
                    elif (not us_present) and no_us_vote_post >= us_vote_post:
                        if self.no_us_rule in GRADED_RULES:
                            # the teaching bump has the fixed size of the main text; no safety recalled, no bump
                            # (with no_us_teaching="fear" the bump is set below, from the input to Fear at the CS)
                            if self.no_us_teaching == "fixed":
                                noUS_bump += self.w_NoUS_to_N if no_us_vote_post > 0 else 0.0
                        else:
                            noUS_bump += self.no_us_gain * no_us_vote_post
            elif is_silence and self.noUS_on_silence:
                # During silence, only internal detection makes sense
                if no_us_vote_post > us_vote_post:
                    noUS_bump += self.w_NoUS_to_N

        # --- Apply lability BEFORE learning (so boosted phi is used) ---
        # Phase-based eligibility ensures only past events can become labile
        # Only apply during external trials (not silence/rehearsal)
        if not is_silence:
            self._apply_lability(act_linked, cs_activation=cs_activation)

        # Filter newborns for outcome computation (they haven't learned yet) (similar to US expectations)
        # Note: act_for_expect already does this filtering, so we can reuse the pattern
        act_for_outcome = {
            eid: a for eid, a in act_linked.items()
            if next(e for e in self.events if e.id == eid).born < step_index
        }
        if len(act_for_outcome) > 0:
            if self.norm_mode != "none":
                # Renormalize after filtering newborns (softmax/divisive need sum=1)
                total = sum(act_for_outcome.values()) + 1e-12
                act_for_outcome = {k: v/total for k, v in act_for_outcome.items()}
            # norm_mode="none": keep raw overlaps, no renormalization needed
        else:
            act_for_outcome = act_linked  # fallback if ALL are newborns
        # Outcomes & learning
        eta = self.eta_imag if is_silence else self.eta_ext
        cs_fear_drive = cs_activation * self.w_cs_fear if self.cs_pathway_enabled else 0.0
        cs_no_drive = cs_activation * self.w_cs_no if self.cs_pathway_enabled else 0.0
        # Graded inhibition: the safety vote leads on a trial without the US, so the recalled safety inhibits Fear
        no_us_shares = act_linked if safety_leads else None
        if (self.no_us_rule in GRADED_RULES and self.no_us_teaching == "fear" and self.noUS_drive_to_NoFear
                and (not is_silence) and self.noUS_on_external and (not us_present)
                and (us_vote_post + no_us_vote_post) > 0.0):
            # The shock was expected as much as Fear was driven at the CS. When it is omitted, the bump that teaches
            # No-Fear has that size: the input to Fear at the CS, after the inhibition by the recalled safety.
            _, _, at_cs = self.settle_outcomes(act_for_outcome, us_present,
                                               noUS_bump_to_N=0.0,
                                               cs_fear_drive=cs_fear_drive,
                                               cs_no_drive=cs_no_drive, no_us_shares=no_us_shares)
            noUS_bump = at_cs["I_F"] + at_cs["sum_EF"]
        F, N, breakdown = self.settle_outcomes(act_for_outcome, us_present,
                                               noUS_bump_to_N=noUS_bump,
                                               cs_fear_drive=cs_fear_drive,
                                               cs_no_drive=cs_no_drive, no_us_shares=no_us_shares)
        outcome = "Fear" if F > N else "No-Fear"
        outcome_learned, F_learned, N_learned = outcome, F, N
        if self.no_us_rule in GRADED_RULES and noUS_bump != 0.0:
            # The competition with the No-US bump decides what is learned; the response is settled without it
            F, N, breakdown = self.settle_outcomes(act_for_outcome, us_present,
                                                   noUS_bump_to_N=0.0,
                                                   cs_fear_drive=cs_fear_drive,
                                                   cs_no_drive=cs_no_drive, no_us_shares=no_us_shares)
            outcome = "Fear" if F > N else "No-Fear"

        # Only learn during external trials or active rehearsal
        # Non-rehearsal silence is "quiet" - no learning, just time advancing
        if not is_silence or rehearsal_target_id is not None:
            self.hebbian_update(act_linked, outcome_learned, eta, cs_activation=cs_activation)

        # --- NEW: evolve φ and apply consolidation/reset policy ---
        self._update_plasticities(act_linked, cs_activation=cs_activation)
        consolidated_now, removed_now, cs_consolidated_now = self._check_consolidate_and_reset()

        # --- Slow weight decay during silence ---
        if is_silence:
            self._apply_weight_decay()

        ## For logging
        event_weights = {e.id: {'w_fear': round(e.w_fear, 3), 'w_no': round(e.w_no, 3)}
                for e in self.events}

        #  No‑US feature creation arming (external stream only):
        #  Arm for NEXT step to CREATE No-US features when US is expected but absent
        #  OR when NoUS detection is already active (safety signal persists within session)
        #  (This is separate from applying δN, which happens whenever No-US memories are active)
        if (not is_silence) and self.noUS_on_external:
            if us_present:
                # US arrived → disarm (don't create No-US features)
                self.nous_bump_armed = False
            else:
                # US absent → arm if expected OR if NoUS bump is currently firing
                # Once NoUS is detected, it stays in the cue so new events inherit it
                bump_firing = (no_us_vote_post > us_vote_post)
                if self.no_us_needs_surprise:
                    bump_firing = bump_firing and self.nous_bump_armed
                self.nous_bump_armed = expected_us or bump_firing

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

            # CS pathway diagnostics
            cs_activation=round(cs_activation, 3) if self.cs_pathway_enabled else None,
            cs_fear_drive=round(breakdown.get("cs_fear_drive", 0), 3) if self.cs_pathway_enabled else None,
            cs_no_drive=round(breakdown.get("cs_no_drive", 0), 3) if self.cs_pathway_enabled else None,
            w_cs_fear=round(self.w_cs_fear, 3) if self.cs_pathway_enabled else None,
            w_cs_no=round(self.w_cs_no, 3) if self.cs_pathway_enabled else None,
            cs_phi=round(self.cs_phi, 3) if self.cs_pathway_enabled else None,
            cs_permanent=self.cs_permanent if self.cs_pathway_enabled else None,
            cs_cons_budget=round(self.cs_cons_budget, 3) if self.cs_pathway_enabled else None,
            cs_consolidated_now=cs_consolidated_now if self.cs_pathway_enabled else None,
            cs_labile=self.cs_labile if (self.cs_pathway_enabled and self.lability_enabled) else None,

            # Revision (unrounded)
            input_difference=(breakdown["I_F"] + breakdown["sum_EF"]) - (breakdown["I_N"] + breakdown["sum_EN"]),
            us_vote_raw=us_vote_post,
            no_us_vote_raw=no_us_vote_post,
            recalled_again=recalled_again,            # graded inhibition: the events were recalled a second time
            us_vote_recalled=us_vote_recalled,        # the two votes after that second recall (equal to the two
            no_us_vote_recalled=no_us_vote_recalled,  # votes above when there is none)
            inhibited_fraction=breakdown["inhibited_fraction"],
            F_learned=F_learned, N_learned=N_learned,   # competition that decides what is learned
            links={i: dict(d) for i, d in self.links.items()},
        ))
        if not is_silence:
            self.in_fear = (outcome == "Fear")

        # --- Explorations of appendix part 5 (off by default); both act after the step, so they show from the next row ---
        if (self.outcome_in_trial_event and (not is_silence) and (not us_present) and self.nous_features
                and self.nous_bump_armed and allocated):
            # no shock, and the No-US neurons are armed for the next cue: the event written on this trial takes them
            # (No-US neurons that only joined the cue for the second recall of this trial do not count)
            ev = next((e for e in self.events if e.born == step_index), None)
            if ev is not None:
                ev.neurons |= set(self.NoUS_marker)
        if self.trial_links:
            if is_silence:
                self._previous_event_in_use = None      # a silence breaks the succession of trials
            else:
                alive = {e.id for e in self.events}
                cur, prev = self._event_in_use, self._previous_event_in_use
                if was_in_fear and prev is not None and prev != cur and prev in alive and cur in alive:
                    i, j = (prev, cur) if prev < cur else (cur, prev)      # older -> newer
                    self.links.setdefault(i, {})
                    self.links[i][j] = self.links[i].get(j, 0.0) + self.link_alpha * act_linked.get(cur, 0.0)
                self._previous_event_in_use = cur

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

    def cs_pathway_state(self) -> Dict:
        """Return current CS pathway state as a dictionary."""
        if not self.cs_pathway_enabled:
            return {"cs_pathway_enabled": False}
        return {
            "cs_pathway_enabled": True,
            "w_cs_fear": round(self.w_cs_fear, 3),
            "w_cs_no": round(self.w_cs_no, 3),
            "cs_phi": round(self.cs_phi, 3),
            "cs_cons_budget": round(self.cs_cons_budget, 3),
            "cs_permanent": self.cs_permanent,
            "cs_labile": self.cs_labile,
            "cs_born_phase": self.cs_born_phase,
        }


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


def build_schedule_spontaneous_recovery(delay_after_extinction: int = 20,
                                        test_context: str = "B") -> List[StepSpec]:
    """
    Build spontaneous recovery schedule.

    Spontaneous recovery: fear returns after delay, even in extinction context.
    - Short delay (e.g., 20 steps): Test in B -> No-Fear (extinction holds)
    - Long delay (e.g., 200 steps): Test in B -> Fear returns (spontaneous recovery)

    This is distinct from Renewal, which requires returning to context A.

    Parameters:
    - delay_after_extinction: Number of silence steps after extinction (VARIABLE)
    - test_context: Context for final test (default "B" = extinction context)
    """
    steps: List[StepSpec] = []

    # Acquisition in Context A with CS+US (8 trials)
    for _ in range(8):
        steps.append(StepSpec(role="External", tag="Acquisition A \n(CS+US)",
                              cs=True, ctx_label="A", us_present=True))

    # Post-acquisition silence (20 steps)
    for _ in range(20):
        steps.append(StepSpec(role="Silence", tag="Silence"))

    # Extinction in Context B, CS-only (12 trials)
    for _ in range(12):
        steps.append(StepSpec(role="External", tag="Extinction B \n(CS-only)",
                              cs=True, ctx_label="B", us_present=False))

    # VARIABLE delay after extinction
    for _ in range(delay_after_extinction):
        steps.append(StepSpec(role="Silence", tag="Delay"))

    # Test trial in extinction context (B by default)
    steps.append(StepSpec(role="External", tag=f"Test {test_context} \n(CS-only)",
                          cs=True, ctx_label=test_context, us_present=False))

    return steps


# ================================================================================
#  REALISTIC SCHEDULE BUILDERS (overnight gaps between experimental days)
# ================================================================================

def build_schedule_standard_real(overnight_gap=100, n_ext=12) -> List[StepSpec]:
    """Standard schedule with realistic overnight gaps."""
    steps: List[StepSpec] = []
    for _ in range(8):
        steps.append(StepSpec(role="External", tag="Acquisition A \n(CS+US)",
                              cs=True, ctx_label="A", us_present=True))
    for _ in range(overnight_gap):
        steps.append(StepSpec(role="Silence", tag="Night1"))
    for _ in range(n_ext):
        steps.append(StepSpec(role="External", tag="Extinction B \n(CS-only)",
                              cs=True, ctx_label="B", us_present=False))
    for _ in range(overnight_gap):
        steps.append(StepSpec(role="Silence", tag="Night2"))
    for _ in range(3):
        steps.append(StepSpec(role="External", tag="Renewal A \n(CS-only)",
                              cs=True, ctx_label="A", us_present=False))
    return steps


def build_schedule_sr_real(overnight_gap=100, sr_delay=5,
                           consolidation_silence=30, n_ext=12) -> List[StepSpec]:
    """Corrected SR schedule with realistic overnight gaps."""
    steps: List[StepSpec] = []
    for _ in range(8):
        steps.append(StepSpec(role="External", tag="Acquisition A \n(CS+US)",
                              cs=True, ctx_label="A", us_present=True))
    for _ in range(overnight_gap):
        steps.append(StepSpec(role="Silence", tag="Night1"))
    for _ in range(n_ext):
        steps.append(StepSpec(role="External", tag="Extinction B \n(CS-only)",
                              cs=True, ctx_label="B", us_present=False))
    for _ in range(consolidation_silence):
        steps.append(StepSpec(role="Silence", tag="Consolidation"))
    for _ in range(sr_delay):
        steps.append(StepSpec(role="Silence", tag="SR_Delay"))
    steps.append(StepSpec(role="External", tag="Test B \n(CS-only)",
                          cs=True, ctx_label="B", us_present=False))
    return steps


def build_schedule_original_monfils_real(overnight_gap=100, delay_steps=15, n_ext=12, n_retrieval=3) -> List[StepSpec]:
    """Original Monfils 2009 Exp 2 schedule: retrieval in B (extinction context).

    Monfils et al. 2009 (Science) renewal experiment:
      Day 1: Conditioning in A (CS+US)
      Day 2: Retrieval in B (1 CS-only), delay, Extinction in B (CS-only)
      Day 3+: Renewal test in A (CS-only)

    Key: retrieval is in the SAME context as extinction (B), not in A.
    """
    steps: List[StepSpec] = []
    for _ in range(8):
        steps.append(StepSpec(role="External", tag="Acquisition A \n(CS+US)",
                              cs=True, ctx_label="A", us_present=True))
    for _ in range(overnight_gap):
        steps.append(StepSpec(role="Silence", tag="Night1"))
    for _ in range(n_retrieval):   # CS presentations of the retrieval session (3 in the 16 tests; see appendix part 5)
        steps.append(StepSpec(role="External", tag="Retrieval B \n(CS-only)",
                              cs=True, ctx_label="B", us_present=False))
    for _ in range(delay_steps):
        steps.append(StepSpec(role="Silence", tag="Silence"))
    for _ in range(n_ext):
        steps.append(StepSpec(role="External", tag="Extinction B \n(CS-only)",
                              cs=True, ctx_label="B", us_present=False))
    for _ in range(overnight_gap):
        steps.append(StepSpec(role="Silence", tag="Night2"))
    for _ in range(2):
        steps.append(StepSpec(role="External", tag="Renewal A \n(CS-only)",
                              cs=True, ctx_label="A", us_present=False))
    return steps


# ================================================================================
#  TEST HARNESS FOR REALISTIC SCHEDULES
# ================================================================================

PHENOMENON_NAMES = [
    "Acquisition",      # 0: F > N
    "Extinction",       # 1: N > F
    "Renewal",          # 2: F > N
    "SR_short",         # 3: N > F
    "SR_long",          # 4: F > N
    "OMonfils_short",   # 5: N > F  (retrieval in B : original Monfils 2009)
    "OMonfils_long",    # 6: F > N  (retrieval in B : original Monfils 2009)
]

FEAR_EXPECTED = [True, False, True, False, True, False, True]

NUM_PHENOM = len(PHENOMENON_NAMES)


def real_base_config(**overrides) -> dict:
    """Base configuration"""
    cfg = dict(
        n_cs=256, k_cs=32, n_ctx=256, k_ctx=32,
        n_time=100000, k_time=40,
        n_us=256, k_us=32, n_sil=256, k_sil=32,
        n_nous=256, k_nous=32, ctx_overlap=0.30,
        norm_mode="softmax", beta=4.0, overlap_mode="weighted",
        w_cs=1.0, w_ctx=1.0, w_time=0.3, w_us=1.0,
        noUS_in_overlap_weight=1.0,
        link_alpha=0.12, link_gamma=1.0, coact_thresh=0.12,
        tag_gain=0.8, tag_decay=0.9, tag_update_thresh=0.05,
        eta_ext=0.3, eta_imag=0.08, wmax=2.5,
        w_fear_max=1.6, w_no_max=1.6,
        b_F=0.15, b_N=0.25, g=0.8, w_USF=2.5,
        mutual_inhibition=True, tau_merge=0.80,
        allocate_on_silence=False, rehearsal_sample_frac=0.25,
        max_rehearsal_streak=10,
        noUS_features=True, noUS_drive_to_NoFear=True,
        w_NoUS_to_N=2.0, noUS_on_external=True, noUS_on_silence=False,
        novelty_modulated=True, phi_init=1.0, phi_min=0.05,
        phi_decay_use=0.03, phi_recovery=0.0,
        consolidate_and_reset=True, min_consolidation_budget=1.0,
        virgin_reset_time=20, lability_enabled=False,
        cs_pathway_enabled=True,
        w_cs_fear_max=None,
        cs_phi_min=None,              # None = use phi_min (backward compat)
        # Slow episodic decay (Direction A+B)
        w_decay_rate=0.0,
        w_decay_rate_us=0.0,
    )
    cfg.update(overrides)
    return cfg


def _extract_FN(logs, tag_pattern, use_first=True):
    """Extract F and N from logs matching tag_pattern."""
    rows = logs[logs['tag'].str.contains(tag_pattern, na=False)]
    if len(rows) == 0:
        return float('nan'), float('nan')
    row = rows.iloc[0] if use_first else rows.iloc[-1]
    return float(row['F']), float(row['N'])


def evaluate_all_real(cfg, seed=101, overnight_gap=100,
                      sr_short_delay=5, sr_long_delay=150,
                      monfils_short_delay=10, monfils_long_delay=50,
                      consolidation_silence=30, n_ext=12):
    """Run 5 schedules using realistic builders, evaluate all 7 phenomena.

    NOTE: These defaults are for quick testing. The paper config uses
    sr_long_delay=1500, consolidation_silence=100, n_ext=50. In any case:
    paper_tables.ipynb EVAL_KW should contain the authoritative values used in the paper.
    """
    F_vals = [0.0] * NUM_PHENOM
    N_vals = [0.0] * NUM_PHENOM

    # Schedule 1: Standard (Acq + Ext + Renewal)
    np.random.seed(seed)
    m = RAM_Hebb_V16_Tape(**cfg)
    m.run_schedule(build_schedule_standard_real(overnight_gap=overnight_gap, n_ext=n_ext))
    lg = pd.DataFrame(m.logs)
    F_vals[0], N_vals[0] = _extract_FN(lg, 'Acquisition', use_first=False)
    F_vals[1], N_vals[1] = _extract_FN(lg, 'Extinction', use_first=False)
    F_vals[2], N_vals[2] = _extract_FN(lg, 'Renewal', use_first=True)

    # Schedule 2: SR short
    np.random.seed(seed)
    m = RAM_Hebb_V16_Tape(**cfg)
    m.run_schedule(build_schedule_sr_real(overnight_gap=overnight_gap,
                                          sr_delay=sr_short_delay,
                                          consolidation_silence=consolidation_silence, n_ext=n_ext))
    lg = pd.DataFrame(m.logs)
    F_vals[3], N_vals[3] = _extract_FN(lg, 'Test', use_first=True)

    # Schedule 3: SR long
    np.random.seed(seed)
    m = RAM_Hebb_V16_Tape(**cfg)
    m.run_schedule(build_schedule_sr_real(overnight_gap=overnight_gap,
                                          sr_delay=sr_long_delay,
                                          consolidation_silence=consolidation_silence, n_ext=n_ext))
    lg = pd.DataFrame(m.logs)
    F_vals[4], N_vals[4] = _extract_FN(lg, 'Test', use_first=True)

    # Schedule 4: Original Monfils short (retrieval in B: Monfils 2009)
    np.random.seed(seed)
    m = RAM_Hebb_V16_Tape(**cfg)
    m.run_schedule(build_schedule_original_monfils_real(overnight_gap=overnight_gap,
                                                        delay_steps=monfils_short_delay, n_ext=n_ext))
    lg = pd.DataFrame(m.logs)
    F_vals[5], N_vals[5] = _extract_FN(lg, 'Renewal', use_first=True)

    # Schedule 5: Original Monfils long (retrieval in B: Monfils 2009)
    np.random.seed(seed)
    m = RAM_Hebb_V16_Tape(**cfg)
    m.run_schedule(build_schedule_original_monfils_real(overnight_gap=overnight_gap,
                                                        delay_steps=monfils_long_delay, n_ext=n_ext))
    lg = pd.DataFrame(m.logs)
    F_vals[6], N_vals[6] = _extract_FN(lg, 'Renewal', use_first=True)

    # Compute margins and pass/fail
    margins = [0.0] * NUM_PHENOM
    pass_fail = [False] * NUM_PHENOM
    for i in range(NUM_PHENOM):
        if FEAR_EXPECTED[i]:
            margins[i] = F_vals[i] - N_vals[i]
        else:
            margins[i] = N_vals[i] - F_vals[i]
        pass_fail[i] = margins[i] > 0

    n_pass = sum(pass_fail)
    all_pass = (n_pass == NUM_PHENOM)
    passing_margins = [m for m, p in zip(margins, pass_fail) if p]
    min_margin = min(passing_margins) if passing_margins else 0.0

    return {
        'pass_fail': pass_fail, 'margins': margins,
        'F_vals': F_vals, 'N_vals': N_vals,
        'n_pass': n_pass, 'all_pass': all_pass,
        'min_margin': min_margin,
    }


def print_eval(result, label=""):
    """Pretty-print evaluation results."""
    pf = result['pass_fail']
    F = result['F_vals']
    N = result['N_vals']
    margins = result['margins']
    n = len(pf)
    header = f"  {label}" if label else ""
    print(f"\n{'='*72}")
    print(f"  {n}-Phenomenon Evaluation (Realistic Schedules){header}")
    print(f"{'='*72}")
    print(f"  {'#':<3} {'Phenomenon':<18} {'Expected':<10} {'F':>7} {'N':>7} {'Margin':>8} {'Pass':>5}")
    print(f"  {'-'*64}")
    for i in range(n):
        expected = "F > N" if FEAR_EXPECTED[i] else "N > F"
        pf_str = "  Y" if pf[i] else " *N"
        print(f"  {i:<3} {PHENOMENON_NAMES[i]:<18} {expected:<10} {F[i]:>7.3f} {N[i]:>7.3f} {margins[i]:>+8.3f} {pf_str}")
    print(f"  {'-'*64}")
    print(f"  Total: {result['n_pass']}/{n}  |  All pass: {result['all_pass']}  |  Min margin: {result['min_margin']:.3f}")
    # Grouped summary (5 tests: 3 core + SR + Monfils-B)
    g = group_phenomena(result)
    gp_str = " ".join(("Y" if p else "N") for p in g['pass_fail'])
    print(f"  Grouped ({NUM_GROUPED} tests): {g['n_pass']}/{NUM_GROUPED} [{gp_str}]  |  Min margin: {g['min_margin']:.3f}")


GROUPED_NAMES = ["Acq", "Ext", "Renewal", "SR", "Monfils-B"]
NUM_GROUPED = 5


def group_phenomena(result):
    """Group 7 phenomena into 5 tests (SR and Monfils as experiments).

    Tests 0-2: Acq, Ext, Renewal (individual)
    Test 3: SR experiment (pass iff BOTH phenom 3 AND 4 pass)
    Test 4: Monfils-B experiment (pass iff BOTH phenom 5 AND 6 pass)
    """
    pf = result['pass_fail']
    margins = result['margins']
    grouped_pass = list(pf[:3]) + [pf[3] and pf[4], pf[5] and pf[6]]
    grouped_margins = list(margins[:3]) + [
        min(margins[3], margins[4]),   # worst of short/long
        min(margins[5], margins[6]),   # worst of short/long
    ]
    n_pass = sum(grouped_pass)
    passing_margins = [m for m, p in zip(grouped_margins, grouped_pass) if p]
    return {
        'names': GROUPED_NAMES,
        'pass_fail': grouped_pass,
        'margins': grouped_margins,
        'n_pass': n_pass,
        'all_pass': n_pass == NUM_GROUPED,
        'min_margin': min(passing_margins) if passing_margins else float('-inf'),
    }


def run_diagnostic(cfg, seed, overnight_gap, monfils_short_delay, monfils_long_delay,
                   sr_short_delay, sr_long_delay, consolidation_silence=30):
    """Overlap analysis: E0 vs extinction (Monfils) and E1 vs test (SR)."""
    k_time = cfg.get('k_time', 40)
    print(f"\n{'='*72}")
    print(f"  Diagnostic: Overlap Analysis (k_time={k_time})")
    print(f"{'='*72}")

    print(f"\n  --- Monfils: E0 temporal overlap with extinction ---")
    for delay, label in [(monfils_short_delay, "short"), (monfils_long_delay, "long")]:
        np.random.seed(seed)
        m = RAM_Hebb_V16_Tape(**cfg)
        m.run_schedule(build_schedule_original_monfils_real(overnight_gap=overnight_gap,
                                                             delay_steps=delay))
        lg = pd.DataFrame(m.logs)
        ext_rows = lg[lg['tag'].str.contains('Extinction', na=False)]
        ret_rows = lg[lg['tag'].str.contains('Retrieval', na=False)]
        if len(ext_rows) == 0:
            print(f"    Monfils {label}: No extinction rows"); continue
        first_ext = int(ext_rows.iloc[0]['trial'])
        first_ret = int(ret_rows.iloc[0]['trial']) if len(ret_rows) > 0 else -1
        e0_overlap = max(0, k_time - first_ext)
        print(f"    Monfils {label} (delay={delay}):")
        print(f"      Retrieval at step {first_ret}, Extinction at step {first_ext}")
        print(f"      E0 time overlap with first ext: {e0_overlap}/{k_time}")
        print(f"      Events: {len(m.events)}")
        for ev in m.events:
            has_us = len(ev.neurons & m.us_pool) > 0
            has_nous = m.nous_features and len(ev.neurons & m.nous_pool) > 0
            print(f"        E{ev.id}: born={ev.born} perm={ev.permanent} "
                  f"w_fear={ev.w_fear:.3f} w_no={ev.w_no:.3f} "
                  f"US={'Y' if has_us else 'N'} NoUS={'Y' if has_nous else 'N'}")

    print(f"\n  --- SR: E1 temporal overlap with test ---")
    for delay, label in [(sr_short_delay, "short"), (sr_long_delay, "long")]:
        np.random.seed(seed)
        m = RAM_Hebb_V16_Tape(**cfg)
        m.run_schedule(build_schedule_sr_real(overnight_gap=overnight_gap,
                                              sr_delay=delay,
                                              consolidation_silence=consolidation_silence))
        lg = pd.DataFrame(m.logs)
        test_rows = lg[lg['tag'].str.contains('Test', na=False)]
        ext_rows = lg[lg['tag'].str.contains('Extinction', na=False)]
        if len(test_rows) == 0 or len(ext_rows) == 0:
            print(f"    SR {label}: Missing rows"); continue
        test_step = int(test_rows.iloc[0]['trial'])
        first_ext = int(ext_rows.iloc[0]['trial'])
        e1_overlap = max(0, k_time - (test_step - first_ext))
        print(f"    SR {label} (delay={delay}):")
        print(f"      First ext at step {first_ext}, test at step {test_step}")
        print(f"      E1 time overlap with test: {e1_overlap}/{k_time}")
        print(f"      Events: {len(m.events)}")
        for ev in m.events:
            ev_time = ev.neurons & m.time_pool
            test_time = m.Tape.get(test_step)
            time_overlap = len(ev_time & test_time)
            has_us = len(ev.neurons & m.us_pool) > 0
            has_nous = m.nous_features and len(ev.neurons & m.nous_pool) > 0
            print(f"        E{ev.id}: born={ev.born} perm={ev.permanent} "
                  f"w_fear={ev.w_fear:.3f} w_no={ev.w_no:.3f} "
                  f"time_overlap={time_overlap}/{k_time} "
                  f"US={'Y' if has_us else 'N'} NoUS={'Y' if has_nous else 'N'}")


# ================================================================================
#  MAIN
# ================================================================================

# ================================================================================
#  REVISION: appendix "Other Forms of Recovery from Extinction"
# ================================================================================

def build_schedule_renewal_design_real(acq_ctx="A", ext_ctx="B", test_ctx="A", overnight_gap=100,
                                       n_ext=50, test_delay=0, n_test=3) -> List[StepSpec]:
    """Renewal design XYZ: acquisition in X, night, extinction in Y, night, optional delay, test in Z."""
    steps: List[StepSpec] = []
    for _ in range(8):
        steps.append(StepSpec(role="External", tag=f"Acquisition {acq_ctx}", cs=True, ctx_label=acq_ctx, us_present=True))
    for _ in range(overnight_gap):
        steps.append(StepSpec(role="Silence", tag="Night1"))
    for _ in range(n_ext):
        steps.append(StepSpec(role="External", tag=f"Extinction {ext_ctx}", cs=True, ctx_label=ext_ctx, us_present=False))
    for _ in range(overnight_gap):
        steps.append(StepSpec(role="Silence", tag="Night2"))
    for _ in range(test_delay):
        steps.append(StepSpec(role="Silence", tag="SR_Delay"))
    for _ in range(n_test):
        steps.append(StepSpec(role="External", tag=f"Test {test_ctx}", cs=True, ctx_label=test_ctx, us_present=False))
    return steps


def build_schedule_reinstatement_real(us_ctx="B", n_us=5, overnight_gap=100, n_ext=50, n_test=3) -> List[StepSpec]:
    """Acquisition in A, extinction in B, then n_us shocks alone in us_ctx, a night, and the test in B."""
    steps = build_schedule_renewal_design_real("A", "B", "B", overnight_gap=overnight_gap, n_ext=n_ext, n_test=0)
    for _ in range(n_us):
        steps.append(StepSpec(role="External", tag=f"USalone {us_ctx}", cs=False, ctx_label=us_ctx, us_present=True))
    for _ in range(overnight_gap):
        steps.append(StepSpec(role="Silence", tag="Night3"))
    for _ in range(n_test):
        steps.append(StepSpec(role="External", tag="Test B", cs=True, ctx_label="B", us_present=False))
    return steps


def extension_schedules(overnight_gap=100, n_ext=50, sr_short_delay=5, sr_long_delay=1500,
                        monfils_short_delay=10, monfils_long_delay=50, consolidation_silence=100,
                        retrieval_presentations=3):
    """name -> (steps, uses context C, expected response, tag of the scored trial, 'first' | 'last').
    The seven main-text tests use the main-text builders; the others draw a third context C."""
    std = build_schedule_standard_real(overnight_gap=overnight_gap, n_ext=n_ext)
    sch = {
        'Acq': (std, False, 'Fear', 'Acquisition', 'last'),
        'Ext': (std, False, 'No-Fear', 'Extinction', 'last'),
        'Renewal': (std, False, 'Fear', 'Renewal', 'first'),
    }
    for nm, d, exp in [('SR short', sr_short_delay, 'No-Fear'), ('SR long', sr_long_delay, 'Fear')]:
        sch[nm] = (build_schedule_sr_real(overnight_gap=overnight_gap, sr_delay=d,
                                          consolidation_silence=consolidation_silence, n_ext=n_ext),
                   False, exp, 'Test', 'first')
    for nm, d, exp in [('MS short', monfils_short_delay, 'No-Fear'), ('MS long', monfils_long_delay, 'Fear')]:
        sch[nm] = (build_schedule_original_monfils_real(overnight_gap=overnight_gap, delay_steps=d, n_ext=n_ext,
                                                        n_retrieval=retrieval_presentations),
                   False, exp, 'Renewal', 'first')
    for nm, exp in [('ABA', 'Fear'), ('ABB', 'No-Fear'), ('ABC', 'Fear'), ('AAB', 'Fear'), ('AAA', 'No-Fear')]:
        sch[nm] = (build_schedule_renewal_design_real(nm[0], nm[1], nm[2], overnight_gap=overnight_gap, n_ext=n_ext),
                   True, exp, 'Test', 'first')
    for nm, ctx, n, exp in [('reinst_B5', 'B', 5, 'Fear'), ('reinst_A5', 'A', 5, 'No-Fear'),
                            ('reinst_A3', 'A', 3, 'No-Fear'), ('reinst_ctrl', 'B', 0, 'No-Fear')]:
        sch[nm] = (build_schedule_reinstatement_real(ctx, n, overnight_gap=overnight_gap, n_ext=n_ext),
                   True, exp, 'Test', 'first')
    return sch


MAIN_TEXT_CONFIG = dict(beta=1, link_alpha=0.30, k_time=40, w_time=0.3, tau_merge=0.80, b_N=0.20, g=1.0,
                        w_decay_rate=0.003, w_decay_rate_us=0.0, cs_pathway_enabled=True, cs_phi_min=0,
                        w_cs_fear_max=1.0, w_fear_max=1.0, w_no_max=1.0)


EQUALLY_CLOSE_C = 10    # neurons of B (outside A) that context C holds in the appendix; C shares 10 neurons with A


def appendix_config(no_us_rule="graded", bounded_links=False, one_way_links=False, links_need_fear=False,
                    **overrides) -> dict:
    """Main-text configuration plus the appendix rules. The fixed bump is run exactly as submitted.
    Context C (used by the ABC test only; the tests of the main text have no context C) is equally close to A and
    to B: it shares 10 of its 32 neurons with A, as B does, and 10 with B. ctx_C_shared_with_B=5 or 15 moves it
    closer to A or to B; ctx_C_shared_with_B=None draws it without regard to B."""
    kw = dict(MAIN_TEXT_CONFIG, no_us_rule=no_us_rule, bounded_links=bounded_links, one_way_links=one_way_links,
              links_need_fear=links_need_fear, no_us_needs_surprise=(no_us_rule != "fixed"),
              ctx_C_shared_with_B=EQUALLY_CLOSE_C)
    if no_us_rule != "fixed":
        kw.update(beta=6)
    if no_us_rule in GRADED_RULES:
        kw.update(w_decay_rate=0.0006)
    if no_us_rule == "graded":
        kw.update(no_us_teaching="fear")
    kw.update(overrides)
    return real_base_config(**kw)


# Reference configuration of the appendix, as keyword arguments of appendix_config: graded inhibition, with links
# that grow from the older to the newer event and only in a silence that follows a Fear response.
REFERENCE = dict(one_way_links=True, links_need_fear=True)
REFERENCE_BETA = 3.0                              # all 16 tests pass from 2.4 to 10
LONG_TIME_CODE = dict(k_time=3000, w_time=0.005)  # ablation: a time code that spans the tested delays (100 steps = 1 day)
N_TESTS = 16


EXTENSION_KW = dict(overnight_gap=100, sr_short_delay=5, sr_long_delay=1500, monfils_short_delay=10,
                    monfils_long_delay=50, consolidation_silence=100, n_ext=50)


def run_logs(cfg, steps, uses_C=False, seed=101) -> pd.DataFrame:
    np.random.seed(seed)
    m = RAM_Hebb_V16_Tape(**{**cfg, 'ctx_C': uses_C})
    m.run_schedule(steps)
    return pd.DataFrame(m.logs)


def evaluate_extension_real(cfg, seed=101, names=None, n_test=6, **sched_kw) -> pd.DataFrame:
    """One row per schedule, read at the scored trial: response, input difference (Fear input minus No-Fear input),
    vote lead (US vote minus No-US vote), the responses on n_test successive test trials (the schedule is extended
    with copies of its last trial) and on the first ten extinction trials of the standard schedule."""
    sch = extension_schedules(**{**EXTENSION_KW, **sched_kw})
    cache, rows, ext = {}, [], ''
    for nm, (steps, uses_C, expected, tag, which) in sch.items():
        if names is not None and nm not in names:
            continue
        key = (id(steps), uses_C)
        if key not in cache:
            n_last = sum(1 for st in steps if st.tag == steps[-1].tag)
            cache[key] = run_logs(cfg, list(steps) + [steps[-1]] * max(0, n_test - n_last), uses_C, seed)
        lg = cache[key]
        sel = lg[lg['tag'].str.startswith(tag)]
        r = sel.iloc[0] if which == 'first' else sel.iloc[-1]
        trials = '' if which == 'last' else ''.join('F' if o == 'Fear' else 'n' for o in sel.iloc[:n_test]['outcome'])
        if nm == 'Ext':
            ext = ''.join('F' if o == 'Fear' else 'n'
                          for o in lg[lg['tag'].str.startswith('Extinction')].iloc[:10]['outcome'])
        rows.append(dict(name=nm, expected=expected, outcome=r['outcome'],
                         passed=(r['outcome'] == expected),
                         input_difference=float(r['input_difference']), lead=float(r['us_vote_raw'] - r['no_us_vote_raw']),
                         us=float(r['us_vote_raw']), no=float(r['no_us_vote_raw']), inhibited_fraction=float(r['inhibited_fraction']),
                         test_trials=trials))
    df = pd.DataFrame(rows)
    df['ext'] = ext
    return df


if __name__ == '__main__':
    import time as _time
    import itertools

    # Calibrated timescales: 100 steps ≈ 1 day
    OVERNIGHT = 100       # 1 day
    SR_SHORT = 5          # Test right after overnight consolidation (Day 3 morning)
    SR_LONG = 2900        # 30 days total: CONSOL(100) + 2900 = 3000 steps
    MF_SHORT = 10         # ~10 min (well within reconsolidation window)
    MF_LONG = 50          # ~6h (outside reconsolidation window)
    CONSOL = 100          # Full overnight consolidation (= 1 day)
    N_EXT = 12            # default extinction trials

    # ============================================================
    #  Helper for compact sweep output
    # ============================================================
    def eval_quick(overrides, n_ext=N_EXT, mfl=MF_LONG, **extra):
        cfg = real_base_config(**overrides)
        kw = dict(seed=101, overnight_gap=OVERNIGHT, sr_short_delay=SR_SHORT,
                  sr_long_delay=SR_LONG, monfils_short_delay=MF_SHORT,
                  monfils_long_delay=mfl, consolidation_silence=CONSOL, n_ext=n_ext)
        kw.update(extra)
        return evaluate_all_real(cfg, **kw)

    BASE_OVER = dict(beta=12.0, link_alpha=0.06, k_time=80, w_time=0.8)

    # ============================================================
    #  PHASE 1: cs_phi_min sweep,the key new parameter
    #  Symmetric CS caps (both fear & no capped at w_cs_fear_max)
    #  cs_phi_min controls how slowly the thalamic pathway learns
    # ============================================================
    print("\n" + "#" * 72)
    print("#  PHASE 1: cs_phi_min x cs_cap x decay x n_ext sweep")
    print("#  Symmetric CS caps, thalamic pathway slower than cortical")
    print("#" * 72)

    best = None
    best_margin = -999
    best_params = {}
    best_n_ext = N_EXT

    # cs_phi_min: how plastic is CS pathway after consolidation
    # phi_min=0.05 is the event default; CS should be slower
    cs_phi_mins = [0.001, 0.005, 0.01, 0.02, 0.05]  # 0.05 = same as events (old behavior)
    cs_caps = [0.3, 0.5, 0.7, 1.0, 1.6]
    decay_rates = [0.0, 0.0005, 0.001, 0.0015, 0.002]
    n_exts = [12, 16, 20]
    betas = [8, 10, 12, 15]

    total = len(cs_phi_mins) * len(cs_caps) * len(decay_rates) * len(n_exts) * len(betas)
    print(f"\n  Sweep: {len(cs_phi_mins)} cs_phi_min x {len(cs_caps)} cs_cap x {len(decay_rates)} decay x {len(n_exts)} n_ext x {len(betas)} beta")
    print(f"  Total: {total} configs")
    print(f"  {'csPhi':>6} {'csCap':>6} {'decay':>7} {'n_ext':>5} {'beta':>5} {'Pass':>5} {'Pattern':>9} {'MinMarg':>8}  Failing")
    print(f"  {'-'*75}")

    count = 0
    t0 = _time.time()
    for cpm in cs_phi_mins:
        for cc in cs_caps:
            for dr in decay_rates:
                for ne in n_exts:
                    for bt in betas:
                        overrides = dict(BASE_OVER, cs_phi_min=cpm, w_cs_fear_max=cc,
                                         w_decay_rate=dr, w_decay_rate_us=0.0, beta=bt)
                        rt = eval_quick(overrides, n_ext=ne)
                        count += 1
                        pf_str = ''.join(['Y' if p else 'N' for p in rt['pass_fail']])
                        failing = [PHENOMENON_NAMES[i] for i in range(7) if not rt['pass_fail'][i]]
                        marker = " ***" if rt['n_pass'] == 7 else ""
                        if rt['n_pass'] >= 6:
                            print(f"  {cpm:>6.3f} {cc:>6.1f} {dr:>7.4f} {ne:>5} {bt:>5} {rt['n_pass']:>3}/7 {pf_str:>9} {rt['min_margin']:>+8.3f}  {', '.join(failing) or 'ALL PASS'}{marker}")
                        if best is None or rt['n_pass'] > best['n_pass'] or \
                           (rt['n_pass'] == best['n_pass'] and rt['min_margin'] > best_margin):
                            best = rt; best_margin = rt['min_margin']
                            best_params = dict(BASE_OVER, cs_phi_min=cpm, w_cs_fear_max=cc,
                                               w_decay_rate=dr, w_decay_rate_us=0.0, beta=bt)
                            best_n_ext = ne

    elapsed = _time.time() - t0
    print(f"\n  Tested {count} configs in {elapsed:.0f}s ({elapsed/count:.2f}s/cfg)")
    print(f"  Best: {best['n_pass']}/7, margin={best_margin:+.3f}")
    print(f"  Params: {best_params}")
    print(f"  n_ext: {best_n_ext}")
    print_eval(best, "Best from Phase 1 sweep")

    # ============================================================
    #  PHASE 2: Refine around best,add b_N and g
    # ============================================================
    if best['n_pass'] >= 6:
        print("\n" + "#" * 72)
        print("#  PHASE 2: Refine around best (+ b_N, g)")
        print("#" * 72)

        cpm_best = best_params.get('cs_phi_min', 0.01)
        cc_best = best_params.get('w_cs_fear_max', 0.5)
        dr_best = best_params.get('w_decay_rate', 0.001)
        bt_best = best_params.get('beta', 12.0)

        # Finer grid around winning region
        cpm_fine = sorted(set([max(0.001, cpm_best/2), cpm_best, min(0.05, cpm_best*2)]))
        cc_fine = sorted(set([max(0.2, cc_best-0.2), cc_best, cc_best+0.2, cc_best+0.5]))
        dr_fine = sorted(set([max(0, dr_best-0.0005), dr_best, dr_best+0.0005]))
        ne_fine = [12, 16, 20]
        bn_vals = [0.15, 0.20, 0.25, 0.30]
        g_vals = [0.6, 0.8, 1.0]

        print(f"  Fine grid: {len(cpm_fine)} csPhi x {len(cc_fine)} csCap x {len(dr_fine)} decay x {len(ne_fine)} n_ext x {len(bn_vals)} b_N x {len(g_vals)} g")
        print(f"  {'csPhi':>6} {'csCap':>6} {'decay':>7} {'n_ext':>5} {'b_N':>5} {'g':>5} {'Pass':>5} {'Pattern':>9} {'MinMarg':>8}")
        print(f"  {'-'*65}")

        best2 = best
        best2_margin = best_margin
        best2_params = dict(best_params)
        best2_n_ext = best_n_ext

        for cpm in cpm_fine:
            for cc in cc_fine:
                for dr in dr_fine:
                    for ne in ne_fine:
                        for bn in bn_vals:
                            for gv in g_vals:
                                overrides = dict(BASE_OVER, cs_phi_min=cpm, w_cs_fear_max=cc,
                                                 w_decay_rate=dr, w_decay_rate_us=0.0,
                                                 beta=bt_best, b_N=bn, g=gv)
                                rt = eval_quick(overrides, n_ext=ne)
                                pf_str = ''.join(['Y' if p else 'N' for p in rt['pass_fail']])
                                failing = [PHENOMENON_NAMES[i] for i in range(7) if not rt['pass_fail'][i]]
                                marker = " ***" if rt['n_pass'] == 7 else ""
                                if rt['n_pass'] >= 6:
                                    print(f"  {cpm:>6.3f} {cc:>6.2f} {dr:>7.4f} {ne:>5} {bn:>5.2f} {gv:>5.1f} {rt['n_pass']:>3}/7 {pf_str:>9} {rt['min_margin']:>+8.3f}  {', '.join(failing) or 'ALL PASS'}{marker}")
                                if rt['n_pass'] > best2['n_pass'] or \
                                   (rt['n_pass'] == best2['n_pass'] and rt['min_margin'] > best2_margin):
                                    best2 = rt; best2_margin = rt['min_margin']
                                    best2_params = dict(BASE_OVER, cs_phi_min=cpm, w_cs_fear_max=cc,
                                                        w_decay_rate=dr, w_decay_rate_us=0.0,
                                                        beta=bt_best, b_N=bn, g=gv)
                                    best2_n_ext = ne

        print(f"\n  Refined best: {best2['n_pass']}/7, margin={best2_margin:+.3f}")
        print(f"  Params: {best2_params}")
        print(f"  n_ext: {best2_n_ext}")
        print_eval(best2, "Refined best")
        best = best2; best_margin = best2_margin
        best_params = best2_params; best_n_ext = best2_n_ext

    # ============================================================
    #  PHASE 3: Multi-seed validation + 1D sweeps
    # ============================================================
    print("\n" + "#" * 72)
    print("#  PHASE 3: Validation of best config")
    print("#" * 72)

    cfg_win = real_base_config(**best_params)
    print(f"\n  Config: {best_params}")
    print(f"  n_ext: {best_n_ext}")

    print(f"\n  --- Multi-seed (20 seeds) ---")
    print(f"  {'Seed':>5} {'Pass':>5} {'Pattern':>9} {'MinMarg':>8}")
    seed_results = []
    for seed in range(20):
        r = evaluate_all_real(cfg_win, seed=seed, overnight_gap=OVERNIGHT,
                              sr_short_delay=SR_SHORT, sr_long_delay=SR_LONG,
                              monfils_short_delay=MF_SHORT, monfils_long_delay=MF_LONG,
                              consolidation_silence=CONSOL, n_ext=best_n_ext)
        pf_str = ''.join(['Y' if p else 'N' for p in r['pass_fail']])
        print(f"  {seed:>5} {r['n_pass']:>3}/7 {pf_str:>9} {r['min_margin']:>+8.3f}")
        seed_results.append(r)
    n_perfect = sum(1 for r in seed_results if r['all_pass'])
    print(f"\n  {n_perfect}/20 seeds 7/7")

    # 1D sweeps
    print(f"\n  --- 1D Sweeps ---")
    sweep_params = {
        'cs_phi_min': [0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05],
        'w_cs_fear_max': [0.2, 0.3, 0.5, 0.7, 1.0, 1.6],
        'w_decay_rate': [0.0, 0.0003, 0.0005, 0.001, 0.0015, 0.002, 0.003],
        'beta': [6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 20],
        'b_N': [0.10, 0.15, 0.20, 0.25, 0.30, 0.40],
        'g': [0.4, 0.6, 0.8, 1.0, 1.2],
        'k_time': [40, 60, 70, 80, 100],
        'w_time': [0.3, 0.5, 0.8, 1.0],
        'tau_merge': [0.70, 0.75, 0.80, 0.85, 0.90],
        'phi_min': [0.01, 0.02, 0.05, 0.08, 0.10],
        'link_alpha': [0.02, 0.04, 0.06, 0.08, 0.12],
    }
    for param, values in sweep_params.items():
        res_line = []
        for val in values:
            so = dict(best_params); so[param] = val
            cfg_s = real_base_config(**so)
            rs = evaluate_all_real(cfg_s, seed=101, overnight_gap=OVERNIGHT,
                                   sr_short_delay=SR_SHORT, sr_long_delay=SR_LONG,
                                   monfils_short_delay=MF_SHORT, monfils_long_delay=MF_LONG,
                                   consolidation_silence=CONSOL, n_ext=best_n_ext)
            tag = "Y" if rs['n_pass'] == 7 else str(rs['n_pass'])
            res_line.append(f"{val}:{tag}")
        print(f"  {param:<16} {' '.join(res_line)}")

    # Schedule sweeps
    print(f"\n  --- Schedule parameter sweeps ---")
    for ne in [8, 12, 16, 20, 24, 30, 40]:
        rs = eval_quick(best_params, n_ext=ne)
        tag = "Y" if rs['n_pass'] == 7 else str(rs['n_pass'])
        print(f"  n_ext={ne:>3}: {tag}")

    for og in [50, 80, 100, 150, 200]:
        rs = evaluate_all_real(cfg_win, seed=101, overnight_gap=og,
                               sr_short_delay=SR_SHORT, sr_long_delay=SR_LONG,
                               monfils_short_delay=MF_SHORT, monfils_long_delay=MF_LONG,
                               consolidation_silence=CONSOL, n_ext=best_n_ext)
        tag = "Y" if rs['n_pass'] == 7 else str(rs['n_pass'])
        print(f"  overnight_gap={og:>3}: {tag}")

    # ============================================================
    #  PHASE 4: Diagnostic
    # ============================================================
    print("\n" + "#" * 72)
    print("#  PHASE 4: Diagnostic overlap analysis")
    print("#" * 72)

    cfg_d = real_base_config(**best_params)
    print(f"\n  Config: {best_params}")
    run_diagnostic(cfg_d, seed=101, overnight_gap=OVERNIGHT,
                   monfils_short_delay=MF_SHORT, monfils_long_delay=MF_LONG,
                   sr_short_delay=SR_SHORT, sr_long_delay=SR_LONG,
                   consolidation_silence=CONSOL)

    # Show CS pathway weights at each phase
    print(f"\n  --- CS pathway weights for best config ---")
    for tag_label, sched_fn, extract_tag in [
        ("After Acquisition", lambda: build_schedule_standard_real(overnight_gap=OVERNIGHT, n_ext=best_n_ext), "Acquisition"),
        ("After Extinction", lambda: build_schedule_standard_real(overnight_gap=OVERNIGHT, n_ext=best_n_ext), "Extinction"),
        ("After Renewal", lambda: build_schedule_standard_real(overnight_gap=OVERNIGHT, n_ext=best_n_ext), "Renewal"),
    ]:
        np.random.seed(101)
        m = RAM_Hebb_V16_Tape(**cfg_d)
        m.run_schedule(sched_fn())
        lg = pd.DataFrame(m.logs)
        rows = lg[lg['tag'].str.contains(extract_tag, na=False)]
        if len(rows) > 0:
            last = rows.iloc[-1]
            print(f"    {tag_label}: w_cs_fear={last.get('w_cs_fear', 'N/A')}, "
                  f"w_cs_no={last.get('w_cs_no', 'N/A')}, cs_phi={last.get('cs_phi', 'N/A')}")

    print("\n" + "=" * 72)
    print("  DONE")
    print("=" * 72)
