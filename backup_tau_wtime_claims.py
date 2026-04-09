"""
Verification of τ_merge × w_time interaction claims (Appendix, 2D sweep paragraph).

This script demonstrates two failure modes:
1. Low τ_merge (0.60): too few extinction events → first extinction event lacks No-US
   features, accumulates fear through positive feedback → Monfils-Schiller fails first.
2. High w_time (0.8): temporal coverage deflation after overnight gaps → too many events
   created → fear event activation diluted → Renewal and Monfils-Schiller long fail.

Run: python verify_tau_wtime_claims.py
"""
import sys, contextlib, io
sys.path.insert(0, '.')
from RAM_novelty_SR_newborn_schedule_real import (
    RAM_Hebb_V16_Tape, real_base_config, evaluate_all_real,
    build_schedule_standard_real, PHENOMENON_NAMES
)
import numpy as np

EVAL_KW = dict(seed=101, overnight_gap=100, sr_short_delay=5,
               sr_long_delay=1500, monfils_short_delay=10,
               monfils_long_delay=50, consolidation_silence=100, n_ext=50)

def base_cfg(**overrides):
    kw = dict(beta=1, link_alpha=0.30, k_time=40, w_time=0.3,
              tau_merge=0.80, b_N=0.20, g=1.0,
              w_decay_rate=0.003, w_decay_rate_us=0.0,
              cs_pathway_enabled=True, cs_phi_min=0,
              w_cs_fear_max=1.0, w_fear_max=1.0, w_no_max=1.0)
    kw.update(overrides)
    return real_base_config(**kw)

def quiet_eval(cfg):
    with contextlib.redirect_stdout(io.StringIO()):
        return evaluate_all_real(cfg, **EVAL_KW)

def print_results(label, r):
    print(f"\n  {label}")
    for i, name in enumerate(PHENOMENON_NAMES):
        pf = "PASS" if r['pass_fail'][i] else "FAIL"
        print(f"    {name:30s}  {pf}  margin={r['margins'][i]:+.3f}  "
              f"F={r['F_vals'][i]:.3f}  N={r['N_vals'][i]:.3f}")

def inspect_standard(label, cfg):
    """Run standard schedule, return event summary."""
    np.random.seed(101)
    m = RAM_Hebb_V16_Tape(**cfg)
    schedule = build_schedule_standard_real(overnight_gap=100, n_ext=50)
    m.run_schedule(schedule)
    print(f"\n  {label} — Events ({len(m.events)}):")
    for ev in m.events:
        ev_nous = ev.neurons & m.nous_pool if m.nous_features else set()
        ctx_a = len(ev.neurons & m.ctx_pool & m.CtxA)
        ctx_b = len(ev.neurons & m.ctx_pool & m.CtxB)
        ctx = "A" if ctx_a > ctx_b else "B"
        print(f"    E{ev.id}: born={ev.born:3d}, ctx={ctx}, |nous|={len(ev_nous):2d}, "
              f"w_fear={ev.w_fear:.3f}, w_no={ev.w_no:.3f}")
    return m

def coverage_analysis(label, cfg, step_idx, cue_desc):
    """Show coverage of all events by a specific cue."""
    np.random.seed(101)
    m = RAM_Hebb_V16_Tape(**cfg)
    schedule = build_schedule_standard_real(overnight_gap=100, n_ext=50)
    m.run_schedule(schedule)
    # Build renewal cue (step 258)
    cue = m.make_external_cue(cs=True, ctx_label="A", us_present=False,
                              step_index=step_idx)
    print(f"\n  {label} — Coverage of {cue_desc} (step {step_idx}):")
    for ev in m.events:
        cov = m.coverage(cue, ev)
        ov = m.overlap(cue, ev)
        print(f"    E{ev.id}: coverage={cov:.4f}, overlap={ov:.4f}")


# ═══════════════════════════════════════════════════════════════════
print("=" * 70)
print("CLAIM 1: Low τ_merge creates fear-contaminated extinction event")
print("=" * 70)

print("\n--- Phenomenon results ---")
for tau in [0.80, 0.70, 0.60, 0.50]:
    r = quiet_eval(base_cfg(tau_merge=tau))
    print_results(f"tau_merge={tau}", r)

print("\n--- Event structure (standard schedule) ---")
for tau in [0.80, 0.60]:
    inspect_standard(f"tau_merge={tau}", base_cfg(tau_merge=tau))

# Track E1's w_fear at tau=0.60
print("\n--- E1 fear accumulation at tau_merge=0.60 ---")
np.random.seed(101)
m = RAM_Hebb_V16_Tape(**base_cfg(tau_merge=0.60))
schedule = build_schedule_standard_real(overnight_gap=100, n_ext=50)
m.logs.clear(); m.global_step = 0; m.current_phase = 0
in_silence = False; silence_core = set(); streak = 0
snapshots = []
for s in schedule:
    if s.role == "Silence":
        if not in_silence:
            m.current_phase += 1
            silence_core = set(np.random.choice(list(m.sil_pool), m.k_sil,
                              replace=False).tolist()) if m.k_sil > 0 else set()
            streak = 0; in_silence = True; m.nous_bump_armed = False
            m.rehearsal_pool = m.select_rehearsal_pool(m.rehearsal_pool_size)
            m.rehearsal_pool_index = 0; m.previous_rehearsal_id = None
        allow = (streak < m.max_rehearsal_streak)
        target = m.choose_rehearsal_target() if allow else None
        tid = target.id if target else None
        cue = m.make_silence_cue(step_index=m.global_step, silence_core=silence_core,
                                 rehearsal_target=target, allow_rehearsal=allow)
        m.step(step_index=m.global_step, tag=s.tag, cue=cue,
               us_present=False, is_silence=True, rehearsal_target_id=tid)
        streak += 1
    else:
        if in_silence:
            m.current_phase += 1; in_silence = False; m.previous_rehearsal_id = None
        cue = m.make_external_cue(cs=s.cs, ctx_label=s.ctx_label,
                                  us_present=s.us_present, step_index=m.global_step)
        m.step(step_index=m.global_step, tag=s.tag, cue=cue,
               us_present=s.us_present, is_silence=False)
    e1 = next((e for e in m.events if e.id == 1), None)
    if e1 and m.global_step in [108, 109, 110, 111, 112, 113, 145, 146, 157, 257]:
        tag = s.tag.replace('\n', ' ').strip()[:25]
        print(f"    step={m.global_step:3d}  {tag:25s}  E1.w_fear={e1.w_fear:.3f}  "
              f"E1.w_no={e1.w_no:.3f}  #events={len(m.events)}")
    m.global_step += 1


# ═══════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("CLAIM 2: High w_time deflates coverage → excess events → diluted fear")
print("=" * 70)

print("\n--- Phenomenon results ---")
for wt in [0.3, 0.5, 0.8]:
    r = quiet_eval(base_cfg(w_time=wt))
    print_results(f"w_time={wt}", r)

print("\n--- Event structure (standard schedule) ---")
for wt in [0.3, 0.8]:
    inspect_standard(f"w_time={wt}", base_cfg(w_time=wt))

print("\n--- Coverage deflation: renewal cue vs E0 at different w_time ---")
for wt in [0.1, 0.2, 0.3, 0.5, 0.8]:
    # Analytical: renewal cue (CS + ctx_A + time, no NoUS on first trial)
    # intersection with E0: CS(32) + ctx_A(32) = 64, time=0
    denom = 1.0*32 + 1.0*32 + wt*40
    cov = 64.0 / denom
    print(f"    w_time={wt}: cue_denom={denom:.1f}, coverage_E0={cov:.4f}  "
          f"{'< tau=0.80 → new event' if cov < 0.80 else '>= tau=0.80 → reuse E0'}")

print("\n--- Activation comparison at renewal ---")
for wt in [0.3, 0.8]:
    np.random.seed(101)
    m = RAM_Hebb_V16_Tape(**base_cfg(w_time=wt))
    schedule = build_schedule_standard_real(overnight_gap=100, n_ext=50)
    m.run_schedule(schedule)
    cue = m.make_external_cue(cs=True, ctx_label="A", us_present=False,
                              step_index=len(schedule)-3)
    overlaps = [m.overlap(cue, ev) for ev in m.events]
    exps = [np.exp(m.beta * ov) for ov in overlaps]
    total = sum(exps)
    acts = [e / total for e in exps]
    EF = sum(a * ev.w_fear for a, ev in zip(acts, m.events))
    EN = sum(a * ev.w_no for a, ev in zip(acts, m.events))
    print(f"\n    w_time={wt}: {len(m.events)} events")
    for ev, act in zip(m.events, acts):
        print(f"      E{ev.id}: act={act:.3f}, w_fear={ev.w_fear:.3f}, "
              f"fear_drive={act*ev.w_fear:.3f}")
    print(f"      Total: EF={EF:.4f}, EN={EN:.4f}")
