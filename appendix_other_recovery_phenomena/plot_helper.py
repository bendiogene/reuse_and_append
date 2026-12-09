import numpy as np
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory
from matplotlib.lines import Line2D

DEAD_THRESHOLD = 0.05  # events with total weight below this are greyed out in overlap curves

def plot_ram_v16_results(logs_df, title):
    """Visualization for RAM_Hebb_V16_Tape with continuous Fear/No-Fear lines"""
    
    fig, ax1 = plt.subplots(figsize=(16, 7))
    
    # Separate external and silence trials for styling
    is_silence = logs_df['Silence'].fillna(False)
    
    # Identify phases from tags
    acq_trials = logs_df[logs_df['tag'].str.contains('Acq', na=False)]
    retrieval_trials = logs_df[logs_df['tag'].str.contains('Retrieval', na=False)]
    ext_trials = logs_df[logs_df['tag'].str.contains('Ext', na=False)]
    renewal_trials = logs_df[logs_df['tag'].str.contains('Renewal', na=False)]
    
    # # Phase boundaries => TODO: erase once it works
    # phases = []
    # if len(acq_trials) > 0:
    #     phases.append(('Acquisition\n(CS+US, Ctx A)', acq_trials['trial'].min(), 
    #                   acq_trials['trial'].max(), 'red'))
    # if len(retrieval_trials) > 0:
    #     phases.append(('Retrieval\n(CS-only, Ctx A)', retrieval_trials['trial'].min(),
    #                   retrieval_trials['trial'].max(), 'orange'))
    # if len(ext_trials) > 0:
    #     phases.append(('Extinction\n(CS-only, Ctx B)', ext_trials['trial'].min(),
    #                   ext_trials['trial'].max(), 'blue'))
    # if len(renewal_trials) > 0:
    #     phases.append(('Renewal\n(Ctx A)', renewal_trials['trial'].min(),
    #                   renewal_trials['trial'].max(), 'green'))

    # Phase boundaries
    phases = []
    if len(acq_trials) > 0:
        phases.append((acq_trials['tag'].iloc[0], acq_trials['trial'].min(), 
                      acq_trials['trial'].max(), 'red'))
    if len(retrieval_trials) > 0:
        phases.append((retrieval_trials['tag'].iloc[0], retrieval_trials['trial'].min(),
                      retrieval_trials['trial'].max(), 'orange'))
    if len(ext_trials) > 0:
        phases.append((ext_trials['tag'].iloc[0], ext_trials['trial'].min(),
                      ext_trials['trial'].max(), 'blue'))
    if len(renewal_trials) > 0:
        phases.append((renewal_trials['tag'].iloc[0], renewal_trials['trial'].min(),
                      renewal_trials['trial'].max(), 'green'))
    
    # Background shading for phases
    for label, start, end, color in phases:
        ax1.axvspan(start, end, alpha=0.1, color=color)
    
    # Highlight silence periods with light background
    silence_regions = []
    if is_silence.any():
        in_silence = False
        start_silence = None
        for idx, row in logs_df.iterrows():
            if row['Silence'] and not in_silence:
                start_silence = row['trial']
                in_silence = True
            elif not row['Silence'] and in_silence:
                silence_regions.append((start_silence, logs_df.iloc[idx-1]['trial']))
                in_silence = False
        # Handle case where silence goes to the end
        if in_silence:
            silence_regions.append((start_silence, logs_df.iloc[-1]['trial']))
        
        for start, end in silence_regions:
            ax1.axvspan(start, end, alpha=0.15, color='lightgray', zorder=0)
    
    # Plot Fear and No-Fear lines in segments (full opacity for external, lighter for silence)
    # We'll plot the lines by identifying contiguous segments
    trials = logs_df['trial'].values
    fear = logs_df['F'].values
    nofear = logs_df['N'].values
    silence = is_silence.values
    
    # Find segment boundaries (where silence status changes)
    i = 0
    while i < len(trials):
        # Find the end of current segment (same silence status)
        j = i
        current_is_silence = silence[i]
        while j < len(trials) and silence[j] == current_is_silence:
            j += 1
        
        # For silence segments, include the previous external point to make transition lighter
        start_idx = max(0, i - 1) if current_is_silence and i > 0 else i
        end_idx = j
        
        # Plot this segment
        if current_is_silence:
            # Lighter lines for silence
            ax1.plot(trials[start_idx:end_idx], fear[start_idx:end_idx], 
                    'r-', linewidth=2.5, alpha=0.3, zorder=5)
            ax1.plot(trials[start_idx:end_idx], nofear[start_idx:end_idx], 
                    'b-', linewidth=2.5, alpha=0.3, zorder=5)
        else:
            # Full opacity for external
            ax1.plot(trials[start_idx:end_idx], fear[start_idx:end_idx], 
                    'r-', linewidth=2.5, alpha=1.0, zorder=5)
            ax1.plot(trials[start_idx:end_idx], nofear[start_idx:end_idx], 
                    'b-', linewidth=2.5, alpha=1.0, zorder=5)
        
        i = j
    
    # Overlay markers: colored filled circles for external, hollow circles for silence
    external_mask = ~is_silence
    silence_mask = is_silence
    
    # External trials - colored solid markers (RED for Fear, BLUE for No-Fear)
    ax1.scatter(logs_df.loc[external_mask, 'trial'], 
               logs_df.loc[external_mask, 'F'],
               c='red', marker='o', s=60, zorder=6, 
               edgecolors='darkred', linewidths=0.5, label='_nolegend_')
    ax1.scatter(logs_df.loc[external_mask, 'trial'], 
               logs_df.loc[external_mask, 'N'],
               c='blue', marker='s', s=60, zorder=6,
               edgecolors='darkblue', linewidths=0.5, label='_nolegend_')
    
    # Silence trials - hollow markers (lighter)
    if silence_mask.any():
        ax1.scatter(logs_df.loc[silence_mask, 'trial'], 
                   logs_df.loc[silence_mask, 'F'],
                   facecolors='none', edgecolors='red', marker='o', s=40, 
                   linewidths=1.5, alpha=0.5, zorder=6, label='_nolegend_')
        ax1.scatter(logs_df.loc[silence_mask, 'trial'], 
                   logs_df.loc[silence_mask, 'N'],
                   facecolors='none', edgecolors='blue', marker='s', s=40,
                   linewidths=1.5, alpha=0.5, zorder=6, label='_nolegend_')
    
    ax1.set_xlabel('Trial', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Outcome Activity (Fear/No-Fear)', fontsize=12, fontweight='bold', color='black')
    ax1.tick_params(axis='y', labelcolor='black')

    # Adaptive y-axis scaling:
    # - With mutual inhibition (typical): values stay ~0-1, use 1.15 baseline
    # - Without mutual inhibition: values can be larger, expand to fit
    f_max = logs_df['F'].max()
    n_max = logs_df['N'].max()
    data_max = max(f_max, n_max)
    if data_max <= 1.0:
        y_upper = 1.15  # Standard scale for inhibited values
    else:
        y_upper = data_max * 1.15  # Expand for raw/large values
    ax1.set_ylim(-0.1, y_upper)

    ax1.grid(True, alpha=0.3, linestyle='--')
    
    # Secondary axis: Event overlaps (DASHED LINES for overlaps)
    ax2 = ax1.twinx()
    
    max_events = logs_df['n_events'].max()
    event_overlap_series = {eid: [] for eid in range(max_events)}
    trial_numbers = logs_df['trial'].values
    
    for idx, row in logs_df.iterrows():
        overlaps = row['overlaps']
        for eid in range(max_events):
            if eid < len(overlaps):
                event_overlap_series[eid].append(overlaps[eid])
            else:
                event_overlap_series[eid].append(np.nan)
    
    # Plot each event's overlap with DASHED lines
    colors = plt.cm.tab10(np.linspace(0, 1, min(10, max_events)))
    markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p', '*', 'h']
    overlap_lines = []
    
    for eid in range(max_events):
        if any(~np.isnan(event_overlap_series[eid])):
            color = colors[eid % len(colors)]
            marker = markers[eid % len(markers)]
            
            # Plot ALL trials (external and silence) with dashed lines
            overlaps_array = np.array(event_overlap_series[eid])
            
            if np.any(~np.isnan(overlaps_array)):
                line = ax2.plot(trial_numbers, overlaps_array,
                              linestyle='--', linewidth=1.5, alpha=0.7,
                              marker=marker, markersize=4, color=color,
                              label=f'E{eid}', zorder=3)
                overlap_lines.extend(line)
    
    ax2.set_ylabel('Event Overlap with Current Cue', fontsize=12, fontweight='bold', color='darkgreen')
    ax2.tick_params(axis='y', labelcolor='darkgreen')
    ax2.set_ylim(-0.05, 1.05)
    
    # ANNOTATIONS with weights - only for external trials at key timepoints
    key_trials = []
    if len(acq_trials) > 0:
        key_trials.extend([acq_trials['trial'].min(), acq_trials['trial'].max()])
    if len(retrieval_trials) > 0:
        key_trials.append(retrieval_trials['trial'].min())
    if len(ext_trials) > 0:
        key_trials.extend([ext_trials['trial'].min(), ext_trials['trial'].min()+1, 
                          ext_trials['trial'].max()])
    if len(renewal_trials) > 0:
        key_trials.append(renewal_trials['trial'].min())
    
    # Only annotate external trials
    external_logs = logs_df[~is_silence]
    
    for trial in key_trials:
        if trial in trial_numbers and trial in external_logs['trial'].values:
            trial_idx = np.where(trial_numbers == trial)[0][0]
            row = logs_df[logs_df['trial'] == trial].iloc[0]
            acts = row['activations_linked']
            
            if isinstance(acts, dict) and len(acts) > 0:
                # Get event_weights from this row
                event_weights = row.get('event_weights', {})

                # CS pathway annotation (if present in logs)
                w_cs_fear = row.get('w_cs_fear', None)
                w_cs_no = row.get('w_cs_no', None)
                has_cs = w_cs_fear is not None and (w_cs_fear > 0 or w_cs_no > 0)
                
                # Annotate ALL events with significant activation (>0.05)
                significant_events = [(eid, act_val) for eid, act_val in acts.items() 
                                     if act_val > 0.05]
                significant_events.sort(key=lambda x: x[1], reverse=True)
                
                for rank, (eid, act_val) in enumerate(significant_events[:5]):  # Top 5
                    if eid < len(row['overlaps']):
                        overlap_val = row['overlaps'][eid]
                        if not np.isnan(overlap_val):
                            # Get weights for this event
                            if isinstance(event_weights, dict) and eid in event_weights:
                                weights = event_weights[eid]
                                w_f = weights.get('w_fear', 0.0)
                                w_n = weights.get('w_no', 0.0)
                                text = f"E{eid} α={act_val:.2f}\nwF={w_f:.2f} wN={w_n:.2f}"
                                # Append CS pathway info to first annotation only
                                if rank == 0 and has_cs:
                                    text += f"\nCS: F={w_cs_fear:.2f} N={w_cs_no:.2f}"
                            else:
                                text = f"E{eid}\nα={act_val:.2f}"
                            
                            # Stagger annotations vertically
                            y_offset = 20 - rank * 15
                            x_offset = 5 + (rank % 2) * 10  # Alternate horizontally too
                            
                            ax2.annotate(text, xy=(trial, overlap_val), 
                                       xytext=(x_offset, y_offset),
                                       textcoords='offset points', fontsize=7,
                                       bbox=dict(boxstyle='round,pad=0.4', 
                                                facecolor='yellow', alpha=0.8,
                                                edgecolor='black', linewidth=0.5),
                                       arrowprops=dict(arrowstyle='->', lw=0.8, color='black'),
                                       ha='left', zorder=10)
    
    # Phase labels
    y_pos_phase = ax1.get_ylim()[1] * 0.65 # used to be 0.75
    for label, start, end, color in phases:
        if 'Renewal' not in label:
            ax1.text((start + end) / 2, y_pos_phase, label, ha='center', fontsize=10,
                    fontweight='bold',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8,
                             edgecolor=color, linewidth=2))
        else:
            ax1.text(start, ax1.get_ylim()[1] * 0.85, label, ha='center',
                    fontsize=9, rotation=90, fontweight='bold')
    
    # Create custom legend entries
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color='red', linewidth=2.5, label='Fear'),
        Line2D([0], [0], color='blue', linewidth=2.5, label='No-Fear'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='red', 
               markersize=8, markeredgecolor='darkred', markeredgewidth=0.5, 
               linestyle='', label='External trial'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='none', 
               markersize=8, markeredgecolor='red', markeredgewidth=1.5, 
               linestyle='', label='Silence trial', alpha=0.5)
    ]
    
    outcome_legend = ax1.legend(handles=legend_elements,
                               loc='upper left', fontsize=10, framealpha=0.9,
                               title='Outcomes', title_fontsize=10)
    ax1.add_artist(outcome_legend)
    
    if len(overlap_lines) > 0:
        ax2.legend(handles=overlap_lines, loc='lower left', fontsize=9,
                  framealpha=0.9, title='Event Overlaps (dashed)', title_fontsize=9,
                  ncol=2 if len(overlap_lines) > 6 else 1)
    
    # Title
    norm = logs_df['norm'].iloc[0] if 'norm' in logs_df.columns else 'unknown'
    plt.title(f'{title}\n(norm={norm})', 
              fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    return fig


# ============================================================================
#  REALISTIC SCHEDULE PLOTTING — Silence-collapsing helpers
# ============================================================================

def _collapse_silence(logs_df, keep_boundary=3, min_collapse=10,
                      collapse_extinction=False, ext_keep_boundary=8):
    """Collapse long silence blocks (and optionally extinction), keeping boundary rows.

    Returns (filtered_df, breaks, real_trial_ticks).
    - filtered_df: subset of logs_df with a 'virtual_x' column
    - breaks: list of dicts {virtual_x, virtual_x_after, real_start, real_end,
              n_dropped, tag}
    - real_trial_ticks: list of (virtual_x, real_trial) for x-axis labeling
    """
    df = logs_df.copy()
    is_silence = df['Silence'].fillna(False).values
    tags = df['tag'].values

    # Identify contiguous silence blocks, sub-segmented by tag changes
    blocks = []  # (start_idx, end_idx, tag, boundary)
    i = 0
    n = len(df)
    while i < n:
        if is_silence[i]:
            block_tag = tags[i]
            j = i
            while j < n and is_silence[j] and tags[j] == block_tag:
                j += 1
            blocks.append((i, j, block_tag, keep_boundary))
            i = j
        else:
            i += 1

    # Optionally identify contiguous extinction blocks (non-silence, tag contains 'Ext')
    if collapse_extinction:
        i = 0
        while i < n:
            if not is_silence[i] and isinstance(tags[i], str) and 'Ext' in tags[i]:
                block_tag = tags[i]
                j = i
                while j < n and not is_silence[j] and tags[j] == block_tag:
                    j += 1
                blocks.append((i, j, 'Extinction', ext_keep_boundary))
                i = j
            else:
                i += 1
        # Sort blocks by start index so virtual_x assignment is correct
        blocks.sort(key=lambda b: b[0])

    # Determine which rows to drop (middle of long blocks)
    drop_indices = set()
    break_info = []  # collected after virtual_x assignment
    collapse_specs = []  # (start_idx, end_idx, tag, n_dropped, boundary)
    for start_idx, end_idx, block_tag, boundary in blocks:
        length = end_idx - start_idx
        if length <= min_collapse:
            continue  # keep all rows for short blocks
        # Keep first and last boundary rows, drop middle
        keep_start = start_idx + boundary
        keep_end = end_idx - boundary
        if keep_start >= keep_end:
            continue  # block too short to collapse meaningfully
        for k in range(keep_start, keep_end):
            drop_indices.add(k)
        collapse_specs.append((start_idx, end_idx, block_tag,
                               keep_end - keep_start, boundary))

    # Build filtered DataFrame with virtual_x
    keep_mask = np.ones(n, dtype=bool)
    for idx in drop_indices:
        keep_mask[idx] = False
    filtered = df[keep_mask].copy()
    filtered['virtual_x'] = np.arange(len(filtered))

    # Build break info — find where each collapse sits in virtual_x
    breaks = []
    for start_idx, end_idx, block_tag, n_dropped, boundary in collapse_specs:
        # The last kept row before the gap
        last_before = start_idx + boundary - 1
        # The first kept row after the gap
        first_after = end_idx - boundary
        # Find their virtual_x positions
        vx_before = filtered.loc[filtered.index == df.index[last_before],
                                 'virtual_x']
        vx_after = filtered.loc[filtered.index == df.index[first_after],
                                'virtual_x']
        if len(vx_before) > 0 and len(vx_after) > 0:
            breaks.append({
                'virtual_x': int(vx_before.iloc[0]),
                'virtual_x_after': int(vx_after.iloc[0]),
                'real_start': int(df.iloc[start_idx + boundary]['trial']),
                'real_end': int(df.iloc[end_idx - boundary - 1]['trial']),
                'n_dropped': n_dropped,
                'tag': block_tag,
            })

    # Build tick labels at phase boundaries + break edges
    real_trial_ticks = []
    trial_vals = filtered['trial'].values
    vx_vals = filtered['virtual_x'].values
    sil_vals = filtered['Silence'].fillna(False).values

    # Phase boundary ticks: first and last of each external phase
    prev_external = False
    for i_row in range(len(filtered)):
        is_ext = not sil_vals[i_row]
        if is_ext and not prev_external:
            real_trial_ticks.append((vx_vals[i_row], trial_vals[i_row]))
        if not is_ext and prev_external and i_row > 0:
            real_trial_ticks.append((vx_vals[i_row - 1],
                                     trial_vals[i_row - 1]))
        prev_external = is_ext
    # Last row if external
    if prev_external:
        real_trial_ticks.append((vx_vals[-1], trial_vals[-1]))

    # Break edge ticks
    for brk in breaks:
        real_trial_ticks.append((brk['virtual_x'], brk['real_start']))
        real_trial_ticks.append((brk['virtual_x_after'], brk['real_end']))

    # Deduplicate by virtual_x
    seen = set()
    unique_ticks = []
    for vx, rt in sorted(real_trial_ticks):
        if vx not in seen:
            unique_ticks.append((vx, rt))
            seen.add(vx)

    # Merge close ticks (< 3 vx-units apart) into "start→end" labels
    merged_ticks = []
    i = 0
    while i < len(unique_ticks):
        if i + 1 < len(unique_ticks):
            vx1, rt1 = unique_ticks[i]
            vx2, rt2 = unique_ticks[i + 1]
            if vx2 - vx1 < 3:
                merged_ticks.append(
                    ((vx1 + vx2) / 2, f"{int(rt1)}\u2192{int(rt2)}"))
                i += 2
                continue
        merged_ticks.append(
            (unique_ticks[i][0], str(int(unique_ticks[i][1]))))
        i += 1
    real_trial_ticks = merged_ticks

    return filtered, breaks, real_trial_ticks


def _draw_breaks(ax, breaks, y_min, y_max):
    """Draw visual break indicators at collapsed silence regions."""
    for brk in breaks:
        vx = brk['virtual_x']
        vx_after = brk['virtual_x_after']
        # Gray band
        ax.axvspan(vx + 0.3, vx_after - 0.3, alpha=0.12, color='#cccccc',
                   zorder=0)
        # Label
        tag_label = brk['tag']
        if tag_label == 'Silence':
            tag_label = 'Delay'
        is_ext = tag_label == 'Extinction'
        unit = 'trials' if is_ext else 'steps'
        mid_x = (vx + vx_after) / 2
        mid_y = y_min + 0.70 * (y_max - y_min)
        ax.text(mid_x, mid_y, f"{tag_label}\n({brk['n_dropped']} {unit})",
                ha='center', va='center', fontsize=8, fontstyle='italic',
                color='#888888', zorder=1)
        # Diagonal break marks at edges
        trans = blended_transform_factory(ax.transData, ax.transAxes)
        for edge_x in [vx + 0.3, vx_after - 0.3]:
            for y_frac in [0.0, 1.0]:
                ax.plot([edge_x - 0.3, edge_x + 0.3],
                        [y_frac - 0.02, y_frac + 0.02],
                        color='gray', linewidth=1.2, transform=trans,
                        clip_on=False, zorder=2)


def _detect_phases(filtered_df):
    """Detect experimental phases from tags, using virtual_x coordinates.

    Returns list of (label, start_vx, end_vx, color) tuples.
    """
    phase_defs = [
        ('Acq', 'Acquisition', 'red'),
        ('Retrieval', 'Retrieval', 'orange'),
        ('Ext', 'Extinction', 'blue'),
        ('Renewal', 'Renewal', 'green'),
        ('Test', 'Test', 'green'),
    ]
    phases = []
    for pattern, label, color in phase_defs:
        mask = filtered_df['tag'].str.contains(pattern, na=False)
        if mask.any():
            subset = filtered_df[mask]
            phases.append((label, subset['virtual_x'].min(),
                           subset['virtual_x'].max(), color))
    return phases


# ============================================================================
#  plot_realistic_schedule — Full-detail version
# ============================================================================

def plot_realistic_schedule(logs_df, title, keep_boundary=3, min_collapse=10,
                            figsize=(16, 7), show_overlaps=True,
                            collapse_extinction=False, ext_keep_boundary=8):
    """Full-detail realistic-schedule plot with silence collapsing.

    Same information as plot_ram_v16_results() but long silence periods
    are collapsed so the x-axis stays readable.
    """
    filtered, breaks, real_trial_ticks = _collapse_silence(
        logs_df, keep_boundary=keep_boundary, min_collapse=min_collapse,
        collapse_extinction=collapse_extinction,
        ext_keep_boundary=ext_keep_boundary)

    fig, ax1 = plt.subplots(figsize=figsize)
    is_silence = filtered['Silence'].fillna(False)
    vx = filtered['virtual_x'].values
    fear = filtered['F'].values
    nofear = filtered['N'].values
    silence = is_silence.values

    # Phase detection and background shading
    phases = _detect_phases(filtered)
    for label, start, end, color in phases:
        ax1.axvspan(start - 0.4, end + 0.4, alpha=0.08, color=color)

    # Draw silence collapse breaks
    f_max = max(logs_df['F'].max(), logs_df['N'].max())
    y_upper = max(1.15, f_max * 1.15)
    _draw_breaks(ax1, breaks, -0.1, y_upper)

    # Plot Fear/No-Fear lines in segments (opacity by silence status)
    i = 0
    while i < len(vx):
        j = i
        cur_sil = silence[i]
        while j < len(vx) and silence[j] == cur_sil:
            j += 1
        start_idx = max(0, i - 1) if cur_sil and i > 0 else i
        end_idx = min(j + 1, len(vx)) if cur_sil and j < len(vx) else j
        alpha = 0.3 if cur_sil else 1.0
        ax1.plot(vx[start_idx:end_idx], fear[start_idx:end_idx],
                 'r-', linewidth=2.5, alpha=alpha, zorder=5)
        ax1.plot(vx[start_idx:end_idx], nofear[start_idx:end_idx],
                 'b-', linewidth=2.5, alpha=alpha, zorder=5)
        i = j

    # Markers — external (filled) and silence (hollow)
    ext_mask = ~is_silence
    sil_mask = is_silence
    ax1.scatter(filtered.loc[ext_mask, 'virtual_x'],
                filtered.loc[ext_mask, 'F'],
                c='red', marker='o', s=60, zorder=6,
                edgecolors='darkred', linewidths=0.5, label='_nolegend_')
    ax1.scatter(filtered.loc[ext_mask, 'virtual_x'],
                filtered.loc[ext_mask, 'N'],
                c='blue', marker='s', s=60, zorder=6,
                edgecolors='darkblue', linewidths=0.5, label='_nolegend_')
    if sil_mask.any():
        ax1.scatter(filtered.loc[sil_mask, 'virtual_x'],
                    filtered.loc[sil_mask, 'F'],
                    facecolors='none', edgecolors='red', marker='o', s=40,
                    linewidths=1.5, alpha=0.5, zorder=6, label='_nolegend_')
        ax1.scatter(filtered.loc[sil_mask, 'virtual_x'],
                    filtered.loc[sil_mask, 'N'],
                    facecolors='none', edgecolors='blue', marker='s', s=40,
                    linewidths=1.5, alpha=0.5, zorder=6, label='_nolegend_')

    ax1.set_ylabel('Outcome Activity (Fear / No-Fear)', fontsize=12,
                    fontweight='bold')
    ax1.set_ylim(-0.1, y_upper)
    ax1.grid(True, alpha=0.3, linestyle='--')

    # X-axis: real trial numbers at phase boundaries
    if real_trial_ticks:
        tick_pos, tick_labels = zip(*real_trial_ticks)
        ax1.set_xticks(list(tick_pos))
        ax1.set_xticklabels([str(t) for t in tick_labels], fontsize=9)
    ax1.set_xlabel('Trial (real step number)', fontsize=12, fontweight='bold')

    # Secondary axis — event overlaps
    overlap_lines = []
    ax2 = ax1.twinx() if show_overlaps else None
    if show_overlaps:
        max_events = filtered['n_events'].max()
        colors_tab = plt.cm.tab10(np.linspace(0, 1, min(10, max_events)))
        markers_list = ['o', 's', '^', 'D', 'v', '<', '>', 'p', '*', 'h']
        for eid in range(max_events):
            overlaps_alive = []
            overlaps_dead = []
            for _, row in filtered.iterrows():
                ovl = row['overlaps']
                val = ovl[eid] if eid < len(ovl) else np.nan
                is_dead = False
                if not np.isnan(val):
                    ew = row.get('event_weights', {})
                    if isinstance(ew, dict) and eid in ew:
                        w = ew[eid]
                        if (w.get('w_fear', 0) + w.get('w_no', 0)) < DEAD_THRESHOLD:
                            is_dead = True
                if is_dead:
                    overlaps_alive.append(np.nan)
                    overlaps_dead.append(val)
                else:
                    overlaps_alive.append(val)
                    overlaps_dead.append(np.nan)
            overlaps_alive = np.array(overlaps_alive)
            overlaps_dead = np.array(overlaps_dead)
            c = colors_tab[eid % len(colors_tab)]
            m = markers_list[eid % len(markers_list)]
            has_alive = np.any(~np.isnan(overlaps_alive))
            has_dead = np.any(~np.isnan(overlaps_dead))
            if has_alive:
                line = ax2.plot(vx, overlaps_alive, linestyle='--',
                                linewidth=1.5, alpha=0.7, marker=m,
                                markersize=4, color=c, label=f'E{eid}',
                                zorder=3)
                overlap_lines.extend(line)
            if has_dead:
                label = f'E{eid}' if not has_alive else None
                ax2.plot(vx, overlaps_dead, linestyle=':',
                         linewidth=1.0, alpha=0.25, marker=m,
                         markersize=3, color='grey', label=label,
                         zorder=2)
        ax2.set_ylabel('Event Overlap', fontsize=12, fontweight='bold',
                        color='darkgreen')
        ax2.tick_params(axis='y', labelcolor='darkgreen')
        ax2.set_ylim(-0.05, 1.05)

    # Annotations at key trials
    _annotate_key_trials(ax2 if ax2 else ax1, filtered, phases)

    # Phase labels
    y_label = ax1.get_ylim()[1] * 0.65
    for label, start, end, color in phases:
        if label in ('Renewal', 'Test'):
            ax1.text(start, ax1.get_ylim()[1] * 0.85, label, ha='center',
                     fontsize=9, rotation=90, fontweight='bold')
        else:
            ax1.text((start + end) / 2, y_label, label, ha='center',
                     fontsize=10, fontweight='bold',
                     bbox=dict(boxstyle='round', facecolor='white', alpha=0.8,
                               edgecolor=color, linewidth=2))

    # Legends
    legend_elements = [
        Line2D([0], [0], color='red', linewidth=2.5, label='Fear'),
        Line2D([0], [0], color='blue', linewidth=2.5, label='No-Fear'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='red',
               markersize=8, markeredgecolor='darkred', markeredgewidth=0.5,
               linestyle='', label='External trial'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='none',
               markersize=8, markeredgecolor='red', markeredgewidth=1.5,
               linestyle='', label='Silence trial', alpha=0.5),
    ]
    outcome_legend = ax1.legend(handles=legend_elements, loc='lower left',
                                bbox_to_anchor=(0.0, 0.18), fontsize=10,
                                framealpha=0.9,
                                title='Outcomes', title_fontsize=10)
    ax1.add_artist(outcome_legend)
    if overlap_lines and ax2:
        ax2.legend(handles=overlap_lines, loc='lower left', fontsize=9,
                   framealpha=0.9, title='Event Overlaps', title_fontsize=9,
                   ncol=2 if len(overlap_lines) > 6 else 1)

    norm = logs_df['norm'].iloc[0] if 'norm' in logs_df.columns else 'unknown'
    plt.title(f'{title}\n(norm={norm})', fontsize=14, fontweight='bold',
              pad=20)
    plt.tight_layout()
    return fig


def _annotate_key_trials(ax, filtered, phases):
    """Add yellow annotation boxes at key trials (shared helper)."""
    ext_df = filtered[~filtered['Silence'].fillna(False)]
    key_vx = set()
    for label, start, end, _ in phases:
        subset = ext_df[(ext_df['virtual_x'] >= start) &
                        (ext_df['virtual_x'] <= end)]
        if len(subset) == 0:
            continue
        key_vx.add(subset['virtual_x'].iloc[0])
        key_vx.add(subset['virtual_x'].iloc[-1])
        if label == 'Extinction' and len(subset) > 1:
            key_vx.add(subset['virtual_x'].iloc[1])

    for row_idx, row in filtered.iterrows():
        if row['virtual_x'] not in key_vx:
            continue
        if row['Silence']:
            continue
        acts = row.get('activations_linked', {})
        if not isinstance(acts, dict) or len(acts) == 0:
            continue
        event_weights = row.get('event_weights', {})
        w_cs_fear = row.get('w_cs_fear', None)
        w_cs_no = row.get('w_cs_no', None)
        has_cs = w_cs_fear is not None and (w_cs_fear > 0 or w_cs_no > 0)

        significant = [(eid, a) for eid, a in acts.items() if a > 0.05]
        significant.sort(key=lambda x: x[1], reverse=True)
        for rank, (eid, act_val) in enumerate(significant[:3]):
            ovl = row['overlaps']
            if eid >= len(ovl) or np.isnan(ovl[eid]):
                continue
            # Check if this event is dead (greyed out)
            is_dead = False
            if isinstance(event_weights, dict) and eid in event_weights:
                w = event_weights[eid]
                if (w.get('w_fear', 0) + w.get('w_no', 0)) < DEAD_THRESHOLD:
                    is_dead = True
                text = (f"E{eid} a={act_val:.2f}\n"
                        f"wF={w.get('w_fear', 0):.2f} "
                        f"wN={w.get('w_no', 0):.2f}")
                if rank == 0 and has_cs:
                    text += f"\nCS: F={w_cs_fear:.2f} N={w_cs_no:.2f}"
            else:
                text = f"E{eid}\na={act_val:.2f}"
            y_off = 20 - rank * 15
            x_off = 5 + (rank % 2) * 10
            if is_dead:
                box_face, box_edge, box_alpha = 'lightgrey', 'grey', 0.4
                arrow_color, text_alpha = 'grey', 0.4
            else:
                box_face, box_edge, box_alpha = 'yellow', 'black', 0.8
                arrow_color, text_alpha = 'black', 1.0
            ax.annotate(text, xy=(row['virtual_x'], ovl[eid]),
                        xytext=(x_off, y_off), textcoords='offset points',
                        fontsize=7, alpha=text_alpha,
                        bbox=dict(boxstyle='round,pad=0.4',
                                  facecolor=box_face, alpha=box_alpha,
                                  edgecolor=box_edge, linewidth=0.5),
                        arrowprops=dict(arrowstyle='->', lw=0.8,
                                        color=arrow_color),
                        ha='left', zorder=10 if not is_dead else 5)


# ============================================================================
#  plot_realistic_schedule_paper — Publication-ready version
# ============================================================================

def plot_realistic_schedule_paper(logs_df, title, keep_boundary=3,
                                  min_collapse=10, figsize=(10, 4),
                                  show_overlaps=False,
                                  show_lifecycle=False,
                                  show_legend=True,
                                  collapse_extinction=False,
                                  ext_keep_boundary=8, contexts=None):
    """Paper-ready plot: minimal clutter, publication fonts, clean layout.
    contexts: the three context letters of the schedule (for example 'ABC'); when given, the phase labels read
    'Acquisition in A', 'Extinction in B', 'Test in C'."""
    filtered, breaks, real_trial_ticks = _collapse_silence(
        logs_df, keep_boundary=keep_boundary, min_collapse=min_collapse,
        collapse_extinction=collapse_extinction,
        ext_keep_boundary=ext_keep_boundary)

    fig, ax1 = plt.subplots(figsize=figsize)
    is_silence = filtered['Silence'].fillna(False)
    vx = filtered['virtual_x'].values
    fear = filtered['F'].values
    nofear = filtered['N'].values
    silence = is_silence.values

    # Phase shading
    phases = _detect_phases(filtered)
    for label, start, end, color in phases:
        ax1.axvspan(start - 0.4, end + 0.4, alpha=0.06, color=color)

    # Breaks
    f_max = max(logs_df['F'].max(), logs_df['N'].max())
    y_upper = max(1.15, f_max * 1.15)
    _draw_breaks(ax1, breaks, -0.1, y_upper)

    # Fear/No-Fear lines — external only at full opacity, silence lighter
    i = 0
    while i < len(vx):
        j = i
        cur_sil = silence[i]
        while j < len(vx) and silence[j] == cur_sil:
            j += 1
        start_idx = max(0, i - 1) if cur_sil and i > 0 else i
        end_idx = min(j + 1, len(vx)) if cur_sil and j < len(vx) else j
        alpha = 0.2 if cur_sil else 1.0
        ax1.plot(vx[start_idx:end_idx], fear[start_idx:end_idx],
                 'r-', linewidth=2.0, alpha=alpha, zorder=5)
        ax1.plot(vx[start_idx:end_idx], nofear[start_idx:end_idx],
                 'b-', linewidth=2.0, alpha=alpha, zorder=5)
        i = j

    # External markers only (no hollow silence markers)
    ext_mask = ~is_silence
    ax1.scatter(filtered.loc[ext_mask, 'virtual_x'],
                filtered.loc[ext_mask, 'F'],
                c='red', marker='o', s=40, zorder=6,
                edgecolors='darkred', linewidths=0.5, label='_nolegend_')
    ax1.scatter(filtered.loc[ext_mask, 'virtual_x'],
                filtered.loc[ext_mask, 'N'],
                c='blue', marker='s', s=40, zorder=6,
                edgecolors='darkblue', linewidths=0.5, label='_nolegend_')

    # Axes
    ax1.set_ylabel('Outcome Activity', fontsize=14)
    ax1.set_ylim(-0.1, y_upper)
    ax1.tick_params(axis='both', labelsize=12)
    ax1.grid(True, alpha=0.2, linestyle='--')
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False) if not show_overlaps else None

    if real_trial_ticks:
        tick_pos, tick_labels = zip(*real_trial_ticks)
        ax1.set_xticks(list(tick_pos))
        ax1.set_xticklabels([str(t) for t in tick_labels], fontsize=11,
                            rotation=45, ha='right')
    ax1.set_xlabel('Trial', fontsize=14)

    # Optional overlaps on secondary axis
    overlap_lines = []
    ax2 = None
    if show_overlaps:
        ax2 = ax1.twinx()
        max_events = filtered['n_events'].max()
        colors_tab = plt.cm.tab10(np.linspace(0, 1, min(10, max_events)))
        markers_list = ['o', 's', '^', 'D', 'v']
        for eid in range(max_events):
            oarr_alive = []
            oarr_dead = []
            for _, row in filtered.iterrows():
                ovl = row['overlaps']
                val = ovl[eid] if eid < len(ovl) else np.nan
                is_dead = False
                if not np.isnan(val):
                    ew = row.get('event_weights', {})
                    if isinstance(ew, dict) and eid in ew:
                        w = ew[eid]
                        if (w.get('w_fear', 0) + w.get('w_no', 0)) < DEAD_THRESHOLD:
                            is_dead = True
                if is_dead:
                    oarr_alive.append(np.nan)
                    oarr_dead.append(val)
                else:
                    oarr_alive.append(val)
                    oarr_dead.append(np.nan)
            oarr_alive = np.array(oarr_alive)
            oarr_dead = np.array(oarr_dead)
            c = colors_tab[eid % len(colors_tab)]
            m = markers_list[eid % len(markers_list)]
            has_alive = np.any(~np.isnan(oarr_alive))
            has_dead = np.any(~np.isnan(oarr_dead))
            if has_alive:
                line = ax2.plot(vx, oarr_alive, linestyle='--', linewidth=1.2,
                                alpha=0.6, marker=m, markersize=3, color=c,
                                label=f'E{eid}', zorder=3)
                overlap_lines.extend(line)
            if has_dead:
                label = f'E{eid}' if not has_alive else None
                ax2.plot(vx, oarr_dead, linestyle=':', linewidth=0.8,
                         alpha=0.25, marker=m, markersize=2, color='grey',
                         label=label, zorder=2)
        ax2.set_ylabel('Event Overlap', fontsize=14, color='darkgreen')
        ax2.tick_params(axis='y', labelcolor='darkgreen', labelsize=12)
        ax2.set_ylim(-0.05, 1.05)

    # Lifecycle markers (optional, on overlap axis)
    has_consolidation = False
    has_removal = False
    if show_lifecycle and show_overlaps and ax2 is not None:
        max_events = filtered['n_events'].max()
        colors_tab = plt.cm.tab10(np.linspace(0, 1, min(10, max_events)))
        for _, row in filtered.iterrows():
            rv = row['virtual_x']
            cons = row.get('consolidated_now', [])
            if isinstance(cons, list):
                for eid in cons:
                    ovl = row['overlaps']
                    if eid < len(ovl) and not np.isnan(ovl[eid]):
                        c = colors_tab[eid % len(colors_tab)]
                        ax2.scatter(rv, ovl[eid], marker='*', s=120, color=c,
                                    edgecolors='black', linewidths=0.8, zorder=8)
                        has_consolidation = True
            rem = row.get('removed_now', [])
            if isinstance(rem, list):
                for eid in rem:
                    ovl = row['overlaps']
                    if eid < len(ovl) and not np.isnan(ovl[eid]):
                        c = colors_tab[eid % len(colors_tab)]
                        ax2.scatter(rv, ovl[eid], marker='X', s=80, color=c,
                                    edgecolors='black', linewidths=0.8, zorder=8)
                        has_removal = True

    # Phase labels — above the plot area
    trans = blended_transform_factory(ax1.transData, ax1.transAxes)
    for label, start, end, color in phases:
        x_pos = start if label in ('Renewal', 'Test') else (start + end) / 2
        if contexts:
            where = {'Acquisition': contexts[0], 'Extinction': contexts[1], 'Renewal': contexts[2], 'Test': contexts[2]}
            label = f'{label} in {where[label]}' if label in where else label
        ax1.text(x_pos, 1.02, label, ha='center', va='bottom',
                 fontsize=11, fontweight='bold', color=color,
                 transform=trans)

    # Legend — above plot, horizontal
    legend_elements = [
        Line2D([0], [0], color='red', linewidth=2.0, label='Fear'),
        Line2D([0], [0], color='blue', linewidth=2.0, label='No-Fear'),
    ]
    if overlap_lines and ax2:
        legend_elements.extend(overlap_lines)
    if has_consolidation:
        legend_elements.append(
            Line2D([0], [0], marker='*', color='w', markerfacecolor='gray',
                   markersize=10, markeredgecolor='black', linestyle='',
                   label='Consolidated'))
    if has_removal:
        legend_elements.append(
            Line2D([0], [0], marker='X', color='w', markerfacecolor='gray',
                   markersize=8, markeredgecolor='black', linestyle='',
                   label='Removed'))
    if show_legend:
        ax1.legend(handles=legend_elements, loc='lower center',
                   bbox_to_anchor=(0.5, 1.10), ncol=len(legend_elements),
                   fontsize=10, framealpha=0.9, frameon=True)

    # No title — figure name set by caller
    plt.tight_layout()
    return fig


# ============================================================================
#  plot_realistic_schedule_reset_permanent — Event lifecycle markers
# ============================================================================

def plot_realistic_schedule_reset_permanent(logs_df, title, keep_boundary=3,
                                            min_collapse=10, figsize=(16, 7),
                                            collapse_extinction=False,
                                            ext_keep_boundary=8):
    """Full-detail plot extended with event lifecycle markers.

    - Star: event became permanent (consolidated_now)
    - X: event garbage-collected (removed_now)
    - Diamond: CS pathway consolidated (cs_consolidated_now)
    """
    filtered, breaks, real_trial_ticks = _collapse_silence(
        logs_df, keep_boundary=keep_boundary, min_collapse=min_collapse,
        collapse_extinction=collapse_extinction,
        ext_keep_boundary=ext_keep_boundary)

    fig, ax1 = plt.subplots(figsize=figsize)
    is_silence = filtered['Silence'].fillna(False)
    vx = filtered['virtual_x'].values
    fear = filtered['F'].values
    nofear = filtered['N'].values
    silence = is_silence.values

    # Phase shading
    phases = _detect_phases(filtered)
    for label, start, end, color in phases:
        ax1.axvspan(start - 0.4, end + 0.4, alpha=0.08, color=color)

    f_max = max(logs_df['F'].max(), logs_df['N'].max())
    y_upper = max(1.15, f_max * 1.15)
    _draw_breaks(ax1, breaks, -0.1, y_upper)

    # Fear/No-Fear lines
    i = 0
    while i < len(vx):
        j = i
        cur_sil = silence[i]
        while j < len(vx) and silence[j] == cur_sil:
            j += 1
        start_idx = max(0, i - 1) if cur_sil and i > 0 else i
        end_idx = min(j + 1, len(vx)) if cur_sil and j < len(vx) else j
        alpha = 0.3 if cur_sil else 1.0
        ax1.plot(vx[start_idx:end_idx], fear[start_idx:end_idx],
                 'r-', linewidth=2.5, alpha=alpha, zorder=5)
        ax1.plot(vx[start_idx:end_idx], nofear[start_idx:end_idx],
                 'b-', linewidth=2.5, alpha=alpha, zorder=5)
        i = j

    # Markers
    ext_mask = ~is_silence
    sil_mask = is_silence
    ax1.scatter(filtered.loc[ext_mask, 'virtual_x'],
                filtered.loc[ext_mask, 'F'],
                c='red', marker='o', s=60, zorder=6,
                edgecolors='darkred', linewidths=0.5, label='_nolegend_')
    ax1.scatter(filtered.loc[ext_mask, 'virtual_x'],
                filtered.loc[ext_mask, 'N'],
                c='blue', marker='s', s=60, zorder=6,
                edgecolors='darkblue', linewidths=0.5, label='_nolegend_')
    if sil_mask.any():
        ax1.scatter(filtered.loc[sil_mask, 'virtual_x'],
                    filtered.loc[sil_mask, 'F'],
                    facecolors='none', edgecolors='red', marker='o', s=40,
                    linewidths=1.5, alpha=0.5, zorder=6, label='_nolegend_')
        ax1.scatter(filtered.loc[sil_mask, 'virtual_x'],
                    filtered.loc[sil_mask, 'N'],
                    facecolors='none', edgecolors='blue', marker='s', s=40,
                    linewidths=1.5, alpha=0.5, zorder=6, label='_nolegend_')

    ax1.set_ylabel('Outcome Activity (Fear / No-Fear)', fontsize=12,
                    fontweight='bold')
    ax1.set_ylim(-0.1, y_upper)
    ax1.grid(True, alpha=0.3, linestyle='--')

    if real_trial_ticks:
        tick_pos, tick_labels = zip(*real_trial_ticks)
        ax1.set_xticks(list(tick_pos))
        ax1.set_xticklabels([str(t) for t in tick_labels], fontsize=9)
    ax1.set_xlabel('Trial (real step number)', fontsize=12, fontweight='bold')

    # Secondary axis — event overlaps + lifecycle markers
    ax2 = ax1.twinx()
    max_events = filtered['n_events'].max()
    colors_tab = plt.cm.tab10(np.linspace(0, 1, min(10, max_events)))
    markers_list = ['o', 's', '^', 'D', 'v', '<', '>', 'p', '*', 'h']

    overlap_lines = []
    for eid in range(max_events):
        oarr_alive = []
        oarr_dead = []
        for _, row in filtered.iterrows():
            ovl = row['overlaps']
            val = ovl[eid] if eid < len(ovl) else np.nan
            is_dead = False
            if not np.isnan(val):
                ew = row.get('event_weights', {})
                if isinstance(ew, dict) and eid in ew:
                    w = ew[eid]
                    if (w.get('w_fear', 0) + w.get('w_no', 0)) < DEAD_THRESHOLD:
                        is_dead = True
            if is_dead:
                oarr_alive.append(np.nan)
                oarr_dead.append(val)
            else:
                oarr_alive.append(val)
                oarr_dead.append(np.nan)
        oarr_alive = np.array(oarr_alive)
        oarr_dead = np.array(oarr_dead)
        c = colors_tab[eid % len(colors_tab)]
        m = markers_list[eid % len(markers_list)]
        has_alive = np.any(~np.isnan(oarr_alive))
        has_dead = np.any(~np.isnan(oarr_dead))
        if has_alive:
            line = ax2.plot(vx, oarr_alive, linestyle='--', linewidth=1.5,
                            alpha=0.7, marker=m, markersize=4, color=c,
                            label=f'E{eid}', zorder=3)
            overlap_lines.extend(line)
        if has_dead:
            label = f'E{eid}' if not has_alive else None
            ax2.plot(vx, oarr_dead, linestyle=':', linewidth=1.0,
                     alpha=0.25, marker=m, markersize=3, color='grey',
                     label=label, zorder=2)

    ax2.set_ylabel('Event Overlap', fontsize=12, fontweight='bold',
                    color='darkgreen')
    ax2.tick_params(axis='y', labelcolor='darkgreen')
    ax2.set_ylim(-0.05, 1.05)

    # Lifecycle markers on overlap curves
    has_consolidation = False
    has_removal = False
    has_cs_cons = False
    for _, row in filtered.iterrows():
        rv = row['virtual_x']
        # Consolidated events — star marker
        cons = row.get('consolidated_now', [])
        if isinstance(cons, list) and len(cons) > 0:
            for eid in cons:
                ovl = row['overlaps']
                if eid < len(ovl) and not np.isnan(ovl[eid]):
                    c = colors_tab[eid % len(colors_tab)]
                    ax2.scatter(rv, ovl[eid], marker='*', s=200, color=c,
                                edgecolors='black', linewidths=1.0, zorder=8)
                    has_consolidation = True
        # Removed events — X marker
        rem = row.get('removed_now', [])
        if isinstance(rem, list) and len(rem) > 0:
            for eid in rem:
                ovl = row['overlaps']
                if eid < len(ovl) and not np.isnan(ovl[eid]):
                    c = colors_tab[eid % len(colors_tab)]
                    ax2.scatter(rv, ovl[eid], marker='X', s=150, color=c,
                                edgecolors='black', linewidths=1.0, zorder=8)
                    has_removal = True
        # CS consolidated — diamond marker
        cs_cons = row.get('cs_consolidated_now', None)
        if cs_cons:
            ax2.scatter(rv, 0.95, marker='D', s=120, color='purple',
                        edgecolors='black', linewidths=1.0, zorder=8)
            has_cs_cons = True

    # Legends
    legend_elements = [
        Line2D([0], [0], color='red', linewidth=2.5, label='Fear'),
        Line2D([0], [0], color='blue', linewidth=2.5, label='No-Fear'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='red',
               markersize=8, markeredgecolor='darkred', markeredgewidth=0.5,
               linestyle='', label='External trial'),
    ]
    if has_consolidation:
        legend_elements.append(
            Line2D([0], [0], marker='*', color='w', markerfacecolor='gray',
                   markersize=12, markeredgecolor='black', linestyle='',
                   label='Consolidated'))
    if has_removal:
        legend_elements.append(
            Line2D([0], [0], marker='X', color='w', markerfacecolor='gray',
                   markersize=10, markeredgecolor='black', linestyle='',
                   label='Removed (GC)'))
    if has_cs_cons:
        legend_elements.append(
            Line2D([0], [0], marker='D', color='w', markerfacecolor='purple',
                   markersize=10, markeredgecolor='black', linestyle='',
                   label='CS consolidated'))
    outcome_legend = ax1.legend(handles=legend_elements, loc='lower left',
                                bbox_to_anchor=(0.0, 0.22), fontsize=10,
                                framealpha=0.9,
                                title='Outcomes & Lifecycle', title_fontsize=10)
    ax1.add_artist(outcome_legend)
    if overlap_lines:
        ax2.legend(handles=overlap_lines, loc='lower left', fontsize=9,
                   framealpha=0.9, title='Event Overlaps', title_fontsize=9,
                   ncol=2 if len(overlap_lines) > 6 else 1)

    # Phase labels
    y_label = ax1.get_ylim()[1] * 0.65
    for label, start, end, color in phases:
        if label in ('Renewal', 'Test'):
            ax1.text(start, ax1.get_ylim()[1] * 0.85, label, ha='center',
                     fontsize=9, rotation=90, fontweight='bold')
        else:
            ax1.text((start + end) / 2, y_label, label, ha='center',
                     fontsize=10, fontweight='bold',
                     bbox=dict(boxstyle='round', facecolor='white', alpha=0.8,
                               edgecolor=color, linewidth=2))

    norm = logs_df['norm'].iloc[0] if 'norm' in logs_df.columns else 'unknown'
    plt.title(f'{title}\n(norm={norm})', fontsize=14, fontweight='bold',
              pad=20)
    plt.tight_layout()
    return fig


def plot_extinction_then_test(e, tests, path=None):
    """e: log rows of the extinction trials shown (one per trial). tests: {context label: log row of the first test trial}.
    At the tone: the input to Fear (I_F + sum_EF) and the input to No-Fear (I_N + sum_EN). At the omission of the shock
    (grey band): the bump sent to No-Fear (arrow, from 0). Top row: the winner at the tone and at the omission."""
    from matplotlib.lines import Line2D
    RED, BLUE = '#d62728', '#1f4fd6'
    n = len(e); t = np.arange(1, n + 1)
    fear_in = (e.I_F + e.sum_EF).to_numpy(float); nofear_in = (e.I_N + e.sum_EN).to_numpy(float); bump = e.noUS_bump.to_numpy(float)
    letter = lambda fear: dict(s='F' if fear else 'n', color=RED if fear else BLUE)
    fig, ax = plt.subplots(figsize=(9.6, 4.7)); top = 2.62; ymax = top + 0.5; band = (top - 0.17) / ymax
    ax.plot(t, fear_in, '-o', color=RED, lw=2.2, ms=6.5, zorder=4); ax.plot(t, nofear_in, '-s', color=BLUE, lw=2.2, ms=6, zorder=4)
    for k in range(n):
        ax.text(t[k], top, ha='center', va='center', fontsize=11.5, fontweight='bold', **letter(e.outcome.iloc[k] == 'Fear'))
        if bump[k] == 0:
            continue
        xo = t[k] + 0.5
        ax.axvspan(xo - 0.2, xo + 0.2, ymax=band, color='0.91', lw=0, zorder=0)
        ax.plot([t[k], xo], [fear_in[k]] * 2, ':', color=RED, lw=1.1, zorder=2)
        ax.annotate('', xy=(xo, bump[k]), xytext=(xo, 0), zorder=3, arrowprops=dict(arrowstyle='-|>', color=BLUE, lw=1.2, alpha=0.75, shrinkA=0, shrinkB=0))
        ax.text(xo, top, ha='center', va='center', fontsize=11.5, fontweight='bold', **letter(e.F_learned.iloc[k] > e.N_learned.iloc[k]))
    x0 = n + 2.7; xs = {lab: x0 + 1.4 * i for i, lab in enumerate(tests)}
    ax.axvspan(x0 - 0.7, x0 + 1.4 * (len(tests) - 1) + 0.7, ymax=band, color='#e9f3e6', lw=0, zorder=0)
    ax.text(n + 1.25, 0.68, '...', ha='center', va='center', fontsize=16, color='0.35'); ax.text(n + 1.25, 0.42, 'next day', ha='center', va='center', fontsize=9, color='0.35')
    for lab, xp in xs.items():
        r = tests[lab]; xf = float(r.I_F + r.sum_EF); xn = float(r.I_N + r.sum_EN)
        ax.plot([xp, xp], [min(xf, xn), max(xf, xn)], '-', color='0.6', lw=1, zorder=2)
        ax.plot([xp], [xf], 'o', color=RED, ms=8, zorder=4); ax.plot([xp], [xn], 's', color=BLUE, ms=7.5, zorder=4)
        ax.text(xp, top, ha='center', va='center', fontsize=11.5, fontweight='bold', **letter(r.outcome == 'Fear'))
    ax.text(0.8, top + 0.3, 'Extinction in B: winner at the CS (the response), then at the omitted shock (grey)', ha='left', va='center', fontsize=9, color='0.2')
    ax.text(np.mean(list(xs.values())), top + 0.3, 'Test: response at the first CS', ha='center', va='center', fontsize=9, color='0.2')
    ax.annotate('relief (rebound):\nas large as the\nshock expected', xy=(1.5, 1.75), xytext=(1.95, 2.08), fontsize=9.3, color=BLUE, ha='left', va='center',
                arrowprops=dict(arrowstyle='-', color=BLUE, lw=0.8))
    ax.text(2.25, 1.2, 'shock expected: less and less,\nas the safety recalled\ninhibits the input to Fear', color=RED, fontsize=9.6, ha='left', va='bottom', linespacing=1.15)
    ax.text(7.0, 1.24, 'safety recalled: more and more,\ntaught by each relief', color=BLUE, fontsize=9.6, ha='left', va='bottom', linespacing=1.15)
    ax.set_xlim(0.5, x0 + 1.4 * (len(tests) - 1) + 0.75); ax.set_ylim(0, ymax); ax.set_yticks(np.arange(0, 2.6, 0.5))
    ax.set_xticks(list(t) + list(xs.values())); ax.set_xticklabels([str(i) for i in t] + list(xs), fontsize=9.5)
    ax.set_ylabel('Input', fontsize=12); ax.set_xlabel('Extinction trial', fontsize=11, x=0.33); ax.spines[['top', 'right']].set_visible(False)
    handles = [Line2D([0], [0], color=RED, marker='o', lw=2.2, ms=6.5, label='Input to Fear at the CS'),
               Line2D([0], [0], color=BLUE, marker='s', lw=2.2, ms=6, label='Input to No-Fear at the CS'),
               Line2D([0], [0], color=BLUE, marker=r'$\uparrow$', lw=0, ms=11, label='Relief at the omitted shock, sent to No-Fear'),
               Line2D([0], [0], color='0.3', marker='$F$', lw=0, ms=8, label='F: Fear wins    n: No-Fear wins')]
    ax.legend(handles=handles, frameon=False, fontsize=9.3, ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.2))
    if path:
        fig.savefig(path, bbox_inches='tight')
    return fig
