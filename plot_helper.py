import numpy as np
import matplotlib.pyplot as plt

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


