"""Write the appendix tables of the revision as LaTeX, from the csv files of the notebooks.
Run from this folder after the notebooks: python make_tex_tables.py
The tables go to tex_tables/ in this folder. To write them elsewhere, set RAM_TABLES_OUT."""
import os
import pandas as pd

OUT = os.environ.get('RAM_TABLES_OUT', 'tex_tables')
os.makedirs(OUT, exist_ok=True)
TESTS = [('Acq', 'Acquisition'), ('Ext', 'Extinction'), ('Renewal', 'Renewal'),
         ('SR short', 'SR short'), ('SR long', 'SR long'),
         ('MS short', 'Monfils-Schiller short'), ('MS long', 'Monfils-Schiller long'),
         ('ABA', 'ABA'), ('ABB', 'ABB'), ('ABC', 'ABC'), ('AAB', 'AAB'), ('AAA', 'AAA'),
         ('reinst_B5', 'Reinstatement, 5 shocks in B'), ('reinst_A5', 'Reinstatement, 5 shocks in A'),
         ('reinst_A3', 'Reinstatement, 3 shocks in A'), ('reinst_ctrl', 'Reinstatement, no shock')]


MARK = {'F': r'\fearmark', 'n': r'\nofearmark'}


def cell(g, expected):
    """Outcomes over the test trials, per run pattern: a filled circle for Fear, an open one for No-Fear, the scored
    (first) trial set apart, then a check mark when it is the expected outcome and a cross when it is not."""
    letter = {'Fear': 'F', 'No-Fear': 'n'}
    s = g.test_trials.fillna('')
    s = s.where(s != '', g.outcome.map(letter))
    counts = s.value_counts()
    parts = []
    for pattern, n in counts.items():
        verdict = r'\testpass' if pattern[0] == letter[expected] else r'\testfail'
        text = r'\trialresult{%s}{%s}{%s}' % (MARK[pattern[0]], ''.join(MARK[c] for c in pattern[1:]), verdict)
        parts.append(text if len(counts) == 1 else f'{text} ({n})')
    return ', '.join(parts)


STEPS = ['fixed bump (main text)', 'proportional bump, main-text links', 'graded inhibition, no links',
         'graded inhibition, links after fear (reference)']      # the four steps of notebook 1, section 1
SWEEP_ROW = {'proportional bump, main-text links': 'proportional bump, main-text links', 'graded inhibition, no links': 'no links',
             'graded inhibition, links after fear (reference)': 'reference'}


def table_rules():
    """The 16 scored tests at the four steps of the appendix, each at its own sharpness: the fixed bump of the main text
    (beta 1), the proportional bump with the links of the main text (beta 6), graded inhibition without links (beta 3)
    and graded inhibition with asymmetric links (REFERENCE in the model file, beta 3)."""
    rows = pd.read_csv('tables/appendix_rules_rows.csv')
    sweep = pd.read_csv('tables/appendix_sharpness_rows.csv')
    columns = [rows[rows.config == label] for label in STEPS]
    assert all(len(c) for c in columns)
    names = [n for n, _ in TESTS]
    # each step of the table is also a row of the sharpness sweep: check that the two runs give the same outcomes
    for label, key in SWEEP_ROW.items():
        g = rows[(rows.config == label) & rows.name.isin(names)].set_index(['name', 'seed'])
        other = sweep[(sweep.config == key) & (sweep.beta == g.beta.iloc[0]) & sweep.name.isin(names)].set_index(['name', 'seed']).reindex(g.index)
        assert (other.outcome == g.outcome).all() and (other.test_trials.fillna('') == g.test_trials.fillna('')).all(), label
    lines = []
    for i, (name, label) in enumerate(TESTS):
        expected = rows[rows.name == name].expected.iloc[0]
        cells = [cell(c[c.name == name], expected) for c in columns]
        if i == 7:
            lines.append(r'\midrule')
        lines.append(' & '.join([label, expected] + cells) + r' \\')
    passed = []
    for c in columns:
        r = c[c.name.isin(names)]
        per_run = (r.outcome == r.expected).groupby(r.seed).sum()
        passed.append(f'{per_run.min()}' if per_run.min() == per_run.max() else f'{per_run.min()} to {per_run.max()}')
    n_seeds = rows.seed.nunique()
    betas = [f'{c.beta.iloc[0]:g}' for c in columns]
    runs_note = ' When the %d runs differ, the number of runs is given in parentheses.' % n_seeds if any('} (' in l for l in lines) else ''
    tex = r"""%% Marks of this table. They need \usepackage{pifont} in the preamble (xcolor is already loaded).
\definecolor{trialpass}{HTML}{2C6A46}
\definecolor{trialfail}{HTML}{A33B35}
\DeclareRobustCommand{\fearmark}{\makebox[.78em]{$\bullet$}}
\DeclareRobustCommand{\nofearmark}{\makebox[.78em]{$\circ$}}
\DeclareRobustCommand{\testpass}{\textcolor{trialpass}{\ding{51}}}
\DeclareRobustCommand{\testfail}{\textcolor{trialfail}{\ding{55}}}
%% #1: the scored (first) trial, #2: the trials that follow, #3: \testpass or \testfail
\DeclareRobustCommand{\trialresult}[3]{\makebox[5.05em][l]{#1\hspace{.25em}#2}\hspace{.30em}\makebox[.9em][c]{#3}}
\begin{table}[H]
\centering
\caption{\rev{Outcomes of the %d tests under the fixed bump of the main text, the proportional bump with the symmetric links of the main text, and under graded inhibition, without links and with asymmetric links (Section~\ref{app:ext:links}). Each configuration is run at its own retrieval sharpness $\beta$. The first seven tests are those of the main text. \fearmark~Fear and \nofearmark~No-Fear mark the outcomes of the first six successive test trials (the first one is scored). Instead, for acquisition and extinction, the retained outcome is that of the last trial of the phase (what the model ended up learning). \testpass~Expected outcome matched; \testfail~expected outcome not matched.%s}}
\label{tab:app:rules}
\small
\setlength{\tabcolsep}{6pt}
\renewcommand{\arraystretch}{0.75}
\resizebox{\textwidth}{!}{%%
\begin{tabular}{@{} l l c c c c @{}}
\toprule
 & & Fixed bump & Proportional bump & \multicolumn{2}{c}{Graded inhibition} \\
\cmidrule(lr){5-6}
 & & Main text & Symmetric links & No links & Asymmetric links \\
Test & Expected & $\beta = %s$ & $\beta = %s$ & $\beta = %s$ & $\beta = %s$ \\
\midrule
%s
\midrule
\textbf{Tests passed (of %d)} & & \textbf{%s} & \textbf{%s} & \textbf{%s} & \textbf{%s} \\
\bottomrule
\end{tabular}%%
}
\end{table}
""" % (len(TESTS), runs_note, *betas, '\n'.join(lines), len(TESTS), *passed)
    with open(os.path.join(OUT, 'tab_app_rules.tex'), 'w') as f:
        f.write(tex)
    print(tex)


ABLATION_ROWS = [('reference', r'Asymmetric links'),
                 ('links in both directions', r'\quad links in both directions'),
                 ('links formed in any silence', r'\quad links formed in any silence'),
                 ('graded inhibition, main-text links', r'\quad both changes: the symmetric links of the main text'),
                 ('no links', r'\quad no links'),
                 ('link learning rate 1', r'\quad link learning rate of 1 instead of 0.30'),
                 ('link learning rate 4', r'\quad link learning rate of 4 instead of 0.30'),
                 ('link learning rate 30', r'\quad link learning rate of 30 instead of 0.30'),
                 ('time code of 3000 steps', r'\quad time code of 3000 steps instead of 40')]
BOLD_ROWS = ('reference', 'time code of 3000 steps')   # pass all tests with the link learning rate of the main text
SHORT = {'reinst_A3': 'Reinst. A3', 'reinst_A5': 'Reinst. A5', 'reinst_B5': 'Reinst. B5', 'reinst_ctrl': 'Reinst. no shock',
         'Acq': 'Acquisition', 'Ext': 'Extinction'}      # the other tests keep their name


def table_ablations():
    """Graded inhibition with asymmetric links (the reference), then the reference with one part changed per row; the
    symmetric links of the main text change two parts."""
    t = pd.read_csv('tables/tab_appendix_ablations.csv').set_index('config')
    n_seeds = pd.read_csv('tables/appendix_rules_rows.csv').seed.nunique()

    def failed(s):
        if s == 'none':
            return 'none'
        out = []
        for item in s.split(', '):
            name, n = item.rsplit(' (', 1)
            out.append(SHORT.get(name, name) if int(n[:-1]) == n_seeds else f'{SHORT.get(name, name)} ({n}')
        return ', '.join(out)

    def safety_lead(s):
        v = [-float(x) + 0.0 for x in str(s).split(' to ')]
        lo, hi = min(v), max(v)
        if max(abs(lo), abs(hi)) < 0.0005:
            return 'tie'
        if max(abs(lo), abs(hi)) < 0.01:                                         # small leads keep a third decimal
            return f'{lo:.3f}' if round(lo, 3) == round(hi, 3) else f'{lo:.3f} to {hi:.3f}'
        return f'{lo:.2f}' if round(lo, 2) == round(hi, 2) else f'{lo:.2f} to {hi:.2f}'

    def rng(s):
        return {'none': 'none', '2, 2.5 to 100': '2 and 2.5 to 100'}.get(s, s)

    lines = []
    for i, (key, label) in enumerate(ABLATION_ROWS):
        r = t.loc[key]
        if i == 1:
            lines.append(r'\midrule')
            lines.append(r'\multicolumn{3}{@{} l}{\textit{Asymmetric links, with one change:}} \\')
        cells = [label, rng(r['sharpness range with all tests']), failed(r['failed at beta 3 (runs)'])]
        if key in BOLD_ROWS:
            indent = r'\quad ' if label.startswith(r'\quad ') else ''
            cells = [indent + r'\textbf{%s}' % label[len(indent):]] + [r'\textbf{%s}' % c for c in cells[1:]]
        lines.append(' & '.join(cells) + r' \\')
    tex = r"""\begin{table}[H]
\centering
\caption{\rev{Stability across retrieval sharpness under graded inhibition. First row: the asymmetric links of Section~\ref{app:ext:links}. Rows below: asymmetric links with one change per row; the symmetric links of the main text combine the two changes listed above them. Range of $\beta$: values at which all 16 tests pass in all %d runs (21 values from 1 to 100). Tests failed at $\beta = 3$: in all %d runs unless a number of runs is given; MS: Monfils-Schiller; Reinst.: reinstatement, with the context and number of shocks. Bold: the two configurations that pass all 16 tests with the link learning rate of the main text, namely the reference configuration and the same with a time code of 3000 steps, in which the two votes no longer tie in AAA (Section~\ref{app:ext:renewal}).}}
\label{tab:app:ablations}
\resizebox{\textwidth}{!}{%%
\begin{tabular}{@{} l l l @{}}
\toprule
Links & Range of $\beta$ with all 16 tests & Tests failed at $\beta = 3$ \\
\midrule
%s
\bottomrule
\end{tabular}%%
}
\end{table}
""" % (n_seeds, n_seeds, '\n'.join(lines))
    with open(os.path.join(OUT, 'tab_app_ablations.tex'), 'w') as f:
        f.write(tex)
    print(tex)


def table_params():
    """Values that differ from Table tab:config of the main text (set in appendix_config and REFERENCE of the model file)."""
    tex = r"""\begin{table}[H]
\centering
\caption{\rev{Settings of this appendix that differ from the main text (Table~\ref{tab:config}). Symmetric and asymmetric links are defined in Section~\ref{app:ext:links}.}}
\label{tab:app:params}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{} l l l l l @{}}
\toprule
 & & & \multicolumn{2}{c}{Graded inhibition} \\
\cmidrule(lr){4-5}
 & Main text & Proportional bump & no links & asymmetric links \\
\midrule
Retrieval sharpness $\beta$ & 1 & 6 & 3 & 3 \\
No-US bump $\delta_N$ & 2.0 & $g \cdot v_{\text{NoUS}}$, $g = 6$ & $I_F + E_F$ (input to Fear at the CS) & $I_F + E_F$ (input to Fear at the CS) \\
Decay of non-US events $w_{\text{decay\_rate}}$ & 0.003 & 0.003 & 0.0006 & 0.0006 \\
Links between events & symmetric & symmetric & none & asymmetric \\
\bottomrule
\end{tabular}%
}
\end{table}
"""
    with open(os.path.join(OUT, 'tab_app_params.tex'), 'w') as f:
        f.write(tex)
    print(tex)


if __name__ == '__main__':
    table_rules()
    table_ablations()
    table_params()
