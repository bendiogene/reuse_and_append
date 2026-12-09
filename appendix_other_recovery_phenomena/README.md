# Code of the appendix "Other Forms of Recovery from Extinction"

This self-contained folder reproduces the numbers, figures and tables of the last appendix of the paper. 

| File | Content |
|---|---|
| `RAM_novelty_SR_newborn_schedule_real_revision.py` | A copy of the model of the main text plus the rules of the appendix, all off by default. `appendix_config(**REFERENCE, beta=REFERENCE_BETA)` gives the reference configuration: graded inhibition, asymmetric links, beta = 3. |
| `plot_helper.py` | Plots |
| `appendix_1_rules.ipynb` | The 16 tests under the fixed bump, the proportional bump and graded inhibition; retrieval sharpness; ablations |
| `appendix_2_monfils_schiller.ipynb` | Monfils-Schiller effect: links, replay, delay |
| `appendix_3_renewal.ipynb` | Size of renewal in ABA, ABC and AAB; recovery in AAA against the delay |
| `appendix_4_main_text_results.ipynb` | Conclusions of the main text under the reference configuration |
| `appendix_5_size_of_renewal.ipynb` | What decides the size of renewal; the exploratory changes of "Open Questions" |
| `revision_controls.ipynb` | Controls of the main text: number of retrieval presentations, number of acquisition trials, plasticity floor |
| `make_tex_tables.py` | Writes the LaTeX tables to `tex_tables/` from the csv files of `tables/` |

Where each part of the paper/appendix is computed:

| Paper | Notebook |
|---|---|
| Nine Additional Tests; table of the 16 tests | `appendix_1_rules`, section 1 |
| The Fixed Bump; A Bump Proportional to Safety | `appendix_1_rules`, sections 1 and 2 |
| Graded Inhibition, with its figure | `appendix_1_rules`, section 1 |
| Asymmetric Links Recover the Monfils-Schiller Effect; table of stability across retrieval sharpness | `appendix_1_rules`, sections 2 and 3; `appendix_2_monfils_schiller`, section 1 |
| Schedules illustration | `appendix_3_renewal`, section 5 |
| Graded Inhibition Preserves the Conclusions of the Main Text | `appendix_2_monfils_schiller`, section 2; `appendix_4_main_text_results` |
| Size of Renewal and Recovery Over Time | `appendix_3_renewal`, sections 1, 3, 4 and 6; `appendix_5_size_of_renewal`, sections 1 and 2 |
| Open Questions | `appendix_5_size_of_renewal`, sections 3 to 6 |
| Main text: Schedules, Overview, the "Controls" paragraph, the plasticity floor | `revision_controls` |

Each result is computed over 10 runs (seeds 101 to 110). Run the notebooks from this folder, then `python make_tex_tables.py`.
Requirements: Python 3, numpy, pandas, matplotlib, Jupyter.
