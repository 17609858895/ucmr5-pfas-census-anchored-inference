# Figure numbering

Plotting scripts keep their original output names so that the rebuild and audit steps stay reproducible. The submitted figures are numbered as follows.

| Script output | Submitted figure | Script |
|---|---|---|
| `Fig_1` | Fig. 1 (panel d from `fig1_cell_summary.csv`, written by `analysis/f01b_cell_summary.py`) | `plotting/generate_refined_figures.py` |
| `Fig_2` | Fig. 2 | `strengthening/spatial/render_spatial_figures.py` |
| `Fig3_anchor_method` | Fig. 3 (panel a drawn by `pictorial_scene.py` through `refine_mechanism_round3.workflow3`; same scene as the graphical abstract) | `plotting/generate_refined_figures.py` |
| `Fig_4` | Fig. 4 | `plotting/generate_refined_figures.py` |
| `Fig_5` | Fig. 5 | `render_upgraded_figures.py --only 5` |
| `Fig_6` | Fig. 6 | `strengthening/external/render_external_figures.py` |
| `Fig_7` | Fig. 7 (panel e: allocation × sampling-depth MSE grid) | `render_upgraded_figures.py --only 7` (adds `strengthening/method/external_neyman_two_phase.py` results) |
| `Fig_S4` (spatial diagnostics) | Fig. S1 | `strengthening/spatial/render_spatial_figures.py` |
| `Fig_S2` | Fig. S2 | `plotting/generate_refined_figures.py` |
| `FigS3_partA` (interval and completion sensitivities) + `FigS3_partB` (completion and inference sensitivities) | Fig. S3 (a–d, e–j) | `plotting/refine_jhm_figures.py --only S3M`, `strengthening/method/render_method_figures.py --only merged-si`, then `compose_si_fig3.py` |
| `Fig_S3` (burden and cost scenarios) | Fig. S4 | `plotting/generate_refined_figures.py` |
| `Fig_S5` | Fig. S5 | `strengthening/external/render_external_figures.py` |
| `Fig_S6` (validation under geographic shift) | Fig. S6 | `strengthening/revision/render_revision_figures.py` |
| `Fig_S7` (interpretation of the national predictor) | Fig. S7 | `strengthening/revision/render_revision_figures.py` |
| `Graphical_Abstract` | Graphical abstract | `draw_graphical_abstract.py --outdir <new folder>`; also dispatched by `render_upgraded_figures.py --only GA` |

The same-depth Neyman comparison in Fig. 7 and Table S16 is produced by

```
python -m strengthening.method.external_neyman_two_phase --cohort <external_schedule_systems.csv> --primary <external_primary_R12_B300.csv> --out <output folder>
```
