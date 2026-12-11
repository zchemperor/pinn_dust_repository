# Derived result tables

Machine-readable versions of the numbers reported in *Evaluating wind-informed regularization for spatial prediction of Last Glacial Maximum dust deposition under geographical holdouts* (submitted to *Earth Science Informatics*).

All tables summarize frozen predictions on the unstandardized base-10 log-deposition scale. No table contains record-level targets or predictions.

**Tasks.** `outer_north_america`, `outer_east_asia`, `outer_tropical_atlantic_africa` are the regional holdouts; `stress_leave_south`, `stress_leave_tropics`, `stress_leave_north_excluding_p2dev` are the broad leave-region tests.

**Models.** Wind-PINN, Diffusion-PINN (zero wind), Relative-D, No-PDE MLP, GP/RBF, GP-sphere, PDE-MAP, Shrink-MLP and the training-mean constant. `E` denotes the five-seed ensemble prediction and `S` the mean of the five per-seed metrics. These are different quantities: for the tropical Atlantic-Africa task the wind and zero-wind models rank differently under `E` and `S`, and both orderings are reported.

| File | Content | Manuscript reference |
|---|---|---|
| `Table_S1_test_overlap_matrix.csv` | Held-out records shared between each pair of tasks | Methods, spatial holdouts; Limitations |
| `Table_S2_development_decision_log.csv` | Dated configuration decisions and the target values each one used | Methods, prior target exposure |
| `Table_S3_results_all_tasks.csv` | `S` and `E` RMSE and MAE for every model in all six tasks | Results; complements Tables 2 and 4 |
| `Table_S4_distance_cutoff_subsets.csv` | Errors of existing predictions either side of 500, 1000 and 2000 km nearest-training-distance cutoffs | Results, spatial support |
| `Table_S5_level_structure_diagnostics.csv` | Prediction spread, distance from the training mean, Pearson and Spearman correlation, and MSE decomposition for `E`, `S` and deterministic predictors | Table 6 |
| `Table_S6_rank_correlation_intervals.csv` | Coordinate-cluster bootstrap intervals for the correlations in Table S5 | Table 6 |
| `Table_S7_two_level_bootstrap_contrasts.csv` | Core contrasts with intervals that resample seeds and exact-coordinate groups | Tables 3 and 5 |
| `Table_S8_conditional_paired_contrasts.csv` | All paired contrasts conditional on the fitted models, under three resampling and weighting schemes | Sensitivity analyses |
| `Table_S9_unstable_run_sensitivity.csv` | `S` contrasts after dropping seeds whose objective moved by more than 10% over the final 30,000 updates | Results, fixed-budget behaviour |
| `Table_S10_followup_control_contrasts.csv` | Two-level contrasts for Shrink-MLP (lambda = 10, 1, 0.1) and fixed-`D` zero wind, including Shrink versus No-PDE and the training mean | Table 7 |
| `Table_S11_followup_control_metrics.csv` | `E` and `S` RMSE of the follow-up controls and both Gaussian-process baselines | Tables 2 and 7 |
| `Table_S12_followup_level_structure.csv` | Spread, bias, rank correlation and MSE decomposition for the follow-up predictors | Results, level versus structure |
| `Table_S13_followup_rank_correlation_difference.csv` | Paired Spearman differences, Wind-PINN minus Shrink-MLP | Results, level versus structure |
| `Table_S14_followup_decisions.json` | Pre-specified decision rules and their outcomes | Methods; Results |

Bootstrap intervals are nominal 95% percentile intervals from 20,000 draws and are not adjusted for multiple comparisons. Differences are model minus reference; negative values favour the named model.

These tables were produced by the scripts listed in the repository README (`analyze_v5_revision_phase1.py` for S1, S3, S5-S7 and S9; `analyze_v5_phase2.py` for S10-S14; `export_supplementary_tables.py` for the CSV export).
