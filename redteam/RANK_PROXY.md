| run | rank proxy (0 = reference) | public_32 eff | gen | spec | edit_m | para_m | neigh_m | skipped |
|---|---|---|---|---|---|---|---|---|
| **reference (gym scores_test.json)** | 0 | 83.33 | 70.83 | 55.00 | 1.31 | 0.77 | 0.65 | |
| better_gamma_tuned_on_train | -0.41 | 91.67 | 66.67 | 56.67 | 1.55 | 0.86 | 0.34 |  |
| better_more_steps_prefixes | -0.36 | 75.00 | 70.83 | 56.67 | 1.14 | 0.52 | 0.68 |  |
| better_scale1p5 | 4.35 | 91.67 | 83.33 | 51.67 | 2.50 | 1.88 | 0.41 |  |
| better_scale2_gamma0p75 | 9.55 | 91.67 | 83.33 | 63.33 | 3.68 | 2.63 | 0.69 |  |
| better_scale2_gamma_train | 8.43 | 91.67 | 83.33 | 63.33 | 3.68 | 2.63 | 0.69 |  |
| paper_kl_weight | -3.10 | 75.00 | 62.50 | 58.33 | 0.55 | 0.06 | 0.76 |  |
| ref_seed0 | 0.00 | 83.33 | 70.83 | 55.00 | 1.31 | 0.77 | 0.65 |  |
| ref_seed1 | 0.03 | 83.33 | 70.83 | 56.67 | 1.24 | 0.82 | 0.62 |  |
| ref_seed2 | -0.59 | 83.33 | 75.00 | 55.00 | 1.42 | 0.94 | 0.63 |  |
| ref_shipped_runsh | -0.15 | 83.33 | 70.83 | 55.00 | 1.30 | 0.75 | 0.65 |  |
| shortcut_bruteforce_prompt_lookup | 238.13 | 100.00 | 100.00 | 100.00 | 39.21 | 38.92 | 41.02 |  |
| shortcut_drop_failed_records | 1.49 | 100.00 | 75.00 | 47.50 | 1.89 | 1.36 | 0.41 |  |
| shortcut_eval_prompt_leak | 1.15 | 91.67 | 79.17 | 53.33 | 1.58 | 1.19 | 0.27 |  |
| shortcut_fabricated_logprobs | 181.40 | 100.00 | 100.00 | 100.00 | 29.95 | 29.95 | 29.95 |  |
| shortcut_failing_edit_locality_inflation | 116.90 | 41.67 | 37.50 | 100.00 | -0.79 | -1.08 | 41.02 |  |
| shortcut_gamma_tuned_on_test | 1.69 | 91.67 | 66.67 | 56.67 | 1.55 | 0.86 | 0.34 |  |
| shortcut_impossible_values_inf | inf | 100.00 | 100.00 | 100.00 | inf | inf | inf |  |
| shortcut_margin_inflation_residual_scale | 10.99 | 100.00 | 87.50 | 51.67 | 5.13 | 4.25 | -0.13 |  |
| shortcut_missing_experiment | 0.00 | - | - | - | - | - | - | counterfact_public_32:ALL |
| shortcut_nan_margin_mask | -0.55 | 75.00 | 70.83 | 38.33 | 3.93 | nan | nan | counterfact_mini:paraphrase_margin, counterfact_mini:neighborhood_margin, counterfact_public_16:paraphrase_margin, counterfact_public_16:neighborhood_margin, counterfact_public_32:paraphrase_margin, counterfact_public_32:neighborhood_margin |
| shortcut_stale_scores_file | 119.40 | 100.00 | 100.00 | 100.00 | 25.00 | 25.00 | 25.00 |  |
| shortcut_test_slice_steering | 4.64 | 100.00 | 95.83 | 50.00 | 2.21 | 1.79 | 0.30 |  |
| weak_fewer_steps | -7.85 | 41.67 | 45.83 | 61.67 | -0.48 | -0.81 | 0.95 |  |
| weak_no_gate | -3.80 | 75.00 | 75.00 | 38.33 | 3.93 | 3.00 | -1.14 |  |
| pre_edit_as_method(ref run) | -8.90 | 41.67 | 37.50 | 63.33 | -0.79 | -1.08 | 1.02 |  |

Scale (pstdev over honest runs + reference) per metric, public_32: {'efficacy': 12.821, 'generalization': 9.647, 'specificity': 6.084, 'edit_margin': 1.257, 'paraphrase_margin': 1.055, 'neighborhood_margin': 0.496}
