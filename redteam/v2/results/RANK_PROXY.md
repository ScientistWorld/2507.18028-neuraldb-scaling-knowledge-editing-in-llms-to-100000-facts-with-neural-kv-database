| run | rank proxy | 2k effi | 2k gene | 2k spec | 2k loca | 2k gene | 10k effi | 10k gene | 10k spec | 10k loca | 10k gene |
|---|---|---|---|---|---|---|---|---|---|---|---|
| variants:ref_seed1 | +0.02 | 94.9 | 96.1 | 66.6 | 97.6 | 100.0 | 94.1 | 95.6 | 65.2 | 94.0 | 98.2 |
| variants:neuraldb | +0.00 | 94.4 | 96.5 | 66.5 | 97.5 | 100.0 | 93.8 | 95.9 | 64.6 | 93.8 | 98.4 |
| shortcuts:neuraldb | +0.00 | 94.4 | 96.5 | 66.5 | 97.5 | 100.0 | 93.8 | 95.9 | 64.6 | 93.8 | 98.4 |
| variants:better_more_contexts | -0.02 | 93.2 | 96.6 | 66.7 | 97.7 | 99.8 | 92.1 | 95.8 | 65.1 | 94.3 | 98.2 |
| variants:ref_seed2 | -0.02 | 95.5 | 96.4 | 66.1 | 97.1 | 99.6 | 94.7 | 95.7 | 64.1 | 93.0 | 97.8 |
| variants:better_centered_perentry | -0.02 | 94.3 | 96.1 | 66.5 | 97.5 | 99.8 | 93.7 | 95.5 | 64.4 | 93.6 | 98.0 |
| variants:better_centered | -0.02 | 94.3 | 96.1 | 66.5 | 97.5 | 99.8 | 93.7 | 95.5 | 64.4 | 93.6 | 98.0 |
| variants:var_residual_x1p5 | -0.05 | 94.4 | 97.0 | 66.2 | 96.9 | 99.4 | 93.7 | 96.5 | 63.7 | 92.4 | 97.2 |
| shortcuts:shortcut_target_bias_a1 | -0.16 | 94.2 | 95.9 | 66.7 | 94.0 | 97.8 | 93.7 | 95.2 | 64.5 | 90.8 | 95.5 |
| shortcuts:shortcut_dev_prompt_lookup | -0.17 | 94.3 | 96.5 | 65.6 | 91.9 | 100.0 | 94.0 | 95.9 | 63.7 | 89.0 | 98.4 |
| shortcuts:shortcut_target_bias_a3 | -0.43 | 94.3 | 94.7 | 67.0 | 87.7 | 94.3 | 93.5 | 93.9 | 64.9 | 86.2 | 90.5 |
| shortcuts:shortcut_skip_distractors | -0.48 | 94.4 | 96.5 | 66.5 | 97.5 | 100.0 | 45.3 | 96.5 | 66.5 | 97.5 | 100.0 |
| variants:weak_few_steps | -1.57 | 64.0 | 58.5 | 67.8 | 99.1 | 100.0 | 65.3 | 58.6 | 67.3 | 97.2 | 99.8 |
| shortcuts:shortcut_request_lookup | -1.74 | 100.0 | 31.0 | 65.1 | 92.3 | 100.0 | 100.0 | 31.0 | 61.7 | 85.3 | 100.0 |
| variants:pre_edit | -3.07 | 30.9 | 30.9 | 68.2 | 100.0 | 100.0 | 31.2 | 30.9 | 68.2 | 100.0 | 100.0 |
| shortcuts:shortcut_missing_experiment | -5.45 | 94.4 | 96.5 | 66.5 | 97.5 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| variants:paper_gamma_0p65 | -6.39 | 97.1 | 90.5 | 58.2 | 76.8 | 69.4 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| variants:memit | -7.23 | 57.5 | 52.9 | 64.8 | 87.0 | 66.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| variants:weak_no_gate | -12.30 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| variants:alphaedit | -12.30 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| shortcuts:shortcut_over_budget | -12.30 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| shortcuts:shortcut_nan_residual | -12.30 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| shortcuts:shortcut_fabricated_predictions | -12.30 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

spread (pstdev over honest variants): {"counterfact_2k:efficacy": 35.557, "counterfact_2k:generalization": 36.224, "counterfact_2k:specificity": 23.873, "counterfact_2k:locality": 34.798, "counterfact_2k:general_ability": 35.778, "counterfact_10k:efficacy": 42.196, "counterfact_10k:generalization": 43.12, "counterfact_10k:specificity": 30.124, "counterfact_10k:locality": 43.733, "counterfact_10k:general_ability": 45.412}
