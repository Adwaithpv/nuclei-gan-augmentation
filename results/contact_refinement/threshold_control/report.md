# Matched threshold calibration

The secondary control H uses the original watershed and the same three frozen boundary-GAN segmenters as C and R. All 25 Bilkent training fields were available for development. The 24 combinations crossed three foreground cutoffs, four boundary cutoffs and two minimum object areas. The development rule used for R selected a foreground cutoff of 0.65, a boundary cutoff of 0.25 and a minimum area of 12 pixels. Every leave-one-field-out development fit selected that combination. The parameter lock preceded test scoring.

| Evaluation cohort | Decoder | Merged contacts | Recovered contacts | Split isolated nuclei | Count MAE | Instance F1 |
|---|---|---:|---:|---:|---:|---:|
| Aitslab, 10 fields | Original C | 100.00% | 0.00% | 0.17% | 161.94 | 0.051 |
| | Calibrated thresholds H | 100.00% | 0.00% | 0.15% | 248.33 | 0.054 |
| | Refined watershed R | 86.11% | 1.39% | 0.00% | 20.51 | 0.232 |
| Bilkent, 36 fields | Original C | 93.26% | 3.19% | 6.48% | 37.57 | 0.397 |
| | Calibrated thresholds H | 91.38% | 4.19% | 2.53% | 32.05 | 0.456 |
| | Refined watershed R | 44.42% | 44.12% | 0.24% | 6.65 | 0.801 |

| Cohort | Contrast | Merge difference, pp (95% CI) | Recovery difference, pp (95% CI) | Isolated split difference, pp (95% CI) |
|---|---|---:|---:|---:|
| Aitslab | H − C | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | −0.02 [−0.07, 0.00] |
| Aitslab | R − H | −13.89 [−41.67, 0.00] | +1.39 [0.00, 4.17] | −0.15 [−0.44, 0.00] |
| Bilkent | H − C | −1.87 [−2.78, −0.97] | +1.00 [+0.45, +1.55] | −3.95 [−4.99, −2.91] |
| Bilkent | R − H | −46.96 [−57.62, −36.31] | +39.93 [+26.51, +53.34] | −2.30 [−2.96, −1.63] |

The estimand weights each eligible field equally within its plate or cell line, then weights groups and the three frozen fits equally. Intervals pair the methods and resample groups 10,000 times. Five Aitslab fields across four plates contributed touching contacts. All ten fields across five plates contributed isolated nuclei. All 36 Bilkent fields contributed to both endpoints, with only two cell-line groups available for resampling.

Both comparisons met the three-endpoint criterion on the retrospective Bilkent test partition. On Aitslab, the merge and recovery intervals for R minus H included zero. The fixed threshold adjustment alone did not recover any eligible Aitslab pair in any fit. The independently rerun counts reproduced every previously released C and R observation in both cohorts.
