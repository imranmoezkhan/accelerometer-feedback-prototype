# SD_VM Non-Wear Sensitivity Summary

## Method

The configured detector uses 1-second rolling windows and 1-second steps. A window is a candidate when the population standard deviation of vector magnitude is strictly below the configured mg threshold. A candidate run must meet the configured number of consecutive windows. Short valid-wear bouts are reclassified only when shorter than 30 minutes and shorter than 30% of both immediately bordering candidate periods. Reference-labeled epochs retain reference status; unlabeled candidates near or bridged to reference sleep are marked `nonwear_or_sleep_ambiguous`.

The sequential run evaluated 10, 13, and 16 mg thresholds against 15, 30, and 45 minute consecutive durations for all ten participants, yielding 90 rows in `nonwear_sensitivity_by_participant.csv`. The paper-setting combination is 13 mg and 30 minutes (1,800 one-second windows), based on Ahmadi et al., DOI 10.1080/02640414.2019.1703301.

## Paper-Setting Results

| Participant | Valid windows | Non-wear candidate minutes | Sleep-ambiguous candidate minutes |
|---|---:|---:|---:|
| P001 | 100,200 | 103.35 | 0.03 |
| P002 | 88,200 | 32.33 | 0.02 |
| P003 | 97,200 | 149.00 | 0.00 |
| P004 | 77,917 | 33.88 | 0.02 |
| P005 | 99,000 | 150.93 | 0.02 |
| P006 | 114,300 | 0.00 | 0.00 |
| P007 | 100,800 | 38.47 | 0.00 |
| P008 | 95,855 | 37.13 | 0.00 |
| P009 | 73,078 | 0.00 | 0.00 |
| P010 | 91,800 | 72.27 | 0.00 |

These are algorithm outputs under the stated settings, not estimates of accuracy. The supplied reference labels are not wear-status ground truth, so no sensitivity, specificity, or accuracy claim is made. Reference sleep/activity labels are preserved; null labels alone never imply non-wear.