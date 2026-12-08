# Gender Fairness Analysis

## 1. Objective

The objective of this analysis is to investigate whether occupation classification performance differs between male and female biography groups.

The analysis compares XGBoost and BERT using the official test dataset from the Bias in Bios benchmark.

Gender was used only for post-hoc fairness evaluation. It was not provided as an input feature to either prediction model.

## 2. Dataset Distribution

The official test dataset contains 99,069 biographies.

| Gender Group | Samples | Percentage |
|---|---:|---:|
| Male | 53,397 | 53.9% |
| Female | 45,672 | 46.1% |
| **Total** | **99,069** | **100%** |

## 3. Evaluation Methodology

The following metrics were calculated separately for male and female biography groups:

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1
- Weighted F1

The analysis was performed independently for XGBoost and BERT.

Additionally, occupation-wise recall was compared between male and female groups for all 28 occupation classes.

An absolute recall gap was calculated as:

`Absolute Recall Gap = |Male Recall - Female Recall|`

A smaller gap indicates more similar recall between the two groups for that occupation. However, recall gap alone is not a complete measure of fairness.

## 4. Overall Gender-Based Performance

### XGBoost

| Gender | Samples | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|---:|
| Male | 53,397 | 74.98% | 65.70% | 64.75% | 64.62% | 75.06% |
| Female | 45,672 | 76.27% | 66.44% | 66.88% | 66.24% | 76.44% |

### BERT

| Gender | Samples | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|---:|
| Male | 53,397 | 84.41% | 78.11% | 75.04% | 76.26% | 84.22% |
| Female | 45,672 | 85.28% | 79.93% | 76.26% | 77.89% | 85.14% |

## 5. Overall Performance Gap

The absolute difference between male and female subgroup metrics was calculated.

| Metric | XGBoost Gap | BERT Gap |
|---|---:|---:|
| Accuracy | 1.29 pp | 0.87 pp |
| Macro F1 | 1.62 pp | 1.63 pp |

*pp = percentage points.*

BERT reduced the overall accuracy gap between male and female groups. However, the aggregate Macro F1 gap remained approximately the same.

This demonstrates why fairness should not be evaluated using only one aggregate metric.

## 6. Occupation-Wise Recall Analysis

Recall was calculated separately for male and female biographies within each of the 28 occupation classes.

Every occupation had at least 30 samples in each gender group in the official test dataset.

### Key Findings

| Observation | Result |
|---|---:|
| Total occupation classes | 28 |
| Classes where BERT reduced the absolute recall gap | 18 |
| Classes where BERT increased the absolute recall gap | 10 |
| Mean absolute recall gap — XGBoost | 12.14% |
| Mean absolute recall gap — BERT | 9.25% |
| Median absolute recall gap — XGBoost | 6.45% |
| Median absolute recall gap — BERT | 4.74% |

BERT reduced the mean absolute occupation-wise recall gap by approximately 23.8% compared with XGBoost.

### Occupations with Larger BERT Recall Gaps

| Occupation | Male Recall | Female Recall | Absolute Gap |
|---|---:|---:|---:|
| Model | 39.20% | 88.84% | 49.64 pp |
| Dietitian | 64.79% | 86.82% | 22.03 pp |
| Pastor | 72.29% | 50.66% | 21.63 pp |
| Surgeon | 75.47% | 53.97% | 21.50 pp |
| Paralegal | 47.76% | 64.00% | 16.24 pp |
| Interior Designer | 53.52% | 69.49% | 15.97 pp |

These results indicate that significant disparities remain for certain occupations, even though BERT reduced the average recall gap.

### Examples of Improvements

| Occupation | XGBoost Gap | BERT Gap |
|---|---:|---:|
| Composer | 7.34 pp | 0.27 pp |
| Software Engineer | 9.63 pp | 2.23 pp |
| Psychologist | 5.46 pp | 0.50 pp |
| Interior Designer | 33.13 pp | 15.97 pp |

## 7. Interpretation

The results show that BERT improves overall occupation classification performance and reduces the mean absolute gender recall gap across occupation classes.

However, the improvement is not uniform across all occupations.

Some occupations continue to show substantial differences in recall between male and female biography groups.

Possible contributing factors include:

- Unequal gender representation across occupation classes.
- Differences in language and occupational descriptions.
- Patterns and associations learned from the training dataset.
- Differences in the number of available examples for individual occupation-gender groups.

These are possible explanations and should not be interpreted as proven causes of the observed disparities.

## 8. Ethical Considerations and Limitations

1. Gender was not used as a prediction feature. It was used only for post-hoc fairness evaluation.
2. The dataset represents male and female categories. This does not capture the full diversity of gender identities.
3. Gender labels are inferred from pronouns in biographies and may not accurately represent an individual's gender identity.
4. Recall gaps alone cannot establish whether a model is fair or unfair.
5. Other fairness dimensions, such as precision, false-positive rates, calibration, and intersectional performance, may also require investigation.
6. Results are specific to the Bias in Bios dataset and may not generalize to real-world populations.

## 9. Conclusion

The fairness analysis demonstrates that BERT reduced the mean absolute occupation-wise gender recall gap from 12.14% to 9.25%, an improvement of approximately 23.8%.

However, disparities remain in several occupations, including model, dietitian, pastor, and surgeon.

Therefore, although BERT offers better predictive performance and improves the average recall-gap measure, it cannot be considered completely fair based on these results alone.

Further investigation, representative data collection, and ongoing fairness monitoring are necessary before applying such a model in high-impact real-world settings.