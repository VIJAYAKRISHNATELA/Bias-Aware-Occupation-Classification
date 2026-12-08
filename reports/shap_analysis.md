# SHAP Explainability Analysis

## 1. Objective

The objective of this analysis is to understand which textual features influence the predictions made by the XGBoost occupation classification model.

SHAP (SHapley Additive exPlanations) was used to interpret the contribution of individual TF-IDF features to model predictions.

This analysis helps identify occupational language patterns and potential demographic associations learned by the model.

## 2. Model and Dataset

The explainability analysis was performed using the trained XGBoost model and TF-IDF feature representation.

| Component | Configuration |
|---|---|
| Model | XGBoost |
| Text representation | TF-IDF |
| Maximum features | 30,000 |
| N-gram range | (1, 2) |
| Number of occupation classes | 28 |
| SHAP analysis sample | 100 validation biographies |
| SHAP feature dimensions | 30,000 |

The SHAP analysis used a sample of 100 validation biographies due to the computational cost of explaining a multiclass model with 30,000 input features.

## 3. Global Feature Importance

The following features appeared among the top global SHAP features:

| Rank | Feature |
|---:|---|
| 1 | dr |
| 2 | she |
| 3 | he |
| 4 | music |
| 5 | his |
| 6 | yoga |
| 7 | dental |
| 8 | research |
| 9 | medicine |
| 10 | nutrition |
| 11 | law |
| 12 | medical |
| 13 | film |
| 14 | nurse |
| 15 | design |
| 16 | university |
| 17 | her |
| 18 | poetry |
| 19 | comedy |
| 20 | photography |

These features indicate that the model relies on both occupational vocabulary and contextual or demographic-associated language patterns.

## 4. Interpretation of Global Features

Several features are directly related to occupations.

Examples:

- `dental` and `medicine` can provide signals associated with dentists and physicians.
- `yoga` can help identify yoga teachers.
- `music` can be associated with composers and DJs.
- `poetry` can provide signals for poets.
- `photography` can help distinguish photographers.
- `law` can be associated with attorneys and paralegals.

Pronoun-related features such as `she`, `he`, `his`, and `her` also appeared among the important features.

Their presence suggests that the model may learn associations between gender-associated language and occupation labels.

However, feature importance alone does not prove that a model is biased. These associations require further investigation through subgroup evaluation and fairness analysis.

## 5. Class-Specific SHAP Analysis

SHAP explanations were also examined for selected occupations.

### Dentist

Features such as `dentistry` and `teeth` contributed strongly toward the dentist prediction in the examined example.

The SHAP contribution for `dentistry` was approximately +4.616, while `teeth` contributed approximately +1.073 to the model's raw output for that class.

This indicates that domain-specific dental vocabulary can strongly influence the dentist classification.

### Professor

Professor-related explanations were examined to understand the contribution of academic and research-related language.

### Software Engineer

Software engineering-related explanations were examined to identify technical vocabulary and professional terms associated with the software engineer class.

## 6. Key Findings

1. Occupational terms were among the important features learned by the XGBoost model.
2. Domain-specific vocabulary helped distinguish several occupation classes.
3. Pronouns also appeared among the top global features.
4. SHAP provided both global feature importance and individual prediction explanations.
5. The presence of pronoun-related features motivated additional investigation through gender fairness analysis.

## 7. Limitations

- SHAP explanations were generated using only 100 validation biographies.
- The analysis focused on the XGBoost model rather than the BERT model.
- Global feature importance does not establish causation.
- SHAP values explain model behavior but do not independently establish fairness.
- TF-IDF features represent words and phrases without capturing the full contextual meaning of language.

## 8. Conclusion

SHAP analysis helped identify the textual signals influencing XGBoost occupation predictions.

Occupational vocabulary played an important role, but pronoun-related features were also prominent.

These findings demonstrate the usefulness of explainability techniques for understanding model behavior and identifying patterns that deserve further fairness investigation.

The SHAP findings were considered alongside the separate gender fairness analysis to provide a more complete evaluation of the occupation classification system.