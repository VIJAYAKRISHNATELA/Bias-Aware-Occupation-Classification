# XGBoost vs BERT — Model Comparison

## 1. Objective

The objective of this experiment is to compare a classical machine learning model (XGBoost) with a transformer-based deep learning model (BERT) for occupation classification using biographical text.

Both models were evaluated on the same official test dataset to ensure a fair comparison.

## 2. Dataset

The project uses the Bias in Bios dataset.

| Dataset | Samples |
|---|---:|
| Training sample | 49,983 |
| Validation sample | 10,000 |
| Official test set | 99,069 |
| Occupation classes | 28 |

The training and validation samples were used for model development and selection. The official test set was reserved for final evaluation.

## 3. Models

### XGBoost

- Text representation: TF-IDF
- Maximum features: 30,000
- N-gram range: Unigrams and bigrams (1, 2)
- Minimum document frequency: 2
- Sublinear term frequency: Enabled
- Classifier: XGBoost
- Number of boosting rounds: 100

### BERT

- Base model: `bert-base-uncased`
- Maximum sequence length: 192 tokens
- Number of output classes: 28
- Batch size: 16
- Learning rate: 2e-5
- Optimizer: AdamW
- Weight decay: 0.01
- Training epochs: 3
- Mixed precision training: Enabled

## 4. Evaluation Metrics

The following metrics were used:

- **Accuracy:** Proportion of correctly classified biographies.
- **Macro Precision:** Average precision across all occupation classes, giving each class equal weight.
- **Macro Recall:** Average recall across all occupation classes, giving each class equal weight.
- **Macro F1:** Average F1-score across all occupation classes, treating every class equally.
- **Weighted F1:** F1-score averaged across classes according to their support.

Macro F1 is particularly important because occupation classes have different representation levels.

## 5. Official Test Results

| Metric | XGBoost | BERT |
|---|---:|---:|
| Accuracy | 75.58% | **84.81%** |
| Macro Precision | 68.70% | — |
| Macro Recall | 69.41% | — |
| Macro F1 | 68.74% | **79.59%** |
| Weighted F1 | 75.74% | **84.68%** |

*Note: Macro precision and recall for BERT are omitted here because the corresponding official test values are not included in this comparison summary.*

## 6. Performance Improvement

BERT achieved the following improvements over XGBoost:

| Metric | Improvement |
|---|---:|
| Accuracy | +9.23 percentage points |
| Macro F1 | +10.85 percentage points |
| Weighted F1 | +8.94 percentage points |

BERT performed better across all three reported comparison metrics.

## 7. Discussion

XGBoost provides a strong classical machine learning baseline using TF-IDF features. It identifies useful word-level and phrase-level patterns in biographies.

BERT achieved substantially better performance because its contextual representations capture relationships between words and phrases rather than relying only on independent TF-IDF features.

The improvement in Macro F1 indicates that BERT also performs better when equal importance is given to all 28 occupation classes.

However, stronger overall predictive performance does not automatically guarantee fairness across demographic groups. Therefore, a separate gender fairness analysis was conducted.

## 8. Conclusion

The experimental results demonstrate that fine-tuned BERT outperformed the TF-IDF and XGBoost pipeline on the official test dataset.

BERT achieved 84.81% accuracy and 79.59% Macro F1, compared with 75.58% accuracy and 68.74% Macro F1 for XGBoost.

Based on these results, BERT was selected as the final prediction model and integrated into the FastAPI application.

The final model is hosted on Hugging Face:

https://huggingface.co/vijayakrishnatela/bias-aware-occupation-classification

## 9. Limitations

- The training sample is smaller than the complete original training split.
- The dataset contains occupational and demographic representation imbalances.
- Model performance on this benchmark may not generalize to all real-world biographies.
- Predictive accuracy alone does not establish demographic fairness.
