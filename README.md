# Bias-Aware Occupation Classification Using NLP

An end-to-end Natural Language Processing project that predicts occupations from biographical text using XGBoost and fine-tuned BERT, with SHAP explainability and gender fairness analysis.

## 1. Project Overview

This project explores occupation classification using biographies from the Bias in Bios dataset.

Two approaches are implemented and compared:

- **XGBoost:** A classical machine learning model using TF-IDF text features.
- **BERT:** A transformer-based deep learning model fine-tuned for multiclass occupation classification.

The project also investigates model explainability using SHAP, evaluates performance across gender groups, and deploys the trained BERT model through a FastAPI application.

The prediction system supports 28 occupation categories.

## 2. Project Objectives

- Collect and explore biographical text data.
- Perform text cleaning and feature engineering.
- Build a TF-IDF and XGBoost classification pipeline.
- Fine-tune BERT for occupation classification.
- Compare classical machine learning and deep learning approaches.
- Interpret model predictions using SHAP.
- Investigate gender-based performance differences.
- Deploy the final BERT model through FastAPI.
- Host the trained BERT checkpoint on Hugging Face.

## 3. Dataset

**Dataset:** Bias in Bios

**Source:** [LabHC/bias_in_bios on Hugging Face](https://huggingface.co/datasets/LabHC/bias_in_bios)

The dataset contains biographies associated with 28 occupation categories and gender labels.

### Dataset splits

| Split | Number of samples |
|---|---:|
| Original training split | 257,478 |
| Development split | 39,642 |
| Official test split | 99,069 |
| Total | 396,189 |

For model development, a stratified training sample and validation sample were prepared.

| Dataset used | Samples |
|---|---:|
| Training sample | 49,983 |
| Validation sample | 10,000 |
| Official test set | 99,069 |

The official test set was kept separate for final model evaluation.

**Note:** Dataset files are not included in this GitHub repository. Refer to the notebook for data preparation and sampling steps.

## 4. Project Workflow

1. Data collection and preparation.
2. Exploratory Data Analysis (EDA).
3. Text cleaning and preprocessing.
4. TF-IDF feature extraction.
5. XGBoost model training.
6. BERT fine-tuning.
7. Official test-set evaluation and model comparison.
8. SHAP explainability analysis.
9. Gender fairness evaluation.
10. FastAPI model deployment.

## 5. Model Performance

Both models were evaluated on the same official test dataset containing 99,069 biographies.

### XGBoost vs BERT

| Metric | XGBoost | BERT |
|---|---:|---:|
| Accuracy | 75.58% | **84.81%** |
| Macro Precision | 68.70% | — |
| Macro Recall | 69.41% | — |
| Macro F1 | 68.74% | **79.59%** |
| Weighted F1 | 75.74% | **84.68%** |

BERT achieved:

- 9.23 percentage-point improvement in accuracy.
- 10.85 percentage-point improvement in Macro F1.
- 8.94 percentage-point improvement in Weighted F1.

BERT was selected as the final prediction model based on its stronger test performance.

## 6. SHAP Explainability

SHAP (SHapley Additive exPlanations) was used to investigate the features influencing XGBoost predictions.

The analysis used 100 validation biographies.

Important features included:

- `dr`
- `she`
- `he`
- `music`
- `his`
- `yoga`
- `dental`
- `research`
- `medicine`
- `nutrition`

Occupational terms provided useful classification signals. Pronoun-related features also appeared among the important features, motivating further investigation into possible demographic associations.

SHAP explanations describe model behavior but do not independently establish whether a model is fair.

## 7. Gender Fairness Analysis

Gender was used only for post-hoc fairness evaluation and was not provided as a model input.

### Official test-set subgroup performance

| Model | Gender | Accuracy | Macro F1 |
|---|---|---:|---:|
| XGBoost | Male | 74.98% | 64.62% |
| XGBoost | Female | 76.27% | 66.24% |
| BERT | Male | 84.41% | 76.26% |
| BERT | Female | 85.28% | 77.89% |

### Occupation-wise recall gaps

| Measure | XGBoost | BERT |
|---|---:|---:|
| Mean absolute recall gap | 12.14% | 9.25% |
| Median absolute recall gap | 6.45% | 4.74% |

BERT reduced the mean absolute occupation-wise recall gap by approximately 23.8%.

However, disparities remained in certain occupations. Improved average performance does not establish complete demographic fairness.

## 8. Model Hosting

The fine-tuned BERT checkpoint is hosted on Hugging Face.

**Model repository:**

[https://huggingface.co/vijayakrishnatela/bias-aware-occupation-classification](https://huggingface.co/vijayakrishnatela/bias-aware-occupation-classification)

The model is downloaded automatically when the FastAPI application loads it for the first time.

The local BERT checkpoint is excluded from this GitHub repository because of its large size.

## 9. FastAPI Deployment

The final BERT model is served through a FastAPI application.

### Installation

Clone the repository:

```bash
git clone https://github.com/VIJAYAKRISHNATELA/Bias-Aware-Occupation-Classification.git
cd Bias-Aware-Occupation-Classification
```

Create and activate a virtual environment.

For Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the API dependencies:

```bash
pip install -r requirements.txt
```

### Start the API

```bash
python -m uvicorn api.main:app --reload
```

Open the interactive API documentation:

http://127.0.0.1:8000/docs

### Available endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Checks API and model availability |
| POST | `/predict` | Predicts occupation from biography text |

### Prediction request

```json
{
  "biography": "She is a software engineer with experience in Python, machine learning and software development."
}
```

### Example response

```json
{
  "predicted_occupation": "software_engineer",
  "score": 0.9506,
  "top_3_predictions": [
    {
      "occupation": "software_engineer",
      "probability": 0.9506
    },
    {
      "occupation": "architect",
      "probability": 0.0233
    },
    {
      "occupation": "professor",
      "probability": 0.0103
    }
  ]
}
```

The first prediction is the model's highest-scoring occupation. The returned scores are softmax probabilities and should not automatically be interpreted as calibrated confidence.

**Note:** The first API startup downloads the BERT checkpoint from Hugging Face. An internet connection and sufficient disk space are required.

## 10. Project Structure

```text
Bias_Aware_Occupation_Classification/
│
├── api/
│   └── main.py
│
├── data/
│   └── processed/
│
├── models/
│   ├── profession_names.json
│   ├── tfidf_vectorizer.joblib
│   └── xgboost_model.json
│
├── notebooks/
│   └── 01_data_collection.ipynb
│
├── reports/
│   ├── model_comparison.md
│   ├── fairness_analysis.md
│   └── shap_analysis.md
│
├── test_model.py
├── requirements.txt
├── .gitignore
└── README.md
```

The following are intentionally excluded from GitHub:

- Local virtual environments.
- Processed Parquet datasets.
- The local BERT checkpoint, hosted separately on Hugging Face.
- Temporary Python and notebook files.

## 11. Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost
- PyTorch
- Hugging Face Transformers
- Hugging Face Hub
- SHAP
- FastAPI
- Uvicorn
- Jupyter Notebook

## 12. Limitations and Ethical Considerations

- The training sample is smaller than the original training split.
- Dataset occupation and gender distributions are imbalanced.
- Gender labels are inferred from pronouns in biographies and may not accurately represent an individual's gender identity.
- The dataset's binary gender categories do not represent the full diversity of gender identities.
- Fairness metrics show that some occupation-specific disparities remain.
- SHAP explanations indicate model associations, not causal relationships.
- The model is intended for research and educational purposes and should not be used as the sole basis for employment or other high-impact decisions.

## 13. Conclusion

This project demonstrates an end-to-end NLP classification pipeline, from data preparation and exploratory analysis to model training, explainability, fairness evaluation, and API deployment.

BERT outperformed the TF-IDF and XGBoost baseline on the official test dataset.

The project also demonstrates why model performance, explainability, and demographic fairness should be investigated together when developing machine learning systems.

## 14. Author

Developed as an end-to-end machine learning capstone project.
