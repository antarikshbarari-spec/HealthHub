# HealthHub — An Integrated Multi-Disease Screening System Using Machine Learning and Deep Learning

**HealthHub** is a third-year B.Tech CSE (AI/ML) lab project from **Techno India University**, by **Antariksh Barari** and **Vibhit Kumar**. It brings together tabular machine-learning models, brain MRI classification with Grad-CAM visualization, and a Gemini-powered educational assistant in a five-tab Streamlit application.

> **Medical disclaimer:** HealthHub is an educational screening aid, not a medical diagnostic tool. Its predictions may be wrong and must not be used to diagnose, treat, or rule out a condition. Consult a qualified healthcare professional about health concerns.

## Overview

The Streamlit interface provides four screening modules—diabetes, heart disease, brain MRI, and breast cancer—plus an educational assistant. Tabular modules accept clinical or biopsy measurements and return a lower- or higher-risk indication. The MRI module predicts one of four classes and displays a Grad-CAM heatmap. The assistant explains screening summaries and answers user questions in plain language.

## System Architecture & Tech Stack

```text
Clinical features ─┐
                   ├─> Input Layer ─> Model Engine ─> Screening Output ─> AI Assistant
MRI upload ────────┘                    │                 │                   │
                                        │                 ├─ Risk indication  ├─ Plain-language
                                        │                 ├─ Class + score    │  summary
                                        │                 └─ Grad-CAM overlay └─ Q&A
```

1. **Input layer:** user-entered clinical or biopsy measurements, or a JPG/JPEG/PNG brain MRI upload.
2. **Model engine:** scikit-learn pipelines for tabular data and a TensorFlow/Keras EfficientNetB0 classifier for MRI images.
3. **Screening output:** a lower/higher-risk indication for tabular screening; predicted MRI class, model score, and side-by-side scan/Grad-CAM visualization for brain MRI.
4. **AI assistant:** receives screening-result text and the user's question to produce a short educational response. The code does not send the uploaded MRI image to Gemini.

| Area | Technologies |
|---|---|
| Data and tabular ML | Python, pandas, NumPy, scikit-learn, XGBoost, joblib |
| Deep learning | TensorFlow/Keras, EfficientNetB0, Grad-CAM; the project reports training on a Kaggle GPU |
| Interface | Streamlit |
| Educational assistant | Google Gemini API via `google-genai`, model ID `gemini-3.5-flash-lite` |

The MRI preprocessing and Grad-CAM implementation are in [`brain.py`](brain.py); the five-tab interface is in [`app.py`](app.py). Gemini receives the text summary of screening results held in the Streamlit session and the user's prompt, not raw MRI data. Avoid entering identifiable or real medical information.

## Screening Modules & Evaluation Results

The figures below are the project's reported evaluation results. The training scripts currently compute cross-validation ROC AUC and print a classification report when run; there is no separate, versioned evaluation report in the workspace.

### Diabetes Screening — Tabular ML

- **Dataset:** Pima Indians Diabetes dataset, downloaded from OpenML (768 records; 8 numeric inputs).
- **Cohort scope:** Pima Indian women aged 21 and older. In the input data, `0` is treated as unknown for skin thickness, insulin, glucose, blood pressure, and BMI where the training script applies missing-value handling; the app specifically tells users to enter `0` for unknown skin thickness or insulin.
- **Model selection:** class-balanced Logistic Regression achieved **0.84** five-fold CV ROC AUC versus **0.83** for XGBoost.
- **Reported holdout performance:** **0.73 accuracy**, **0.60 precision**, and **0.70 recall**—up from a reported **0.50 baseline**; **38 of 54** positive cases were caught.
- **Implementation:** [`download_data.py`](download_data.py), [`train_diabetes.py`](train_diabetes.py), and [`diabetes_model.pkl`](diabetes_model.pkl).

### Heart Disease Screening — Tabular ML

- **Dataset:** Statlog Heart from OpenML, 270 records and 13 clinical features. The form provides tooltips for coded fields such as chest-pain type, ECG result, and thalassemia.
- **Model selection:** Logistic Regression achieved **0.896** five-fold CV ROC AUC versus **0.895** for XGBoost.
- **Reported holdout performance:** **0.85 accuracy**, **0.79 precision**, and **0.92 recall**.
- **Implementation:** [`train_heart.py`](train_heart.py) downloads the dataset and writes [`heart.csv`](heart.csv); the trained artifact is [`heart_model.pkl`](heart_model.pkl).

### Breast Cancer Screening — Tabular ML

- **Dataset:** Wisconsin Diagnostic breast cancer dataset, loaded from scikit-learn (569 biopsy records). The model uses 10 mean features describing fine-needle-aspiration (FNA) cell nuclei.
- **Model selection:** SVM achieved **0.987** five-fold CV ROC AUC versus **0.986** for Logistic Regression and **0.985** for Random Forest.
- **Reported holdout performance:** **0.96 accuracy**, **0.93 precision**, and **0.95 recall** on 114 cases; **40 of 42** malignant cases were caught.
- **Implementation:** [`train_cancer.py`](train_cancer.py) writes [`cancer.csv`](cancer.csv); the trained artifact is [`cancer_model.pkl`](cancer_model.pkl).

### Brain MRI Classification & Grad-CAM — Deep Learning

- **Model:** four-class EfficientNetB0 classifier with classes `Glioma`, `Meningioma`, `No Tumor`, and `Pituitary`.
- **Reported data split:** 5,600 training scans, 20% validation, and 1,600 test scans (400 per class).
- **Reported progressive fine-tuning results:**

  | Training stage | Accuracy | Glioma recall |
  |---|---:|---:|
  | Frozen base | 0.83 | 0.61 |
  | Fine-tune last 30 layers | 0.85 | 0.66 |
  | Full fine-tuning with augmentation | 0.94 | 0.81 |

- **Reported test breakdown:**

  | Class | Correct / test cases | Recall |
  |---|---:|---:|
  | Glioma | 322 / 400 | 0.81 |
  | Meningioma | 384 / 400 | 0.96 |
  | No Tumor | 399 / 400 | 1.00* |
  | Pituitary | 400 / 400 | 1.00 |

  \*Rounded from 399/400. The reported confusion details include **21 glioma scans misclassified as “No Tumor.”**

- **Visualization:** Grad-CAM is shown beside the uploaded scan as a heatmap of image regions contributing to the model's prediction. It is an explanatory visualization, not a tumor boundary or clinical localization.
- **Implementation/artifacts:** [`brain.py`](brain.py) loads [`brain_model.keras`](brain_model.keras). [`brain_model_old.keras`](brain_model_old.keras) is also present in the workspace but is not loaded by the application.

### Gemini-Powered Educational AI Assistant

The Assistant tab uses the Google Gemini API (`gemini-3.5-flash-lite`) to explain screening summaries and answer questions. Its prompt directs the model not to diagnose or prescribe, to acknowledge model errors, and to encourage consulting a doctor. The application sends text summaries and the user's question only; raw MRI images are not sent to Gemini. A Gemini API key is required to use this tab.

## Repository Structure & Setup

### Workspace tree

The following is the source tree intended for version control. The local secrets file, virtual environment, Python cache, datasets, and model artifacts are excluded by `.gitignore`. There is no root dependency manifest.

```text
HealthHub/
├── .gitignore
├── README.md
├── app.py                    # Streamlit entry point and five screening tabs
├── assistant.py              # Gemini-powered educational assistant
├── brain.py                  # MRI inference and Grad-CAM
├── download_data.py          # Downloads and prepares the Pima data
├── test_gemini.py            # Gemini API/model connectivity test
├── train_cancer.py           # Trains/evaluates the cancer model
├── train_diabetes.py         # Trains/evaluates the diabetes model
└── train_heart.py            # Downloads, trains, and evaluates heart model
```

The local workspace also contains `diabetes.csv`, `heart.csv`, `cancer.csv`, the three tabular `.pkl` models, `brain_model.keras`, and `brain_model_old.keras`; these are intentionally ignored and will not be present in a fresh clone. The app expects the CSVs and model artifacts in the project root. Regenerate the tabular data and models with:

```powershell
python download_data.py
python train_diabetes.py
python train_heart.py
python train_cancer.py
```

The MRI tab requires `brain_model.keras`. This repository does not include a training script or download source for that file: **[TODO: provide a trusted download or training procedure for `brain_model.keras`].** The unused `brain_model_old.keras` is not required by the app.

### Install

The workspace has no `requirements.txt` or `pyproject.toml`, so there is no repository-pinned installation command or dependency version set. The following is a manual install command inferred from the project's imports; it does not pin versions:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install streamlit pandas numpy joblib scikit-learn xgboost tensorflow pillow google-genai
```

For training and dataset refresh, the scripts need internet access to fetch OpenML data. The cancer training script uses the breast cancer dataset bundled with scikit-learn.

### Configure Gemini

`assistant.py` reads `GEMINI_API_KEY` from Streamlit secrets. Create or edit `.streamlit/secrets.toml` with your own key:

```toml
GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"
```

Do not commit a real key or the populated secrets file. `.gitignore` excludes `.streamlit/secrets.toml`, virtual environments, caches, CSV datasets, and serialized model artifacts. The screening modules do not require a Gemini key.

### Run the app

From the project root, with the environment activated:

```powershell
streamlit run app.py
```

`app.py` is the Streamlit entry point. The MRI tab accepts JPG, JPEG, or PNG files and loads `brain_model.keras` from the project root.

## Limitations & Future Roadmap

### Current limitations

- The datasets are small and cohort-limited. In particular, the Pima diabetes data represents women aged 21+ and does not establish performance for other populations.
- On the reported MRI test set, glioma recall is 0.81; **21 of 400 glioma scans were reported as incorrectly classified as “No Tumor.”** A “No Tumor” prediction must not be treated as ruling out disease.
- Grad-CAM provides coarse model-attention visualization, not precise lesion localization or a clinical explanation.
- The MRI interface accepts image files but has no out-of-distribution rejection for non-MRI images or scans outside the training distribution.
- None of the models is clinically validated, and the reported metrics do not establish clinical safety or generalization.
- The project has no dependency lockfile or version-pinned requirements, which can make environment reproduction less reliable.

### Planned improvements

- Evaluate on broader, more diverse datasets and populations.
- Improve glioma sensitivity and assess the consequences of false-negative predictions.
- Add input validation and out-of-distribution filtering for non-MRI or unsuitable images.
- Explore additional modules, including a skin lesion classifier and a symptom checker.
- Pursue appropriate clinical validation before considering any real-world healthcare use.
