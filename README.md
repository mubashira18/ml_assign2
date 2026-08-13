# Breast Cancer Diagnosis Classification — ML Assignment 2

## a. Problem Statement

Breast cancer diagnosis relies on manual interpretation of cell nuclei features from
digitized biopsy images, a process that can be time-consuming and subject to human
variability. This project frames the diagnosis as a **binary classification problem**:
given a set of numeric features computed from a breast mass biopsy image, predict
whether the mass is **Benign (B)** or **Malignant (M)**.

Six classification models are implemented and compared on the same dataset and
train/test split, and the best-performing model(s) are exposed through an interactive
Streamlit web app so that predictions and evaluation metrics can be inspected on any
uploaded test data.

## b. Dataset Description

- **Dataset:** UCI Breast Cancer Wisconsin (Diagnostic) Data Set
- **Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) (also available on [Kaggle](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data))
- **Instances:** 569
- **Features:** 30 numeric features (mean, standard error, and "worst" values of 10
  real-valued measurements computed from digitized images of a fine needle aspirate
  of a breast mass, e.g. radius, texture, perimeter, area, smoothness, compactness,
  concavity, symmetry, fractal dimension)
- **Target variable:** `diagnosis` — `M` = Malignant, `B` = Benign (encoded as 1 / 0)
- **Class distribution:** 357 Benign, 212 Malignant
- **Preprocessing applied:**
  - Dropped non-feature columns (`id`, empty `Unnamed: 32` column)
  - No missing values or duplicate rows found
  - `diagnosis` mapped to binary labels (`B` → 0, `M` → 1)
  - 80/20 stratified train-test split (`random_state=42`)
  - Features standardized with `StandardScaler` for Logistic Regression, kNN, and
    SVM (Decision Tree, Naive Bayes, and Random Forest used the unscaled features)

## c. GitHub Repository Link

**[Add your GitHub repository link here]**

Repository contains:
- Complete source code (`app.py`, `model/`)
- `requirements.txt`
- This `README.md`
- `test_data.csv`

## d. Models Used

All 6 models were trained and evaluated on an identical stratified 80/20 train-test
split of the same dataset.

### Comparison Table

| ML Model Name             | Accuracy | AUC    | Precision | Recall | F1     | MCC    |
|----------------------------|:--------:|:------:|:---------:|:------:|:------:|:------:|
| Logistic Regression        | 96.49%   | 0.9960 | 97.50%    | 92.86% | 95.12% | 0.9245 |
| Decision Tree               | 92.98%   | 0.9246 | 90.48%    | 90.48% | 90.48% | 0.8492 |
| kNN                         | 95.61%   | 0.9823 | 97.44%    | 90.48% | 93.83% | 0.9058 |
| Naive Bayes (Gaussian)      | 93.86%   | 0.9934 | 100.00%   | 83.33% | 90.91% | 0.8715 |
| Random Forest (Ensemble)    | 97.37%   | 0.9929 | 100.00%   | 92.86% | 96.30% | 0.9442 |
| SVM (RBF kernel)            | 97.37%   | 0.9947 | 100.00%   | 92.86% | 96.30% | 0.9442 |

### Observations

| ML Model Name             | Observation about model performance |
|-----------------------------|--------------------------------------|
| Logistic Regression        | Strong, well-balanced performance across all metrics and the highest AUC among the un-tuned models tied closely with SVM, indicating the classes are close to linearly separable after scaling. Training accuracy (98.68%) was close to test accuracy, showing little overfitting. |
| Decision Tree               | Weakest of the six models on every metric. Perfect training accuracy (100%) versus 92.98% test accuracy is a clear sign of overfitting due to the unconstrained tree depth. |
| kNN                         | Solid performance after feature scaling, though it trails Logistic Regression and the ensemble/SVM models slightly on recall, meaning it misses a few more malignant cases. |
| Naive Bayes                 | Achieved perfect precision (100%) — no false positives — but the lowest recall (83.33%) of all models, meaning it missed more malignant cases than any other model. The independence assumption between features likely limits its ability to capture correlated measurements. |
| Random Forest (Ensemble)    | One of the two top performers: highest accuracy, F1, and MCC (tied with SVM), with perfect precision and strong recall. Hyperparameter tuning via `GridSearchCV` did not improve on the baseline's test performance, so the baseline configuration was retained. |
| SVM (RBF kernel)            | Matches Random Forest on accuracy, F1, and MCC, and edges it out very slightly on AUC (0.9947 vs 0.9929) — the strongest overall discriminator, along with a perfect precision score. |
| **Overall Winner for your dataset?** | **Random Forest and SVM (RBF kernel)** are tied as the top performers, both achieving 97.37% accuracy, 96.30% F1, and 0.9442 MCC, with SVM having a marginally higher AUC (0.9947 vs 0.9929) and Random Forest offering the added benefit of built-in feature-importance interpretability. |

## Feature Importance / Interpretability

- **Random Forest** feature importances highlight which features most reduced
  impurity across the ensemble's trees — the top features were dominated by the
  "worst" (largest) measurements of radius, perimeter, area, and concave points.
- **Logistic Regression** coefficients show how a one-unit increase in a
  standardized feature shifts the log-odds of malignancy, holding other features
  constant — the largest-magnitude coefficients pointed to similar radius,
  texture, and concavity-related features.

## Streamlit App Features

The deployed app (`app.py`) supports:
1. **CSV upload** — upload a test dataset (see `test_data.csv` for the expected format)
2. **Model selection dropdown** — choose any of the 6 trained models
3. **Evaluation metrics display** — Accuracy, AUC, Precision, Recall, F1, MCC on the uploaded data
4. **Confusion matrix / classification report** — visual breakdown of prediction results

**Live app link:** **[Add your Streamlit Community Cloud link here]**

## Project Structure

```
project-folder/
├── app.py                     # Streamlit dashboard
├── requirements.txt           # Python dependencies
├── README.md                  # This file
├── test_data.csv              # Test data used for evaluation in the app
├── data.csv                   # Full training dataset
└── model/
    ├── preprocessing.py       # Shared data loading, split, and scaling logic
    ├── logistic_regression.py
    ├── decision_tree.py
    ├── knn.py
    ├── naive_bayes.py
    ├── random_forest.py
    ├── svm.py
    └── train_all.py           # Trains all 6 models and saves .pkl files
```

## How to Run Locally

```bash
# Install dependencies
pip install -r requirements.txt

# Train all 6 models (run from inside model/, with data.csv one level up)
cd model
python train_all.py
cd ..

# Launch the Streamlit app
streamlit run app.py
```

## Screenshot

**[Insert screenshot of assignment execution on BITS Virtual Lab here]**
