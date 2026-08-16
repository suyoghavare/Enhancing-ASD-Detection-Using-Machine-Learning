# Enhancing ASD Detection Using Machine Learning

A comparative machine learning study on early screening for **Autism Spectrum Disorder (ASD) traits in toddlers**, built on the Q-CHAT-10 behavioural screening questionnaire.

The project benchmarks **6 classifiers × 2 feature configurations × 4 class-balancing strategies (60 trained models)** to answer a practical question: *how well can ASD traits be predicted from behavioural questionnaire responses alone, without relying on the pre-computed screening score?*

---

## Table of Contents

- [Motivation](#motivation)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Key Finding: Target Leakage](#key-finding-target-leakage)
- [Results](#results)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Tech Stack](#tech-stack)
- [Limitations & Future Work](#limitations--future-work)
- [Author](#author)

---

## Motivation

Autism Spectrum Disorder is a neurodevelopmental condition where **early intervention meaningfully improves long-term outcomes**. Formal clinical diagnosis is expensive, time-consuming, and often inaccessible — which delays intervention during the most critical developmental window (12–36 months).

Screening instruments such as **Q-CHAT-10** (Quantitative Checklist for Autism in Toddlers) offer a cheap, fast, parent-administered alternative. This project explores whether machine learning can add value on top of such instruments by:

1. Identifying **which behavioural indicators carry the most predictive signal**, and
2. Building a reliable classifier from a **reduced set of questionnaire items**, lowering the burden on caregivers while preserving screening accuracy.

> ⚠️ **Disclaimer:** This is an academic/research project. It is a *screening aid* experiment, **not** a diagnostic tool, and must not be used for medical decision-making.

---

## Dataset

**Toddler Autism Screening Dataset (Q-CHAT-10)** — 1,054 records, 19 columns, no missing values.

| Property | Value |
|---|---|
| Records | 1,054 |
| Features | 18 (+ 1 target) |
| Age range | 12 – 36 months |
| Class distribution | 728 `Yes` (69.1%) / 326 `No` (30.9%) |
| Sex distribution | 735 male / 319 female |
| Missing values | 0 |

### Features

| Column | Description |
|---|---|
| `A1` – `A10` | Binary responses to the 10 Q-CHAT behavioural items (eye contact, pointing, pretend play, response to name, etc.) |
| `Age_Mons` | Age of the toddler in months |
| `Qchat-10-Score` | Aggregate Q-CHAT-10 score (0–10) |
| `Sex`, `Ethnicity`, `Jaundice`, `Family_mem_with_ASD` | Demographic and clinical history attributes |
| `Who_completed_the_test` | Respondent (parent, family member, healthcare professional, …) |
| `ClassASD_Traits` | **Target** — whether ASD traits are indicated (`Yes` / `No`) |

---

## Methodology

### 1. Preprocessing
- Target encoded to binary (`Yes` → 1, `No` → 0).
- Feature scaling with `StandardScaler` (fit on train, applied to test — no leakage across the split).
- Stratified 80/20 train–test split (`random_state=42`, 843 train / 211 test).

### 2. Feature Selection
Rather than using all 10 questionnaire items, the study narrows to the **five most informative behavioural indicators** — `A4`, `A5`, `A6`, `A7`, `A9` — cutting questionnaire length in half.

Two configurations are evaluated throughout:

| Configuration | Features Used |
|---|---|
| **With Q-CHAT score** | `Qchat-10-Score`, `A9`, `A5`, `A6`, `A7`, `A4` |
| **Without Q-CHAT score** | `A9`, `A5`, `A6`, `A7`, `A4` |

### 3. Models & Hyperparameter Tuning
Six classifiers, each tuned with **`GridSearchCV` (5-fold cross-validation, scoring = accuracy)**:

| Model | Search Space |
|---|---|
| Logistic Regression | `C ∈ {0.1, 1, 10}`, `penalty = l2` |
| Random Forest | `n_estimators ∈ {50, 100, 200}`, `max_depth ∈ {5, 10, 20}` |
| SVM | `C ∈ {0.1, 1, 10}`, `kernel ∈ {linear, rbf}` |
| K-Nearest Neighbours | `n_neighbors ∈ {3, 5, 7}`, `weights ∈ {uniform, distance}` |
| Decision Tree | `max_depth ∈ {5, 10, 20}`, `criterion ∈ {gini, entropy}` |
| Gradient Boosting | `n_estimators ∈ {50, 100, 200}`, `learning_rate ∈ {0.01, 0.1, 0.2}` |

### 4. Class Imbalance Handling
The dataset is skewed roughly 70/30, so a second experiment re-runs every model under four sampling strategies (applied to the **training split only**, to keep the test set representative of the real distribution):

- **Original** (no resampling, baseline)
- **SMOTE** — synthetic minority oversampling
- **Random Undersampling** — majority class downsampled
- **SMOTEENN** — hybrid oversampling + Edited Nearest Neighbours cleaning

---

## Key Finding: Target Leakage

Every model in the *"With Q-CHAT-10 score"* configuration reaches **100% accuracy** — a result that looks impressive but is, on inspection, **not a genuine modelling achievement**.

Analysis of the data reveals a deterministic relationship between the score and the label:

| Class | Q-CHAT-10 Score Range |
|---|---|
| `No` | 0 – 3 |
| `Yes` | 4 – 10 |

The target is simply a **threshold applied to `Qchat-10-Score`** at 4. Including that column hands the model the answer key, so 100% accuracy merely confirms the models can learn a step function — a textbook case of **target leakage**.

**This makes the "Without Q-CHAT-10 score" configuration the only meaningful benchmark**, and it is the configuration the conclusions below are drawn from. Reaching **~92% accuracy from just five binary questionnaire items** — with no access to the aggregate score — is the real result of this study.

*Recognising and isolating this leakage was central to the analysis: it is precisely the kind of artefact that makes a healthcare ML result look deployable when it is not.*

---

## Results

### Experiment 1 — Tuned models (GridSearchCV), no resampling

| Model | With Q-CHAT (leaky) | **Without Q-CHAT (valid)** | Best Params (without) |
|---|---|---|---|
| **Logistic Regression** | 100.00% | **92.42%** 🥇 | `C=0.1, penalty=l2` |
| SVM | 100.00% | 91.94% | `C=0.1, kernel=rbf` |
| Gradient Boosting | 100.00% | 91.94% | `lr=0.01, n_estimators=200` |
| Random Forest | 100.00% | 91.47% | `max_depth=5, n_estimators=100` |
| Decision Tree | 100.00% | 91.00% | `criterion=gini, max_depth=5` |
| KNN | 100.00% | 90.05% | `n_neighbors=7, weights=uniform` |

### Experiment 2 — Balancing strategies (without Q-CHAT score)

| Model | Original | SMOTE | Random Undersampling | SMOTEENN |
|---|---|---|---|---|
| **Logistic Regression** | **92.42%** | 90.99% | 89.57% | **92.42%** |
| Gradient Boosting | **92.42%** | 90.52% | 88.63% | 89.10% |
| SVM | 91.94% | 90.05% | 90.05% | 89.10% |
| Random Forest | 90.99% | 89.10% | 89.10% | 89.10% |
| Decision Tree | 90.99% | 89.10% | 88.15% | 89.10% |
| KNN | 90.52% | 89.57% | 81.99% | 89.57% |

### Takeaways

- **Logistic Regression is the best model overall (92.42%)** — a linear model matching or beating every ensemble here, which indicates the decision boundary over Q-CHAT items is close to linearly separable. It is also the most interpretable option, a real advantage in a clinical screening context.
- **Resampling did not help.** Every balancing strategy left accuracy flat or degraded it; Random Undersampling hurt most (KNN dropped 8.5 points) by discarding usable majority-class data. At a ~70/30 split, the imbalance simply isn't severe enough to need correction.
- **Shallow models generalise best.** Optimal tree depth was consistently 5 and regularisation strength was high (`C=0.1`), pointing to a small, low-complexity feature space where deeper models only overfit.
- **Halving the questionnaire costs little.** Five of ten behavioural items retain ~92% accuracy, suggesting a meaningfully shorter screening instrument is viable.

---

## Project Structure

```
.
├── multi_model_analysis.ipynb   # Full analysis: preprocessing, tuning, balancing, evaluation
├── dataset.csv                  # Toddler Q-CHAT-10 screening dataset (1,054 records)
├── requirements.txt             # Python dependencies
└── README.md
```

Running the notebook additionally generates:

| File | Contents |
|---|---|
| `model_results.csv` | Experiment 1 — tuned model accuracies, best params, per-class reports |
| `balanced_model_results.csv` | Experiment 2 — accuracies across all balancing strategies |

---

## Getting Started

### Prerequisites
- Python 3.8+
- pip

### Installation

```bash
# Clone the repository
git clone https://github.com/suyoghavare/Enhancing-ASD-Detection-Using-Machine-Learning.git
cd Enhancing-ASD-Detection-Using-Machine-Learning

# (Recommended) create a virtual environment
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Running the Analysis

```bash
jupyter notebook multi_model_analysis.ipynb
```

Run all cells top to bottom. The full grid search over both experiments completes in a few minutes on a standard laptop CPU.

---

## Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3 |
| Data handling | pandas |
| Machine learning | scikit-learn |
| Imbalanced learning | imbalanced-learn (SMOTE, RandomUnderSampler, SMOTEENN) |
| Environment | Jupyter Notebook |

---

## Limitations & Future Work

**Limitations**
- Accuracy alone is a weak headline metric on imbalanced data — **recall/sensitivity matters far more in screening**, where a false negative (a missed case) is much costlier than a false positive.
- The dataset is modest (1,054 records) and demographically skewed (~70% male), limiting generalisability.
- Q-CHAT-10 captures parent-reported behaviour, which carries reporting bias.

**Planned Extensions**
- [ ] Report **ROC-AUC, precision-recall curves, and confusion matrices**, and optimise the decision threshold for sensitivity rather than accuracy
- [ ] Add **SHAP / feature-importance analysis** to explain individual predictions — essential for clinical trust
- [ ] Use **stratified k-fold cross-validation** for evaluation instead of a single hold-out split, for tighter confidence intervals
- [ ] Formalise feature selection (RFE, mutual information) rather than a fixed five-item subset
- [ ] Benchmark **XGBoost / LightGBM**, and validate against an external toddler cohort
- [ ] Deploy the best model as a lightweight **Streamlit/Flask screening demo**

---

## Author

**Suyog Havare**

- GitHub: [@suyoghavare](https://github.com/suyoghavare)

---

## License

Released under the MIT License — free to use for academic and research purposes.

> **Medical disclaimer:** This project is for research and educational use only. It does not provide medical advice and must not be used to diagnose or treat any condition. Always consult a qualified healthcare professional.
