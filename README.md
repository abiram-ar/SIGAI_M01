# SIGAI_M01: Machine Failure Prediction

Predictive maintenance classification on the AI4I 2020 Predictive Maintenance Dataset (`ai4i2020.csv`) predicting `Machine failure` (1 = failed, 0 = did not fail).

## Approach
- **Q2 (Data Understanding & Cleaning):** Inspected dataset structure, missing values, duplicates, and domain anomalies/strange values, and documented cleaning decisions.
- **Q3 (EDA, Feature Engineering & Pipeline):** Plotted feature distributions and failure rates across operational variables and power bins, engineered domain features (`Power [W]`, `temp_diff`, `overstrain_ratio`), and wrapped preprocessing inside a scikit-learn `Pipeline` fitted only on training folds to prevent data leakage.
- **Q1 (Modeling, Imbalance & Evaluation):** Used a stratified 80/20 split (`random_state=42`), class weights for class imbalance, `GridSearchCV` tuned on PR-AUC, threshold selection (`0.3`) via out-of-fold training predictions, and a single final evaluation on the held-out test set.

## Setup
1. Clone this repository and enter the project directory:
   ```bash
   git clone https://github.com/abiram-ar/SIGAI_M01.git
   cd SIGAI_M01

      ```
2. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Download `ai4i2020.csv` (see Dataset) and place it in the project folder. It is **not included** in this repository.
4. Open `SIGAI_M01.ipynb` (or the notebook in this repo) and run it top to bottom. The random seed is fixed at 42, so the results are reproducible.

## Dataset
AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository. It is a **synthetic** dataset whose failures follow rule-based failure modes (TWF, HDF, PWF, OSF, RNF), which explains why some engineered features work so well.

## Key decisions
- Dropped `UDI` and `Product ID` (identifiers) and `TWF, HDF, PWF, OSF, RNF` (they are the failure outcomes, so using them would be data leakage).
- 27 rows disagree between `Machine failure` and the failure flags. I kept them and documented this, because the flags are not model inputs and I cannot verify which column is correct.
- Tuned on PR-AUC, not accuracy, because only 3.39% of machines fail, so a "never fails" model gets 96.6% accuracy with recall 0.
- Chose the threshold (0.3) using out-of-fold training predictions, and ran the test set once.

## Results (held-out test set, tuned Random Forest, threshold 0.3)
| Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| 0.992 | 0.918 | 0.824 | 0.868 | 0.973 | 0.883 |

Confusion matrix: TN 1927, FP 5, FN 12, TP 56. CV PR-AUC was 0.897 ± 0.026, so the test score is within normal variation.

The three engineered columns clearly help: removing them dropped CV PR-AUC from 0.897 to 0.749.

## Files
- `SIGAI_M01.ipynb`: notebook with code, outputs and written answers
- `requirements.txt`: dependencies
- `README.md`: this file
