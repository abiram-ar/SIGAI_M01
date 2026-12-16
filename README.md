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
