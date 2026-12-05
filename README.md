# Portuguese Bank Marketing – Term Deposit Subscription Prediction

## Project Overview

This project uses the Portuguese Bank Marketing dataset to explore customer characteristics and marketing interactions, and to build machine-learning classification models that predict whether a customer will subscribe to a term deposit.

The main objective is to identify potential subscribers while paying particular attention to the minority `yes` class.

## Problem Statement

A bank wants to identify customers who are more likely to subscribe to a term deposit after a marketing campaign contact. Since most customers in the dataset do not subscribe, the classification task is imbalanced. This project compares multiple classification algorithms and evaluates them using metrics that provide more insight than accuracy alone.

## Dataset

* **Dataset:** Bank Marketing – `bank-additional-full.csv`
* **Rows in the original dataset:** 41,188
* **Columns:** 21
* **Target column:** `y` (`yes` / `no`)
* **Target distribution:** approximately 88.73% `no` and 11.27% `yes`
* **Delimiter:** semicolon (`;`)

## Project Workflow

1. **Data loading and understanding**

   * Loaded the CSV using the semicolon delimiter.
   * Examined the dataset structure, feature types, and summary statistics.
2. **Data cleaning**

   * Identified and removed 12 duplicate rows.
   * Checked null values and investigated categorical `unknown` entries.
   * Reviewed numerical feature distributions, skewness, and outliers.
   * Kept potentially informative unusual values rather than removing all outliers.
3. **Exploratory Data Analysis**

   * Examined the target class imbalance.
   * Analysed numerical and categorical features.
   * Explored relationships between subscription and features such as job, month, contact type, and call duration.
   * Investigated correlations among economic indicators.
4. **Feature engineering and leakage prevention**

   * Created a `previously\_contacted` feature from `pdays`.
   * Removed `duration` from model features because call duration is not known before contacting a customer. Keeping it would introduce information leakage for the intended prediction use case.
5. **Train-test split and preprocessing**

   * Used an 80/20 stratified train-test split.
   * Applied median imputation and standard scaling to numerical features.
   * Applied most-frequent imputation and one-hot encoding to categorical features.
   * Used a preprocessing pipeline to fit transformations on training data and apply them consistently to test data.
6. **Model building and evaluation**

   * Compared Logistic Regression, K-Nearest Neighbors, Decision Tree, Random Forest, Gradient Boosting, and XGBoost.
   * Used five-fold stratified cross-validation.
   * Evaluated models using accuracy, precision, recall, F1-score, ROC-AUC, PR-AUC, confusion matrices, and ROC/Precision-Recall curves.
7. **Model tuning and threshold optimization**

   * Used `RandomizedSearchCV` to tune XGBoost.
   * Used `GridSearchCV` to tune Logistic Regression.
   * Selected an XGBoost classification threshold using a validation split rather than relying on the default 0.50 threshold.
8. **Model interpretation and saving**

   * Examined XGBoost feature importance.
   * Demonstrated a sample customer prediction.
   * Saved the fitted model pipeline and selected threshold with Joblib, then loaded them to verify prediction consistency.

## Models Compared

* Logistic Regression
* K-Nearest Neighbors (KNN)
* Decision Tree
* Random Forest
* Gradient Boosting
* XGBoost

## Final Model and Results

The tuned XGBoost pipeline was selected as the final model. Using the validation-selected classification threshold of approximately **0.58**, the notebook reports the following test-set results:

|Metric|Score|
|-|-:|
|Accuracy|0.8775|
|Precision (Yes class)|0.4660|
|Recall (Yes class)|0.5981|
|F1-score (Yes class)|0.5238|

The model identifies approximately 59.8% of actual subscribers, with approximately 46.6% precision for the predicted subscriber class. These results should be interpreted in the context of the dataset's class imbalance and the trade-off between precision and recall.

## Repository Structure

```text
portuguese-bank-marketing/
├── README.md
├── requirements.txt
├── PRCP-1000-Portuguese-Bank-Marketing.ipynb
├── bank-additional-full.csv          
└── bank\_marketing\_xgb.pkl            
```

The notebook currently saves the model artifact as `bank\_marketing\_xgb.pkl`

Installation

1. Clone or download this repository.
2. Create and activate a Python virtual environment (recommended).
3. Install the dependencies:

```bash
pip install -r requirements.txt
```

4. Download `bank-additional-full.csv` from the UCI dataset page linked above and place it in the project folder.
5. Open Jupyter Notebook or JupyterLab:

```bash
jupyter notebook
```

6. Open the notebook and run the cells in order.

## Notes

* The notebook uses local file paths, so make sure the dataset is in the expected project directory before running it.
* The saved Joblib model is optional for reproducing the analysis because the notebook trains the model. If you publish a serialized model, only load it from a source you trust.
* Results can vary slightly with library versions and execution environments.
* This is an educational machine-learning project. Predictions should not be treated as a definitive assessment of an individual customer's behaviour.

## Skills and Tools

* Python
* Pandas and NumPy
* Matplotlib and Seaborn
* Scikit-learn
* XGBoost
* Joblib
* Exploratory Data Analysis
* Data preprocessing and feature engineering
* Classification and model evaluation
* Cross-validation and hyperparameter tuning
* Classification threshold optimization

