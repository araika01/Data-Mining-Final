# Bank Account Fraud Detection

**Data Mining — Final Project** · Project type: binary classification

## Team

- Қазыхан Мұхамедәли Қызметханұлы
- Жумат Арай
- Батырбаева Балжан Даулетовна

## Team contribution statement
| Team member | Main responsibilities |
|---|---|
| Қазыхан Мұхамедәли Қызметханұлы | Problem definition and research hypotheses; dataset selection and description; data preprocessing (duplicates, missing values, outliers, encoding, scaling, transformation) |
| Жумат Арай | Exploratory data analysis and visualizations; statistical hypothesis testing (chi-square, t-tests, Spearman, ANOVA); feature engineering, feature selection and PCA |
| Батырбаева Балжан Даулетовна | Classification models and class imbalance treatment; model evaluation, hyperparameter tuning and overfitting check; final model selection, error analysis and conclusions |

All team members reviewed the full project.

## Problem

Bank account opening fraud causes financial losses and operational risk. Fraudulent applications are rare (about 1.1% of all applications), so they are hard to detect without flagging many legitimate customers. The project builds and evaluates classification models that rank new account applications by fraud risk, so that a limited number of applications can be sent for manual review.

Research hypotheses:

- **H1:** Applications using free email providers have a higher fraud rate.
- **H2:** Fraudulent applications have shorter sessions.
- **H3:** More distinct emails linked to a device are associated with more fraud.
- **H4:** Fraudulent applications have higher credit risk scores.

**Main result:** the final model is a Logistic Regression (C = 0.01, balanced class weights), trained on months 0–3 with its decision threshold chosen on month 4. On the unseen test months (5–7) it reaches ROC-AUC = 0.881 and PR-AUC = 0.155 (the baseline gets 0.500 and 0.013). It catches 35.7% of fraud while flagging 2.4% of legitimate applications.

## Dataset

- **Name:** Bank Account Fraud Dataset Suite (NeurIPS 2022), file `Base.csv`
- **Kaggle:** https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022
- **Official repository and datasheet:** https://github.com/feedzai/bank-account-fraud
- **Size:** 1,000,000 records, 31 input features, target `fraud_bool`
- **Note:** the data is synthetic, generated from anonymised real-world banking data.

## Setup

### Option A: Kaggle (recommended)

1. Open the notebook on Kaggle.
2. Click **Add Input** and attach the dataset `sgpjesus/bank-account-fraud-dataset-neurips-2022`.
3. Run all cells (**Run All**). The notebook finds `Base.csv` under `/kaggle/input` automatically.

### Option B: Local

Requirements: Python 3.9 or newer and about 4 GB of free RAM.

```bash
pip install numpy pandas scipy matplotlib seaborn scikit-learn imbalanced-learn joblib kagglehub jupyter
jupyter notebook Final_Data_Mining.ipynb
```

If `BAF_DATA_PATH` is not set, the notebook downloads `Base.csv` with `kagglehub` on the first run. This needs Kaggle API credentials (`~/.kaggle/kaggle.json`). Optional environment variables:

- `BAF_DATA_PATH`: path to an existing local `Base.csv`
- `BAF_OUTPUT_DIR`: output folder (by default `./bank_account_fraud`, or `/kaggle/working/bank_account_fraud` on Kaggle)

A full run takes a few minutes on Kaggle. Most of the time goes to hyperparameter tuning of the tree models.

## File Structure

```
.
├── README.md                     # this file
├── Final_Data_Mining.ipynb       # full analysis and modelling notebook
├── Data_Mining_Final_Report.pdf  # project report
├── Final_Presentation.pdf        # presentation slides
└── bank_account_fraud/           # created by the notebook
    ├── data/                     # dataset overview, feature descriptions, class distribution, missing values
    ├── preprocessing/
    ├── eda/
    ├── feature_engineering/
    ├── visualizations/
    │   ├── preprocessing/        # missing values, outliers, transformations
    │   ├── eda/                  # distributions, correlation heatmap, fraud rates
    │   ├── feature_engineering/  # engineered features, mutual information, PCA
    │   ├── models/               # class imbalance before/after sampling
    │   └── evaluation/           # model comparison, overfitting, ROC/PR curves, confusion matrix, feature importance
    ├── evaluation/               # tuning, validation and test results (CSV), final summary (JSON)
    └── models/
        └── final_model.joblib    # final model, decision threshold and selected features
```

## Run Order

Run the notebook from top to bottom, without skipping cells. Each section uses objects created in the previous ones:

1. **Problem Definition**: objectives and hypotheses
2. **Dataset Description**: imports and configuration, data loading
3. **Data Preprocessing**: duplicates, missing values, outliers, encoding, scaling, transformation
4. **Exploratory Data Analysis**: statistics, visualizations, hypothesis tests
5. **Feature Engineering**: new features, feature selection with mutual information, PCA
6. **Classification Models**: baseline, Logistic Regression, KNN, Decision Tree, Random Forest
7. **Model Evaluation**: chronological train (months 0–3), validation (month 4) and test (months 5–7) split, tuning, overfitting check, final model, test evaluation
8. **Results and Conclusions**: feature importance, error analysis, answers to hypotheses, limitations, future work

`RANDOM_STATE = 42` is used throughout. Small differences in the Random Forest results can appear between scikit-learn versions.
