# Data Cleaning & Modeling — Loan Data

This repository contains a reproducible script to clean the provided Loan_Data.csv and build a classification model to predict `Loan_Status`. The script follows these preferences:
- Drop duplicates
- Drop rows with missing target (Loan_Status)
- 80/20 stratified train/test split (random_state=42)
- IQR-based outlier removal on numeric features (training set only), factor=1.5
- Numeric imputation: median
- Categorical imputation: mode
- Categorical encoding: OneHotEncoder(handle_unknown='ignore')
- Numeric scaling: RobustScaler
- Models tried: LogisticRegression and RandomForest (randomized hyperparameter search)
- Final pipeline saved

Files:
- clean_and_model_loan_data.py — main script (runnable)
- cleaning_report_template.txt — template for the cleaning report
- .gitignore — standard Python excludes

Requirements
- Python 3.8+
- Recommended packages:
    pip install pandas numpy scikit-learn matplotlib seaborn joblib

Optional (for SMOTE or imbalanced-learn usage):
    pip install imbalanced-learn

How to run
1. Place `Loan_Data.csv` beside the script (or edit DATA_PATH).
2. Install dependencies.
3. Run:
    python clean_and_model_loan_data.py

Outputs (folder: cleaning_outputs/)
- cleaned_train.csv
- cleaned_test.csv
- cleaning_report.txt (summary)
- final_model_pipeline.joblib
- confusion_matrix.png
- roc_curve.png (if probability predictions available)

How to push these files into a new GitHub repo using GitHub CLI (example)
1. Create repo locally and initialize:
    mkdir "Data-Cleaning-Steps"
    cd "Data-Cleaning-Steps"
    # copy files into this directory

2. Create repo on GitHub and push (using gh CLI):
    gh repo create "your-username/Data-Cleaning-Steps" --private --source=. --remote=origin --push

Or standard git:
    git init
    git add .
    git commit -m "Add data cleaning and modeling script"
    git branch -M main
    # create repo on GitHub web or via gh, then:
    git remote add origin git@github.com:your-username/Data-Cleaning-Steps.git
    git push -u origin main

If you want, I can instead commit these files into your existing repo (shinyravi21-coder/loan-eligibility-ml) on a new branch — tell me the branch name and I will push them there.