"""
train_and_save_model.py — Credit Risk Scoring

Run this ONCE to train the credit risk model and save it to disk.
After this runs successfully, app.py loads the saved files instantly.

Before running:
  1. Download cs-training.csv from Kaggle:
     https://www.kaggle.com/c/GiveMeSomeCredit
  2. Place it in this same folder
  3. Run:  python train_and_save_model.py
"""

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

print("Loading data...")
df = pd.read_csv('cs-training.csv', index_col=0)

df.columns = [
    'DefaultNext2Yrs', 'RevolvingUtilization', 'Age', 'Late30to59Days',
    'DebtRatio', 'MonthlyIncome', 'OpenCreditLines', 'Late90Days',
    'RealEstateLoanLines', 'Late60to89Days', 'Dependents'
]

# --- Clean  ---
df['MonthlyIncome'] = df['MonthlyIncome'].fillna(df['MonthlyIncome'].median())
df['Dependents']    = df['Dependents'].fillna(df['Dependents'].median())
df = df[df['Age'] > 0]
df = df[df['RevolvingUtilization'] <= 1.5]

# --- Train ---
X = df.drop(columns=['DefaultNext2Yrs'])
y = df['DefaultNext2Yrs']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Applying SMOTE...")
smote = SMOTE(random_state=42)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)

print("Training XGBoost...")
xgb = XGBClassifier(
    n_estimators=200, learning_rate=0.05, max_depth=4,
    subsample=0.8, colsample_bytree=0.8,
    random_state=42, eval_metric='logloss', verbosity=0
)
xgb.fit(X_train_sm, y_train_sm)

train_acc = xgb.score(X_train, y_train)
test_acc  = xgb.score(X_test, y_test)
print(f"Train accuracy: {train_acc:.3f}")
print(f"Test accuracy : {test_acc:.3f}")

# --- Save everything the app needs ---
joblib.dump(xgb, 'credit_model.pkl')
joblib.dump(list(X_train.columns), 'model_columns.pkl')
joblib.dump(X_train.median().to_dict(), 'model_defaults.pkl')

print()
print("Saved 3 files:")
print("  credit_model.pkl    — the trained XGBoost model")
print("  model_columns.pkl   — exact column order the model expects")
print("  model_defaults.pkl  — median values for unused columns")
print()
print("You can now run: streamlit run app.py")
