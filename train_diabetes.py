import pandas as pd, numpy as np, joblib
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from xgboost import XGBClassifier

df = pd.read_csv("diabetes.csv")
cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
df[cols] = df[cols].replace(0, np.nan)  # here 0 means missing
X, y = df.drop(columns="Outcome"), df["Outcome"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

models = {"logreg": LogisticRegression(max_iter=1000, class_weight="balanced"),
          "xgboost": XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05)}
pipes = {n: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), m) for n, m in models.items()}
scores = {n: cross_val_score(p, Xtr, ytr, cv=5, scoring="roc_auc").mean() for n, p in pipes.items()}

best = pipes[max(scores, key=scores.get)].fit(Xtr, ytr)
print(scores)
print(classification_report(yte, best.predict(Xte)))
joblib.dump(best, "diabetes_model.pkl")