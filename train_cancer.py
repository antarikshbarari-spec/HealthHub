import joblib
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report

data = load_breast_cancer(as_frame=True)
X = data.data.iloc[:, :10]
y = (data.target == 0).astype(int)  # 1 = malignant
X.assign(cancer=y).to_csv("cancer.csv", index=False)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

models = {"logreg": LogisticRegression(max_iter=1000, class_weight="balanced"),
          "random_forest": RandomForestClassifier(class_weight="balanced", random_state=42),
          "svm": SVC(class_weight="balanced")}
pipes = {n: make_pipeline(StandardScaler(), m) for n, m in models.items()}
scores = {n: cross_val_score(p, Xtr, ytr, cv=5, scoring="roc_auc").mean() for n, p in pipes.items()}

best = pipes[max(scores, key=scores.get)].fit(Xtr, ytr)
print(scores)
print(classification_report(yte, best.predict(Xte)))
joblib.dump(best, "cancer_model.pkl")