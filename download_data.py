from sklearn.datasets import fetch_openml

df = fetch_openml(data_id=37, as_frame=True).frame
df.columns = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
              "Insulin", "BMI", "DiabetesPedigreeFunction", "Age", "Outcome"]
df["Outcome"] = (df["Outcome"] == "tested_positive").astype(int)
df.to_csv("diabetes.csv", index=False)
print("Saved diabetes.csv", df.shape)