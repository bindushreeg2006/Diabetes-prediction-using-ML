# -------------------------------
# 🔹 Import Libraries
# -------------------------------
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import accuracy_score, recall_score, f1_score

import joblib

# -------------------------------
# 🔹 Load Dataset
# -------------------------------
df = pd.read_csv("diabetes.csv")

# -------------------------------
# 🔹 Data Cleaning
# -------------------------------
cols_with_zero = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']

for col in cols_with_zero:
    df[col] = df[col].replace(0, df[col].median())

print("\nZero values after cleaning:\n", (df == 0).sum())

# -------------------------------
# 🔹 Feature & Target
# -------------------------------
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# -------------------------------
# 🔹 Train-Test Split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# 🔹 Feature Scaling
# -------------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -------------------------------
# 🔹 Models (RF Tuned)
# -------------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42
    ),

    "SVM": SVC(),
    "KNN": KNeighborsClassifier()
}

# -------------------------------
# 🔹 Training & Evaluation
# -------------------------------
results = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    results[name] = [acc, rec, f1]

# -------------------------------
# 🔹 Print Results
# -------------------------------
print("\nModel Comparison (Accuracy, Recall, F1):\n")

for model, scores in results.items():
    print(f"{model}: Accuracy={scores[0]:.2f}, Recall={scores[1]:.2f}, F1={scores[2]:.2f}")

# -------------------------------
# 🔹 Best Model Selection
# -------------------------------
best_model_name = max(results, key=lambda x: results[x][0])
print(f"\nBest Model: {best_model_name}")

best_model = models[best_model_name]

# -------------------------------
# 🔹 Save Model & Scaler
# -------------------------------
joblib.dump(best_model, "diabetes_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("\nModel and scaler saved successfully!")
