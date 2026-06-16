import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score

# Load data
df = pd.read_csv("data/bank-full.csv", sep=";")

# Encode categorical columns
label_encoders = {}
for col in df.select_dtypes(include=["object", "string"]).columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# Features and target
X = df.drop("y", axis=1)
y = df["y"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Logistic Regression
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)

print("=== Logistic Regression ===")
print("Accuracy:", accuracy_score(y_test, lr_pred))
print("Precision:", precision_score(y_test, lr_pred))
print("Recall:", recall_score(y_test, lr_pred))
print("F1 Score:", f1_score(y_test, lr_pred))
print(classification_report(y_test, lr_pred))

import joblib

# Train Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

# Save the trained model
joblib.dump(rf, "models/random_forest_model.pkl")
joblib.dump(label_encoders, "models/label_encoders.pkl")
print("Model and encoders saved successfully!")

# Find at least 2 predicted "Yes" and 2 predicted "No"
predictions = rf.predict(X_test)
probabilities = rf.predict_proba(X_test)

yes_count = 0
no_count = 0

print("\n===== Sample Predictions =====")

for i in range(len(X_test)):
    pred = predictions[i]

    if pred == 1 and yes_count < 2:
        print(f"\nCustomer (Predicted YES)")
        print(X_test.iloc[i])
        print(f"Prediction: Yes")
        print(f"Probability: {probabilities[i][1]:.2%}")
        yes_count += 1

    elif pred == 0 and no_count < 3:
        print(f"\nCustomer (Predicted NO)")
        print(X_test.iloc[i])
        print(f"Prediction: No")
        print(f"Probability: {probabilities[i][1]:.2%}")
        no_count += 1

    if yes_count >= 2 and no_count >= 3:
        break