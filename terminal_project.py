import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

df = pd.read_csv("Telco-Customer-Churn.csv")

# print(df.head())

df = df.drop(columns="customerID")

df["gender"] = df["gender"].map({"Male": 0, "Female": 1})
df["Partner"] = df["Partner"].map({"Yes": 0, "No": 1})
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["Dependents"] = df["Dependents"].map({"Yes": 0, "No": 1})
df["PhoneService"] = df["PhoneService"].map({"Yes": 0, "No": 1})
df["Churn"] = df["Churn"].map({"Yes": 0, "No": 1})
df["PaperlessBilling"] = df["PaperlessBilling"].map({"Yes": 0, "No": 1})
df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())
df["MultipleLines"] = df["MultipleLines"].map(
    {"Yes": 0, "No": 1, "No phone service": 0}
)
df["InternetService"] = df["InternetService"].map({"DSL": 0, "Fiber optic": 1, "No": 2})
df["OnlineSecurity"] = df["OnlineSecurity"].map(
    {"No": 1, "Yes": 0, "No internet service": 2}
)
df["OnlineBackup"] = df["OnlineBackup"].map(
    {"Yes": 0, "No": 1, "No internet service": 2}
)
df["DeviceProtection"] = df["DeviceProtection"].map(
    {"Yes": 0, "No": 1, "No internet service": 2}
)
df["TechSupport"] = df["TechSupport"].map({"Yes": 0, "No": 1, "No internet service": 2})
df["StreamingTV"] = df["StreamingTV"].map({"Yes": 0, "No": 1, "No internet service": 2})
df["StreamingMovies"] = df["StreamingMovies"].map(
    {"Yes": 0, "No": 1, "No internet service": 2}
)

df["Contract"] = df["Contract"].map({"Month-to-month": 0, "One year": 1, "Two year": 2})
df["PaymentMethod"] = df["PaymentMethod"].map(
    {
        "Electronic check": 0,
        "Mailed check": 1,
        "Bank transfer (automatic)": 2,
        "Credit card (automatic)": 3,
    }
)
X = df.drop(columns="Churn")
y = df["Churn"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(random_state=42, class_weight="balanced", max_depth=5)
model.fit(X_train, y_train)

feature_importances = pd.DataFrame(
    {"Признак": X.columns, "Важность": model.feature_importances_}
)
feature_importances = feature_importances.sort_values(by="Важность", ascending=False)
feature_importances = feature_importances.set_index("Признак")
feature_importances.plot(kind="barh")
plt.tight_layout()


predict_train = model.predict(X_train)
print("X_train -", predict_train[:10])
print("y_train - ", y_train.values[:10])
accuracy_train = accuracy_score(y_train, predict_train)
print(f"Точность тренировочной модели: {accuracy_train * 100:.2f} %")

predict_test = model.predict(X_test)
print("X_test - ", predict_test[:10])
print("y_test - ", y_test.values[:10])
accuracy_test = accuracy_score(y_test, predict_test)
print(f"Точность тестовой модели: {accuracy_test * 100:.2f} %")

cm = confusion_matrix(y_test, predict_test)
print("Матрица ошибок")
print(cm)
plt.show()
