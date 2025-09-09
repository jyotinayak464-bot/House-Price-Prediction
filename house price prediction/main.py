# ----------------- House Price Prediction with Graphs -----------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import r2_score, mean_absolute_error

# ----------------- Load Dataset -----------------
train = pd.read_csv(r"C:\Users\Jyoti\Documents\er sample\house price prediction\datasets_details\train.csv")
test = pd.read_csv(r"C:\Users\Jyoti\Documents\er sample\house price prediction\datasets_details\test.csv")

print("Train shape:", train.shape)
print("Test shape:", test.shape)

# Target variable
y = train["SalePrice"]
X = train.drop(columns=["SalePrice", "Id"])

# Drop Id column from test too
test_ids = test["Id"]
test = test.drop(columns=["Id"])

# ----------------- Handle Missing Values -----------------
for col in X.columns:
    if X[col].dtype == "object":
        X[col] = X[col].fillna(X[col].mode()[0])
    else:
        X[col] = X[col].fillna(X[col].median())

for col in test.columns:
    if test[col].dtype == "object":
        test[col] = test[col].fillna(test[col].mode()[0])
    else:
        test[col] = test[col].fillna(test[col].median())

# ----------------- One-Hot Encoding -----------------
X = pd.get_dummies(X)
test = pd.get_dummies(test)

# Align columns between train & test
X, test = X.align(test, join="left", axis=1, fill_value=0)

# ----------------- Train/Test Split -----------------
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# ----------------- Random Forest Model -----------------
rf = RandomForestRegressor(n_estimators=300, max_depth=20, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
rf_preds = rf.predict(X_val)

rf_r2 = r2_score(y_val, rf_preds)
rf_mae = mean_absolute_error(y_val, rf_preds)

# ----------------- XGBoost Model -----------------
xgb = XGBRegressor(
    n_estimators=1000,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1,
)
xgb.fit(X_train, y_train)
xgb_preds = xgb.predict(X_val)

xgb_r2 = r2_score(y_val, xgb_preds)
xgb_mae = mean_absolute_error(y_val, xgb_preds)

# ----------------- Results -----------------
print("\n---- Model Performance ----")
print(f"Random Forest → R²: {rf_r2*100:.2f}% | MAE: {rf_mae:.2f}")
print(f"XGBoost       → R²: {xgb_r2*100:.2f}% | MAE: {xgb_mae:.2f}")

# ----------------- Visualization -----------------
# 1. Bar chart comparison
models = ["Random Forest", "XGBoost"]
r2_scores = [rf_r2*100, xgb_r2*100]

plt.figure(figsize=(6,4))
plt.bar(models, r2_scores, color=["green", "orange"])
plt.title("Model Accuracy (R² Score %)")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 100)
plt.show()

# 2. Scatter plot: Actual vs Predicted (XGBoost)
plt.figure(figsize=(6,6))
plt.scatter(y_val, xgb_preds, alpha=0.5, color="blue")
plt.plot([y_val.min(), y_val.max()], [y_val.min(), y_val.max()], "r--")
plt.title("XGBoost: Actual vs Predicted Prices")
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.show()

# ----------------- Final Predictions on Test -----------------
final_preds = xgb.predict(test)

submission = pd.DataFrame({
    "Id": test_ids,
    "SalePrice": final_preds
})
submission.to_csv("submission.csv", index=False)

print("\n✅ Prediction file saved as submission.csv")
print("\n XGBoosts gives more accurate result than the Random Forest")
