import pandas as pd
import numpy as np
import os
import joblib
import xgboost as xgb
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt

# ==============================
# Setup
# ==============================
output_folder = "plots"
model_folder = "models"
for folder in [output_folder, model_folder]:
    if not os.path.exists(folder):
        os.makedirs(folder)

model_path_hist = os.path.join(model_folder, "climate_model_hist.pkl")
model_path_sci = os.path.join(model_folder, "climate_model_sci.pkl")
encoder_path = os.path.join(model_folder, "country_encoder.pkl")

# ==============================
# Load data
# ==============================
data_path = "data/processed/climate_master_dataset.csv"
if not os.path.exists(data_path):
    print(f"Error: Processed data not found. Run src/preprocess.py first.")
    exit()

df = pd.read_csv(data_path).dropna()

# ==============================
# Encoding
# ==============================
le = LabelEncoder()
df['Country_Enc'] = le.fit_transform(df['Country'])
joblib.dump(le, encoder_path)

# ==============================
# 1. Historical Model (Gradient Boosting for Stability/Accuracy)
# ==============================
features_h = ['CO2', 'Rainfall_mm', 'Sea_Level', 'Year', 'Country_Enc', 'Temp_Lag1']
target_h = 'Avg_Temperature'

X_h = df[features_h]
y_h = df[target_h]
X_h_train, X_h_test, y_h_train, y_h_test = train_test_split(X_h, y_h, test_size=0.2, random_state=42)

print("Training Historical Model (Gradient Boosting)...")
mod_h = GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42)
mod_h.fit(X_h_train, y_h_train)
joblib.dump(mod_h, model_path_hist)

# ==============================
# 2. Scientific Model (Linear Regression for Extrapolation)
# ==============================
# NOTE: We EXCLUDE 'Year' here to prevent it from stealing the warming trend signal.
# This forces the model to attribute warming to CO2 and Rainfall, making it responsive to sliders.
features_s = ['CO2', 'Rainfall_mm', 'Sea_Level']
target_s = 'Temp_Anomaly'

X_s = df[features_s]
y_s = df[target_s]
X_s_train, X_s_test, y_s_train, y_s_test = train_test_split(X_s, y_s, test_size=0.2, random_state=42)

print("Training Scientific Model (Linear Regression, Driver-Focused)...")
mod_s = LinearRegression()
mod_s.fit(X_s_train, y_s_train)

# Check CO2 coefficient
co2_coef = mod_s.coef_[0]
print(f"Science Engine CO2 Sensitivity (Drivers only): {co2_coef:.4f}")

joblib.dump(mod_s, model_path_sci)

# ==============================
# Evaluation
# ==============================
r2_h = r2_score(y_h_test, mod_h.predict(X_h_test))
# For evaluation of Sci model, we must use the driver features subset
r2_s = r2_score(y_s_test, mod_s.predict(X_s_test))

print("\nModel Performance:")
print(f"Historical (R2 Absolute): {r2_h:.4f}")
print(f"Scientific (R2 Anomaly): {r2_s:.4f}")

# Plotting
plt.figure(figsize=(10, 5))
plt.scatter(y_h_test, mod_h.predict(X_h_test), alpha=0.3, color='blue')
plt.plot([y_h.min(), y_h.max()], [y_h.min(), y_h.max()], 'r--')
plt.title(f"Historical Accuracy (R2: {r2_h:.4f})")
plt.savefig(f"{output_folder}/accuracy_hist.png")
plt.close()

print(f"\nModels optimized for both Accuracy and Driver-Responsive Science saved.")