import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from sklearn.preprocessing import LabelEncoder
import joblib

df = pd.read_csv('data/processed/climate_master_dataset.csv').dropna()
le = LabelEncoder()
df['Country_Enc'] = le.fit_transform(df['Country'])

# features
features_hist = ['CO2', 'Rainfall_mm', 'Sea_Level', 'Year', 'Country_Enc', 'Temp_Lag1']
features_sci = ['CO2', 'Rainfall_mm', 'Sea_Level', 'Year', 'Country_Enc']

X_hist = df[features_hist]
X_sci = df[features_sci]
y = df['Avg_Temperature']

X_h_train, X_h_test, y_train, y_test = train_test_split(X_hist, y, test_size=0.2, random_state=42)
X_s_train, X_s_test, _, _ = train_test_split(X_sci, y, test_size=0.2, random_state=42)

# Model A: Historical (XGBoost)
print("Training Historical Model...")
mod_h = xgb.XGBRegressor(n_estimators=100, max_depth=5, random_state=42)
mod_h.fit(X_h_train, y_train)
r2_h = r2_score(y_test, mod_h.predict(X_h_test))
print(f"Historical R2: {r2_h:.4f}")

# Model B: Scientific (XGBoost with Monotonic Constraints)
# (1) CO2: Increase (+1)
# (2) Rainfall_mm: Decrease (-1) 
# (3) Sea_Level: Increase (+1)
# (4) Year: Increase (+1)
# (5) Country: 0 (No constraint)
constraints = (1, -1, 1, 1, 0)
print("Training Scientific Model (Monotonic)...")
mod_s = xgb.XGBRegressor(
    n_estimators=100, 
    max_depth=5, 
    random_state=42,
    monotone_constraints=constraints
)
mod_s.fit(X_s_train, y_train)
r2_s = r2_score(y_test, mod_s.predict(X_s_test))
print(f"Scientific R2: {r2_s:.4f}")

# Simulating the user's "Science Check"
test_country = "India"
c_idx = le.transform([test_country])[0]
base_row = df[df['Country'] == test_country].sort_values('Year').iloc[-1]

def hybrid_predict(co2, rain, sea, year, weight_sci=0.5):
    # Historical Prediction
    h_in = pd.DataFrame({'CO2':[co2], 'Rainfall_mm':[rain], 'Sea_Level':[sea], 'Year':[year], 'Country_Enc':[c_idx], 'Temp_Lag1':[base_row['Avg_Temperature']]})
    pred_h = mod_h.predict(h_in)[0]
    
    # Scientific Prediction
    s_in = pd.DataFrame({'CO2':[co2], 'Rainfall_mm':[rain], 'Sea_Level':[sea], 'Year':[year], 'Country_Enc':[c_idx]})
    pred_s = mod_s.predict(s_in)[0]
    
    return (1 - weight_sci) * pred_h + weight_sci * pred_s

print("\nSensitivity Test (Hybrid 50/50):")
base = hybrid_predict(base_row['CO2'], base_row['Rainfall_mm'], base_row['Sea_Level'], 2026)
print(f"Base: {base:.4f}")
increased = hybrid_predict(base_row['CO2'] + 10, base_row['Rainfall_mm'] - 500, base_row['Sea_Level'], 2026)
print(f"Increase CO2 & Decrease Rain: {increased:.4f}")
print(f"Directional Match? {'YES' if increased > base else 'NO'}")
