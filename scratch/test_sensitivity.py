import pandas as pd
import joblib
import os

model = joblib.load('models/climate_model.pkl')
encoder = joblib.load('models/country_encoder.pkl')
df = pd.read_csv('data/processed/climate_master_dataset.csv')

# Test for India, 2026
country = "India"
year = 2026
country_enc = encoder.transform([country])[0]
last_record = df[df['Country'] == country].sort_values('Year').iloc[-1]
last_temp = last_record['Avg_Temperature']

def predict(co2, rain, sea):
    input_data = pd.DataFrame({
        'CO2': [co2],
        'Rainfall_mm': [rain],
        'Sea_Level': [sea],
        'Year': [year],
        'Country_Enc': [country_enc],
        'Temp_Lag1': [last_temp]
    })
    return model.predict(input_data)[0]

base_co2 = last_record['CO2']
base_rain = last_record['Rainfall_mm']
base_sea = last_record['Sea_Level']

print(f"Base Prediction (CO2={base_co2:.2f}, Rain={base_rain:.2f}): {predict(base_co2, base_rain, base_sea):.4f}")
print(f"Increased CO2 (+10): {predict(base_co2 + 10, base_rain, base_sea):.4f}")
print(f"Decreased Rain (-500): {predict(base_co2, base_rain - 500, base_sea):.4f}")
print(f"Both (CO2+10, Rain-500): {predict(base_co2 + 10, base_rain - 500, base_sea):.4f}")
