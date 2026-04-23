import pandas as pd
import os

# 1. Load dataset
input_path = 'data/raw/climate_master_dataset_raw.csv'
output_dir = 'data/processed'
output_path = os.path.join(output_dir, 'climate_master_dataset.csv')

if not os.path.exists(input_path):
    print(f"Error: Could not find {input_path}")
    exit()

df = pd.read_csv(input_path)

# 2. Rename columns
df.columns = df.columns.str.strip()
rename_map = {
    'Country Name': 'Country',
    'Average Temperature': 'Avg_Temperature',
    'Rainfall mm': 'Rainfall_mm',
    'Sea_Level Rise(mm)': 'Sea_Level',
    'CO2 Trend': 'CO2'
}
df = df.rename(columns=rename_map)

# 3. Handle missing values using country-wise linear interpolation
print("Interpolating missing values...")
df_interpolated = df.groupby('Country', group_keys=False).apply(
    lambda x: x.sort_values('Year').infer_objects(copy=False).interpolate(method='linear', limit_direction='both'),
    include_groups=True
)

# 4. Handle Landlocked Countries
print("Filling Sea_Level for landlocked countries with 0...")
df_interpolated['Sea_Level'] = df_interpolated['Sea_Level'].fillna(0)

# 5. Feature Engineering: Country Mean & Anomaly
print("Calculating Country Mean and Temperature Anomalies...")
country_means = df_interpolated.groupby('Country')['Avg_Temperature'].mean().reset_index()
country_means = country_means.rename(columns={'Avg_Temperature': 'Country_Mean_Temp'})

df_interpolated = df_interpolated.merge(country_means, on='Country', how='left')
df_interpolated['Temp_Anomaly'] = df_interpolated['Avg_Temperature'] - df_interpolated['Country_Mean_Temp']

# 6. Feature Engineering: Lag Feature (Previous Year Temperature)
print("Adding lag features...")
df_interpolated['Temp_Lag1'] = df_interpolated.groupby('Country')['Avg_Temperature'].shift(1)

# 7. Remove duplicates and drop rows without lag data (first year)
df_clean = df_interpolated.drop_duplicates().dropna(subset=['Temp_Lag1'])

# 8. Create output directory and save
if not os.path.exists(output_dir):
    os.makedirs(output_dir)
df_clean.to_csv(output_path, index=False)

print(f"Success! Final cleaned file with Anomalies and Country Means saved to: {output_path}")
print(f"Total records: {len(df_clean)}")