import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import joblib
import os
import xgboost as xgb
from scipy import stats

# ==============================
# Page config
# ==============================
st.set_page_config(
    page_title="Climate Analyzer",
    layout="wide",
    page_icon="🌍"
)

# Custom CSS for Sleek UI
st.markdown("""
<style>
    .main {
        background-color: #0e1117;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.4rem !important;
        font-weight: 700;
    }
    /* Universal selector to force ALL metric text to black for visibility in Dark Theme */
    div[data-testid="stMetric"] * {
        color: #1a202c !important; 
    }
    .stMetric {
        background-color: #ffffff !important;
        padding: 8px !important;
        border-radius: 6px;
        border: 1px solid #e2e8f0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    /* Orange Predict Button */
    div.stButton > button {
        background: linear-gradient(90deg, #f97316, #ea580c) !important;
        color: white !important;
        padding: 10px 20px !important;
        font-weight: bold !important;
        border-radius: 6px !important;
    }
    .prediction-card {
        background: white;
        border-radius: 12px;
        border: 1.5px solid #ea580c;
        padding: 15px;
        text-align: center;
        color: #1a202c;
        margin-bottom: 20px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .prediction-card small {
        color: #555555 !important;
    }
</style>
""", unsafe_allow_html=True)

st.title("🌍 Climate Trend Analyzer: Hybrid Engine")

# ==============================
# Load data & Dual Models
# ==============================
@st.cache_data
def load_data():
    path = "data/processed/climate_master_dataset.csv"
    return pd.read_csv(path) if os.path.exists(path) else None

df = load_data()

@st.cache_resource
def load_ml_assets():
    m_hist = joblib.load("models/climate_model_hist.pkl") if os.path.exists("models/climate_model_hist.pkl") else None
    m_sci = joblib.load("models/climate_model_sci.pkl") if os.path.exists("models/climate_model_sci.pkl") else None
    enc = joblib.load("models/country_encoder.pkl") if os.path.exists("models/country_encoder.pkl") else None
    return m_hist, m_sci, enc

# Sidebar Refresh Logic
if st.sidebar.button("🔄 Refresh AI Models"):
    st.cache_resource.clear()
    st.rerun()

model_h, model_s, encoder = load_ml_assets()

if df is None:
    st.error("❌ Processed data not found.")
    st.stop()

# ==============================
# Sidebar
# ==============================
countries = sorted(df['Country'].unique())
selected_countries = st.sidebar.multiselect("Active Countries", countries, default=["India", "United States"] if "India" in countries else countries[:2])
year_min, year_max = int(df['Year'].min()), int(df['Year'].max())
year_range = st.sidebar.slider("Historical Sweep", year_min, year_max, (year_min, year_max))
filtered_df = df[(df['Country'].isin(selected_countries)) & (df['Year'] >= year_range[0]) & (df['Year'] <= year_range[1])]

# ==============================
# KPI Section
# ==============================
st.subheader("📊 Key Indictors")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Avg Temp", f"{filtered_df['Avg_Temperature'].mean():.2f} °C")
m2.metric("Avg Rain", f"{filtered_df['Rainfall_mm'].mean():.1f} mm")
m3.metric("Avg CO₂", f"{filtered_df['CO2'].mean():.1f}")
m4.metric("Avg Sea Level", f"{filtered_df['Sea_Level'].mean():.2f} mm")

# ==============================
# Tabs
# ==============================
tab1, tab2, tab3 = st.tabs(["📈 Trends", "🔍 Analysis", "⚖️ Hybrid AI Forecaster"])

def apply_plot_style(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=11, fontweight='bold', pad=10)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.set_facecolor('#ffffff')

with tab1:
    colA, colB = st.columns(2)
    with colA:
        fig1, ax1 = plt.subplots(figsize=(8, 4.5))
        fig1.patch.set_facecolor('#ffffff')
        for c in selected_countries:
            cdf = filtered_df[filtered_df['Country'] == c]
            ax1.plot(cdf['Year'], cdf['Avg_Temperature'], label=c, marker='o', markersize=2)
        apply_plot_style(ax1, "Temperature Trail", "Year", "Temp (°C)")
        ax1.legend(fontsize=8); st.pyplot(fig1)
    with colB:
        fig2, ax2 = plt.subplots(figsize=(8, 4.5))
        fig2.patch.set_facecolor('#ffffff')
        co2_y = filtered_df.groupby('Year')['CO2'].mean().reset_index()
        ax2.plot(co2_y['Year'], co2_y['CO2'], color='green', linewidth=1.5)
        ax2.fill_between(co2_y['Year'], co2_y['CO2'], color='green', alpha=0.1)
        apply_plot_style(ax2, "CO2 Accumulation", "Year", "Index")
        st.pyplot(fig2)

    st.divider()
    colC, colD = st.columns(2)
    with colC:
        fig3, ax3 = plt.subplots(figsize=(8, 4.5))
        fig3.patch.set_facecolor('#ffffff')
        rain_y = filtered_df.groupby('Year')['Rainfall_mm'].mean().reset_index()
        ax3.bar(rain_y['Year'], rain_y['Rainfall_mm'], color='skyblue')
        apply_plot_style(ax3, "Precipitation Variance", "Year", "Rain (mm)")
        st.pyplot(fig3)
    with colD:
        fig4, ax4 = plt.subplots(figsize=(8, 4.5))
        fig4.patch.set_facecolor('#ffffff')
        for c in selected_countries:
            cdf = filtered_df[filtered_df['Country'] == c]
            ax4.plot(cdf['Year'], cdf['Sea_Level'], label=c, linestyle='--')
        apply_plot_style(ax4, "Relative Sea Level", "Year", "Sea Level (mm)")
        ax4.legend(fontsize=8); st.pyplot(fig4)

with tab2:
    colE, colF = st.columns(2)
    with colE:
        fig5, ax5 = plt.subplots(figsize=(8, 5))
        fig5.patch.set_facecolor('#ffffff')
        x, y = filtered_df['Rainfall_mm'], filtered_df['Avg_Temperature']
        ax5.scatter(x, y, alpha=0.4, c=filtered_df['Year'], cmap='coolwarm', s=20)
        mask = (~np.isnan(x)) & (~np.isnan(y))
        slope, intercept, r_val, _, _ = stats.linregress(x[mask], y[mask])
        ax5.plot(x, slope*x + intercept, color='red', linestyle='--', linewidth=1, label=f'R²: {r_v**2:.2f}' if 'r_v' in locals() else f'R²: {r_val**2:.2f}')
        apply_plot_style(ax5, "Rainfall Impact", "Rain (mm)", "Temp (°C)")
        ax5.legend(fontsize=8); st.pyplot(fig5)
    with colF:
        fig6, ax6 = plt.subplots(figsize=(8, 5))
        fig6.patch.set_facecolor('#ffffff')
        x, y = filtered_df['CO2'], filtered_df['Avg_Temperature']
        ax6.scatter(x, y, alpha=0.5, color='orange', s=25)
        mask = (~np.isnan(x)) & (~np.isnan(y))
        slope, intercept, r_val, _, _ = stats.linregress(x[mask], y[mask])
        ax6.plot(x, slope*x + intercept, color='blue', label='Trend')
        apply_plot_style(ax6, "CO₂ Driver", "CO2", "Temp (°C)")
        ax6.legend(fontsize=8); st.pyplot(fig6)

with tab3:
    st.subheader("🤖 Dual-Engine AI Forecaster")
    
    bal_val = st.slider("⚖️ Balance: 📜 History Focus ↔ 🔬 Science Focus", 0, 100, 50)
    w_sci, w_hist = bal_val / 100.0, (100 - bal_val) / 100.0

    st.divider()
    
    colP1, colP2 = st.columns([1, 2.2])
    with colP1:
        p_country = st.selectbox("Forecast Country", countries, index=countries.index("India") if "India" in countries else 0)
        p_year = st.slider("Forecast Year", year_max + 1, year_max + 20, year_max + 2)
        
        c_data = df[df['Country'] == p_country].sort_values('Year')
        last_rec = c_data.iloc[-1]
        
        sim_co2 = st.slider("CO₂ Intake", float(df['CO2'].min()), 8.0, float(last_rec['CO2']))
        sim_rain = st.slider("Rainfall Simulation", float(df['Rainfall_mm'].min()), float(df['Rainfall_mm'].max()), float(last_rec['Rainfall_mm']))
        sim_sea = st.slider("Sea Level Simulation", float(df['Sea_Level'].min()), float(df['Sea_Level'].max() * 3), float(last_rec['Sea_Level']))
        
        predict_btn = st.button("Generate Forecaster Prediction")
    
    with colP2:
        if predict_btn:
            c_enc = encoder.transform([p_country])[0]
            
            # 1. Historical Prediction
            # Order: [CO2, Rainfall_mm, Sea_Level, Year, Country_Enc, Temp_Lag1]
            in_h = pd.DataFrame({'CO2':[sim_co2], 'Rainfall_mm':[sim_rain], 'Sea_Level':[sim_sea], 'Year':[p_year], 'Country_Enc':[c_enc], 'Temp_Lag1':[last_rec['Avg_Temperature']]})
            pred_h = model_h.predict(in_h)[0]
            
            # 2. Scientific Prediction (Linear Anomaly)
            # Order: [CO2, Rainfall_mm, Sea_Level]
            in_s = pd.DataFrame({'CO2':[sim_co2], 'Rainfall_mm':[sim_rain], 'Sea_Level':[sim_sea]})
            ps_anomaly = model_s.predict(in_s)[0]
            pred_s = ps_anomaly + last_rec['Country_Mean_Temp']
            
            final_pred = (w_hist * pred_h) + (w_sci * pred_s)
            
            st.markdown(f"""
            <div class="prediction-card">
                <p style="margin: 0; font-size: 0.85rem; color: #555;">Projection for {p_country} ({p_year})</p>
                <h2 style="margin: 5px 0; font-size: 2.2rem; color: #ea580c;">{final_pred:.2f} °C</h2>
                <div style="display: flex; justify-content: space-around; margin-top: 10px; border-top: 1px solid #f1f5f9; padding-top: 10px;">
                    <div><small>📜 History</small><br><span style="color: #334155; font-weight: bold;">{pred_h:.2f} °C</span></div>
                    <div><small>🔬 Science</small><br><span style="color: #334155; font-weight: bold;">{pred_s:.2f} °C</span></div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            fig7, ax7 = plt.subplots(figsize=(10, 3.8))
            fig7.patch.set_facecolor('#ffffff')
            ax7.plot(c_data['Year'], c_data['Avg_Temperature'], label='Historical', color='#94a3b8', alpha=0.5)
            ax7.scatter(p_year, final_pred, color='#ea580c', s=120, zorder=5, label=f'Hybrid ({p_year})', edgecolors='white', linewidth=1)
            apply_plot_style(ax7, f"Projected path - {p_country}", "Year", "Temp (°C)")
            ax7.legend(fontsize=8); st.pyplot(fig7)
        else:
            st.info("Adjust parameters and click Generate.")