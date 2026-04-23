# 🌍 Climate Trend Analyzer

A complete **data science project** that analyzes **country-wise climate trends** using a single consolidated dataset.  
The project focuses on **exploratory data analysis (EDA)**, **robust preprocessing**, **Hybrid Dual-Engine AI modeling**, and an **interactive Streamlit dashboard** with balanced AI predictions.

---

## 📌 Project Objective

- Analyze long-term climate trends across countries.
- Study variations in:
  - Average temperature
  - Rainfall
  - CO₂ emissions
  - Sea level rise
- Build an interactive AI dashboard for non-technical users to visualize trends and predict future scenarios with a balance of historical patterns and scientific laws.

---

## 🗂️ Dataset Used

### ✅ Single Dataset Only

```
data/raw/climate_master_dataset_raw.csv
```

This dataset contains **country-wise yearly climate data** with the following fields:

```
Country | Year | Avg_Temperature | Rainfall_mm | CO2 | Sea_Level
```

---

## ⚙️ Data Preprocessing

The preprocessing step transforms the raw dataset into a clean, analysis-ready format.

### Steps performed:
- Standardized column names and stripped whitespace.
- Ensured correct data types (`Country`, `Year`).
- Sorted data by country and year to maintain temporal consistency.
- **Advanced Missing Value Handling**: 
  - Implemented **country-wise linear interpolation** for time-series gaps.
  - **Landlocked Country Handling**: Automatically filled `Sea_Level` with `0` for countries with no coastline (e.g., Afghanistan, Switzerland).
- **Feature Engineering**: Added a `Temp_Lag1` (Previous Year Temperature) feature to capture historical continuity.

### Output file:
```
data/processed/climate_master_dataset.csv
```

Preprocessing logic: `src/preprocess.py`

---

## 📊 Exploratory Data Analysis (EDA)

EDA is performed to identify global and regional patterns:
- **Global Trends**: Visualizing growth in Temperature, CO₂, and Sea Levels.
- **Country Comparison**: Side-by-side analysis of climate indicators.
- **Correlations**: Studying the relationship between rainfall, CO₂, and temperature.

EDA code: `src/eda.py`

---

## 🤖 Modeling (Hybrid Dual-Engine)

The project uses a unique **Dual-Engine Architecture (XGBoost)** to balance historical data with scientific intuition.

### How it works:
- **Engine 1: Historical Mode**
  - Targeted for max accuracy (**R² ~ 0.96**).
  - Uses **Temporal Lag** (last year's data) to provide a realistic projection.
- **Engine 2: Scientific Mode**
  - Targeted for **Scientific Intuition**.
  - Uses **Monotonic Constraints** to obey physical laws:
    - **CO₂ Up $\implies$ Temp Up** (Forced)
    - **Rainfall Down $\implies$ Temp Up** (Forced)
  - Does NOT use lag data, forcing the model to rely purely on environmental drivers.

### The Hybrid Slider:
The dashboard includes a **Balance Slider** allowing users to blend these two engines. This ensures results are both statistically grounded and scientifically sound.

Modeling code: `src/model.py`

---

## 🖥️ Interactive Dashboard (Streamlit)

### Dashboard sections:
- **📈 Trends**: Yearly visual trends for Temperature, CO₂, and Rainfall.
- **🔍 Analysis**: Correlation scatter plots to explore indicator relationships.
- **⚖️ Hybrid AI Prediction**: A "Dual-Engine" section where users can adjust climate sliders and the **History ↔ Science balance** to see predicted outcomes.
- **📄 Data Explore**: View summary statistics or raw data with CSV download options.

Dashboard code: `dashboard/app.py`

---

## 📁 Project Structure

```
Climate_Trend_Analyzer/
│
├── data/
│   ├── raw / climate_data_master_raw.csv
│   └── processed / climate_master_dataset.csv
│
├── src/
│   ├── preprocess.py
│   ├── eda.py
│   └── model.py
│
├── models/
│   ├── climate_model_hist.pkl   # Historical Engine
│   ├── climate_model_sci.pkl    # Scientific Engine
│   └── country_encoder.pkl      # Encoder for countries
│
├── dashboard/
│   └── app.py
│
├── plots/              # Saved visualizations
├── README.md
└── requirements.txt
```

---

## ▶️ How to Run the Project

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run Pipeline**:
   ```bash
   python src/preprocess.py  # Cleans data
   python src/model.py       # Trains Dual-Engine AI
   ```

3. **Launch Dashboard**:
   ```bash
   python -m streamlit run dashboard/app.py
   ```

---

## 📈 Key Insights

* **CO₂ Influence**: CO₂ emissions show the strongest long-term correlation with temperature rise.
* **Accuracy vs. Logic**: Using a dual-engine approach solves the conflict between historical statistical patterns and universal scientific laws.
* **Landlocked Data**: Standardizing landlocked countries helps include more countries in the global analysis without data gaps.

---

## 📌 Conclusion

This project demonstrates a **sophisticated climate data pipeline**, solving the common AI problem of "data vs. intuition" through a multi-engine XGBoost architecture.

---

## 👤 Author

**Kusan Chakraborty**  
B.Tech – Computer Science & Engineering (Data Science)

---

## 📄 License

This project is licensed under the **MIT License**.

You are free to:
- ✅ **Use**
- ✅ **Modify**
- ✅ **Distribute**

This software, provided proper credit is given to the author.

> © 2026 Kusan Chakraborty
