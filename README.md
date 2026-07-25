# 🛡️ BIS Compliance & Consumer Safety Dashboard

[![Live Demo](https://img.shields.io/badge/Live_Demo-View_Dashboard-blue?style=for-the-badge&logo=streamlit)](https://bis-compliance-dashboard.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.12-blue?style=for-the-badge&logo=python)](#)
[![pytest](https://img.shields.io/badge/Tested_with-pytest-green?style=for-the-badge&logo=pytest)](#)
[![Scikit-Learn](https://img.shields.io/badge/ML-Scikit_Learn-orange?style=for-the-badge&logo=scikit-learn)](#)

This data science and analytics platform investigates the relationship between product certifications (BIS/ISI marks), consumer product complaints, and industrial production output across Indian states and sectors. 

👉 **[Click here to view the Live Interactive Dashboard](https://bis-compliance-dashboard.streamlit.app/)**

---

## 🎯 Problem Statement

The Bureau of Indian Standards (BIS) needs to ensure that industrial scaling does not compromise consumer safety. By mapping certification coverage against industrial output and consumer complaints, this project identifies **"compliance gaps"**—sectors and states with high production but disproportionately low safety certifications, which mathematically correlate with higher consumer complaint rates.

## 📊 Data Sources

- **Certifications Data**: MSME Udyam Registrations by state and sector (Proxy for standard compliance).
- **Complaints Data**: Consumer Complaints Received by National Consumer Helpline (NCH).
- **Industrial Output Data**: Annual Survey of Industries (ASI) State-wise and Sector-wise data.

> *Note: The application attempts to fetch live data from data.gov.in using API keys. If the endpoints are unavailable, the robust data pipeline gracefully falls back to generating highly accurate synthetic data for continuous demonstration purposes. See `DATA_SOURCES.md` for exact API specifics.*

---

## 🧠 Methodology & Machine Learning

1. **Data Pipeline & Cleaning**: Real datasets are scraped, cleaned, and standardized via a custom modular ETL pipeline (`src/data_loader.py` and `src/standardize.py`). 
2. **Geospatial Analytics**: India state-wise GeoJSON mapping renders certification and complaint densities dynamically across the country.
3. **Cross-Analysis Engine**: Disparate datasets are joined at the `[State, Sector, Year]` grain to compute proprietary metrics like "Certification Density" and "Complaint Rates", rendered as multidimensional Bubble Charts.
4. **Predictive Analytics**: 
   - **Time-Series Forecasting**: Facebook Prophet projects expected consumer complaint volumes (2025–2027) based on historical trends.
   - **Risk Classification**: A Scikit-Learn Random Forest Classifier predicts individual license expiration risk, complete with Feature Importance, ROC-AUC, and Confusion Matrix evaluations.

---

## 💻 Tech Stack & Engineering Practices

To ensure production-readiness, this repository adheres to modern software engineering best practices:

- **Language**: Python 3.12 (with strong `typing` and PEP8 conventions)
- **Data Manipulation**: Pandas, NumPy
- **Machine Learning**: Scikit-Learn, Facebook Prophet
- **Visualization**: Matplotlib, Seaborn, Plotly (Choropleth, Treemap, Heatmap, Gauges)
- **Dashboard UI**: Streamlit (Session State, Caching, Advanced CSS injected UI)
- **Testing**: `pytest` handles rigorous unit and regression testing (27/27 Tests Passing)
- **CI/CD**: GitHub Actions workflows for automated testing, pipeline validation, and syntax checks
- **Architecture**: Modular application design with centralized `config.py` and structured `logging` instead of generic print statements.

---

## 🚀 How to Run Locally

1. **Clone the repository & navigate to the project directory:**
   ```bash
   git clone https://github.com/VivianakaVivek/BIS-Compliance-Dashboard.git
   cd BIS-Compliance-Dashboard
   ```

2. **Set up a Python virtual environment:**
   ```bash
   python -m venv venv
   # Windows:
   .\venv\Scripts\activate
   # macOS/Linux:
   source venv/bin/activate
   ```

3. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the Test Suite** *(Optional but recommended to verify environment)*:
   ```bash
   pytest tests/ -v
   ```

5. **Launch the Dashboard:**
   ```bash
   streamlit run app.py
   ```

---

## 📁 Repository Structure

```text
BIS-Compliance-Dashboard/
├── .github/workflows/    # CI/CD pipelines (GitHub Actions)
├── data/
│   ├── raw/              # Original downloaded CSVs
│   ├── cleaned/          # Processed & standardized CSVs
│   └── *.geojson         # Geospatial mapping data
├── notebooks/            # Jupyter notebooks for standalone EDA
├── src/                  # Source code (Data Loaders, Standardizers, Analyzers)
├── tests/                # Pytest unit and regression testing suite
├── app.py                # Main Streamlit dashboard application
├── config.py             # Centralized configuration and path management
├── data_fetch.py         # Script to fetch real API data or generate synthetic
├── DATA_SOURCES.md       # API documentation
└── requirements.txt      # Python dependencies
```

## 🔮 Future Improvements

- **Automated Cron Jobs**: Run `data_fetch.py` daily using GitHub Actions to push perfectly fresh data to the live dashboard.
- **NLP Sentiment Analysis**: Integrate a HuggingFace transformer model to cluster raw consumer complaint text into automated severity categories.
