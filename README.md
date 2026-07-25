# Product Standards & Consumer Safety Ecosystem Dashboard

This data science project investigates the relationship between product certification (BIS/ISI marks), consumer complaints regarding product quality, and industrial production output across Indian states and sectors.

## Problem Statement

The Bureau of Indian Standards (BIS) needs to ensure that industrial growth does not compromise consumer safety. By analyzing certification coverage alongside industrial output and consumer complaints, this project identifies "compliance gaps"—sectors and states with high production but disproportionately low safety certifications, which often correlate with higher consumer complaint rates.

## Data Sources

- **Certifications Data**: MSME Udyam Registrations by state and sector (Proxy for standard compliance).
- **Complaints Data**: Consumer Complaints Received by National Consumer Helpline (NCH).
- **Industrial Output Data**: Annual Survey of Industries (ASI) State-wise and Sector-wise data.

> Note: The app attempts to fetch live data from data.gov.in using API keys. If the API is unavailable, it gracefully falls back to generating high-quality synthetic data for demonstration purposes. See `DATA_SOURCES.md` for exact dataset URLs and API details.

## Methodology

1. **Data Fetching & Cleaning**: Real datasets are scraped from data.gov.in (or generated synthetically). State names and product categories are standardized into master categories.
2. **Geospatial Mapping**: India state-wise GeoJSON is used to map certification and complaint density across the country.
3. **Exploratory Data Analysis (EDA)**: Interactive Treemaps, Heatmaps, and Trendlines are used to analyze temporal and geographic trends.
4. **Cross-Analysis**: Datasets are merged at the `[State, Sector, Year]` level to compute "Certification Density" and "Complaint Rates", rendered as Bubble Charts and Correlation Matrices.
5. **Machine Learning**: Facebook Prophet is utilized for time-series forecasting of consumer complaint volumes, and a Scikit-Learn Random Forest Classifier is deployed to predict individual license expiration risk based on historical compliance.
6. **Dashboarding**: An interactive Streamlit dashboard was built with performance caching, animated UX states, and dynamic filtering.

## Key Findings

- **Correlation**: There is a quantifiable negative correlation between certification density and complaint rates.
- **Complaint Reduction**: Sectors and states with above-median certification density show a lower average complaint rate compared to those below the median.
- **Compliance Gaps**: Specific states and sectors were identified as having high industrial output but low certification density, flagging them for potential compliance audits.

## Tech Stack & Engineering Practices

- **Language**: Python 3 (with `typing` and standard PEP8 practices)
- **Data Manipulation**: Pandas, NumPy
- **Machine Learning**: Scikit-Learn (Random Forest Classification), Facebook Prophet (Time-Series Forecasting)
- **Visualization**: Matplotlib, Seaborn, Plotly (Choropleth, Treemap, Heatmap, Gauges)
- **Dashboard**: Streamlit (Session State, Caching, Animations)
- **Testing**: `pytest` for rigorous unit and regression testing
- **CI/CD**: GitHub Actions for automated testing and validation
- **Architecture**: Modular design with centralized `config.py` and structured `logging`

## How to Run Locally

1. **Navigate to the project root directory**.
2. **Set up a virtual environment**:

   ```bash
   python -m venv venv
   # On Windows:
   .\venv\Scripts\activate
   ```

3. **Install Dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

4. **Fetch Data and Clean it**:

   ```bash
   python data_fetch.py
   python src/data_loader.py
   ```

5. **Run the Test Suite** (Optional but recommended):

   ```bash
   pytest tests/ -v
   ```

6. **Run the Dashboard**:

   ```bash
   streamlit run app.py
   ```

## Folder Structure

```text
project-root/
├── .github/workflows/    # CI/CD pipelines (GitHub Actions)
├── data/
│   ├── raw/              # original downloaded CSVs
│   ├── cleaned/          # processed, standardized CSVs
│   └── india_states.geojson # map data
├── notebooks/            # Jupyter notebooks for EDA
├── src/                  # Source code for data loading and standardizations
├── tests/                # Pytest unit and regression testing suite
├── app.py                # Main Streamlit dashboard
├── config.py             # Centralized configuration and paths
├── data_fetch.py         # Script to fetch real API data or generate synthetic
├── DATA_SOURCES.md       # Full documentation of public APIs used
├── requirements.txt      # Python dependencies
└── README.md             # Project documentation
```

## Software Engineering Standards Applied

To ensure production-readiness, this repository adheres to modern tech/software engineering practices:
- **Comprehensive Unit Testing**: The `tests/` directory contains tests for data loaders, standardizers, model training, and analysis logic using `pytest`.
- **Continuous Integration (CI)**: Configured via GitHub Actions to automatically run tests and syntax checks on every push and pull request.
- **Type Hinting**: All functions in the `src/` module use modern Python type annotations (`typing`).
- **Structured Logging**: Replaced generic `print()` statements with the Python `logging` library for production traceability.
- **Modular Configuration**: All hyper-parameters, data bounds, and file paths are centralized in `config.py`.

## Future Improvements

- **Automated Cron Jobs**: Run `data_fetch.py` daily using GitHub actions to ensure the dashboard data is perfectly fresh.
- **NLP Sentiment Analysis**: Integrate a transformer model to cluster actual consumer complaint descriptions into automated categories.
