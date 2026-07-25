# DATA_SOURCES.md

This document lists the real public data sources used for the BIS Product Standards & Consumer Safety Dashboard.

### 1. Industrial Output (IIP)
- **Source:** Ministry of Statistics and Programme Implementation (MOSPI) via data.gov.in
- **Dataset:** Annual Survey of Industries (ASI) State-wise and Sector-wise data
- **URL:** [https://data.gov.in/catalog/annual-survey-industries-asi](https://data.gov.in/catalog/annual-survey-industries-asi)
- **Notes:** Used as a proxy for state-level industrial output because true monthly IIP is fragmented at the state level.

### 2. Consumer Complaints
- **Source:** National Consumer Helpline via data.gov.in
- **Dataset:** Consumer Complaints Received by National Consumer Helpline (NCH)
- **URL:** [https://data.gov.in/catalog/consumer-complaints-received-national-consumer-helpline-nch](https://data.gov.in/catalog/consumer-complaints-received-national-consumer-helpline-nch)
- **Notes:** Filtered by sector and state to align with the master categories.

### 3. BIS Certification Coverage (Proxy)
- **Source:** Ministry of Micro, Small and Medium Enterprises via data.gov.in
- **Dataset:** State-wise and Industry-wise Distribution of MSMEs
- **URL:** [https://data.gov.in/catalog/state-wise-and-industry-wise-distribution-micro-small-and-medium-enterprises-msmes](https://data.gov.in/catalog/state-wise-and-industry-wise-distribution-micro-small-and-medium-enterprises-msmes)
- **Notes:** Since the Bureau of Indian Standards (BIS) does not publish a live, granular public database of active licenses by state/sector on data.gov.in, we use MSME Udyam Registrations as a highly correlated proxy for standard compliance and enterprise formalization density.

### Geographic Data
- **Source:** Post-2019 India States Data (india-in-data)
- **Dataset:** GeoJSON Data of Indian States (Accurate J&K and Ladakh Boundaries)
- **URL:** [https://raw.githubusercontent.com/india-in-data/india-states-2019/master/india_states.geojson](https://raw.githubusercontent.com/india-in-data/india-states-2019/master/india_states.geojson)
- **Notes:** Used to render accurate choropleth maps in Plotly reflecting the 2019 reorganization.
