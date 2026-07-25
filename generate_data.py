import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Create dirs
os.makedirs('data/raw', exist_ok=True)
os.makedirs('data/cleaned', exist_ok=True)
os.makedirs('notebooks', exist_ok=True)
os.makedirs('src', exist_ok=True)

# Generate synthetic data
np.random.seed(42)

# Full list of all states & UTs exactly matching the GeoJSON
states = [
    'Andaman & Nicobar Island', 'Andhra Pradesh', 'Arunachal Pradesh', 'Assam', 'Bihar', 
    'Chandigarh', 'Chhattisgarh', 'Dadara & Nagar Havelli', 'Daman & Diu', 
    'NCT of Delhi', 'Goa', 'Gujarat', 'Haryana', 'Himachal Pradesh', 'Jammu & Kashmir', 
    'Jharkhand', 'Karnataka', 'Kerala', 'Ladakh', 'Lakshadweep', 'Madhya Pradesh', 
    'Maharashtra', 'Manipur', 'Meghalaya', 'Mizoram', 'Nagaland', 'Odisha', 
    'Puducherry', 'Punjab', 'Rajasthan', 'Sikkim', 'Tamil Nadu', 'Telangana', 
    'Tripura', 'Uttar Pradesh', 'Uttarakhand', 'West Bengal'
]

sectors = ["Electronics", "Automotive", "Food & Beverage", "Textiles", "Construction Materials", "Chemicals", "Pharmaceuticals", "Household Goods", "Electrical Equipment", "Consumer Electronics"]

# 1. certifications.csv
# Expanded year range: 2015 to 2025 (approx 3650 days)
num_certs = 8000
cert_states = np.random.choice(states, num_certs)
cert_sectors = np.random.choice(sectors, num_certs)
cert_categories = [f"{sec} Product {np.random.randint(1, 5)}" for sec in cert_sectors]
cert_dates = [datetime(2015, 1, 1) + timedelta(days=np.random.randint(0, 3650)) for _ in range(num_certs)]
statuses = np.random.choice(['active', 'expired'], num_certs, p=[0.75, 0.25])
validity = np.random.choice([1, 2, 3, 5], num_certs)

certs_df = pd.DataFrame({
    'state': cert_states,
    'sector': cert_sectors,
    'product_category': cert_categories,
    'certification_date': cert_dates,
    'license_status': statuses,
    'license_validity_years': validity
})
# Introduce some messy state names (but mapped in standardizer later)
messy_states_certs = certs_df['state'].copy()
messy_states_certs.iloc[0:50] = "Orissa"
messy_states_certs.iloc[51:100] = "delhi "
certs_df['state'] = messy_states_certs
certs_df.to_csv('data/raw/certifications.csv', index=False)

# 2. complaints.csv
num_complaints = 12000
complaint_states = np.random.choice(states, num_complaints)
complaint_categories = np.random.choice(["Electronic Items", "Auto Parts", "Foods", "Clothes", "Building Materials", "Chemical Products", "Medicines", "Home Goods", "Electricals", "Consumer Tech"], num_complaints)
complaint_dates = [datetime(2015, 1, 1) + timedelta(days=np.random.randint(0, 3650)) for _ in range(num_complaints)]
complaint_types = np.random.choice(["Defective", "Safety Hazard", "Poor Quality", "Counterfeit"], num_complaints)
res_statuses = np.random.choice(["Resolved", "Pending", "Dismissed"], num_complaints, p=[0.7, 0.2, 0.1])
res_days = [np.random.randint(5, 90) if status == "Resolved" else np.nan for status in res_statuses]

comp_df = pd.DataFrame({
    'state': complaint_states,
    'product_category': complaint_categories,
    'complaint_date': complaint_dates,
    'complaint_type': complaint_types,
    'resolution_status': res_statuses,
    'resolution_days': res_days
})
messy_states_comp = comp_df['state'].copy()
messy_states_comp.iloc[0:50] = " pondicherry"
comp_df['state'] = messy_states_comp
comp_df.to_csv('data/raw/complaints.csv', index=False)

# 3. industrial_output.csv
# Expanded year range: 2015 to 2025
years = list(range(2015, 2026))
months = list(range(1, 13))
iip_records = []
for state in states:
    for sector in sectors:
        for year in years:
            for month in months:
                base_iip = np.random.uniform(80, 150)
                if state in ["Maharashtra", "Gujarat", "Tamil Nadu", "Uttar Pradesh", "Karnataka"]:
                    base_iip += 20
                
                # Add sector-specific bias so all sectors don't average to ~115
                sector_bias = {
                    "Electronics": 30, "Automotive": 50, "Food & Beverage": -10, 
                    "Textiles": -20, "Construction Materials": 40, "Chemicals": 25, 
                    "Pharmaceuticals": 60, "Household Goods": -30, 
                    "Electrical Equipment": 15, "Consumer Electronics": 35
                }
                base_iip += sector_bias.get(sector, 0)
                
                iip_records.append({
                    'state': state,
                    'sector': sector,
                    'year': year,
                    'month': month,
                    'iip_index_value': base_iip + np.random.normal(0, 5)
                })

iip_df = pd.DataFrame(iip_records)
iip_df.to_csv('data/raw/industrial_output.csv', index=False)

print("Data generated successfully.")
