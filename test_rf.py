import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder
import os

# Load data directly to print metrics
certs_df = pd.read_csv('data/cleaned/certifications.csv')
comps_df = pd.read_csv('data/cleaned/complaints.csv')

df = certs_df.copy()
df['is_expired'] = (df['license_status'] == 'expired').astype(int)
max_year = df['year'].max()
df['license_age_years'] = max_year - df['year']
df['license_validity_years'] = df['license_validity_years'].fillna(df['license_validity_years'].median())

comp_agg = comps_df.groupby(['state', 'master_category']).size().reset_index(name='complaint_count')
df = df.merge(comp_agg, on=['state', 'master_category'], how='left')
df['complaint_count'] = df['complaint_count'].fillna(0)

le_state = LabelEncoder()
le_sector = LabelEncoder()
df['state_encoded'] = le_state.fit_transform(df['state'].astype(str))
df['sector_encoded'] = le_sector.fit_transform(df['master_category'].astype(str))

X = df[['state_encoded', 'sector_encoded', 'license_age_years', 'license_validity_years', 'complaint_count']]
y = df['is_expired']

print("--- Dataframe Shape ---")
print(X.shape)
print("\n--- Sample 5 Rows ---")
print(X.head())

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

rf = RandomForestClassifier(n_estimators=100, max_depth=8, class_weight='balanced', random_state=42)
rf.fit(X_train, y_train)

y_pred = rf.predict(X_test)
print("\n--- Model Evaluation ---")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("F1-Score:", f1_score(y_test, y_pred))
print("\n--- Class Balance ---")
print(y.value_counts(normalize=True))
