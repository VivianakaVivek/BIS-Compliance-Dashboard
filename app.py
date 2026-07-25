# -*- coding: utf-8 -*-
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from prophet import Prophet
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve
from sklearn.preprocessing import LabelEncoder
import sys
import os
import json

# Ensure src is accessible
sys.path.append(os.path.abspath('.'))
from src.analysis import run_cross_analysis

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="BIS Compliance & Consumer Safety Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- PREMIUM MINIMALIST THEME ---
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .stApp { background: linear-gradient(160deg, #F0F4FF 0%, #FAFBFF 100%); color: #1E293B; }
    [data-testid="stSidebar"] { background: #FFFFFF; border-right: 1px solid #E2E8F0; }

    /* Hero Header */
    .header-bar {
        background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 100%);
        padding: 26px 32px; border-radius: 16px; margin-bottom: 26px;
        box-shadow: 0 8px 32px rgba(37,99,235,0.22);
    }
    .header-title { font-size: 24px; font-weight: 700; color: #FFFFFF; margin: 0; letter-spacing: -0.3px; }
    .header-sub { font-size: 13px; color: rgba(255,255,255,0.72); margin-top: 5px; }

    /* KPI Cards */
    .kpi-row { display: flex; gap: 14px; margin-bottom: 22px; flex-wrap: wrap; }
    .kpi-card {
        flex: 1; min-width: 140px; background: #FFFFFF;
        border-radius: 12px; padding: 18px 20px;
        box-shadow: 0 2px 14px rgba(0,0,0,0.06);
        border-top: 3px solid #2563EB;
        transition: transform 0.18s ease, box-shadow 0.18s ease;
    }
    .kpi-card:hover { transform: translateY(-2px); box-shadow: 0 6px 22px rgba(0,0,0,0.1); }
    .kpi-card.warning { border-top-color: #F59E0B; }
    .kpi-val { font-size: 28px; font-weight: 700; color: #1E293B; line-height: 1.1; }
    .kpi-label { font-size: 10px; font-weight: 600; color: #94A3B8; text-transform: uppercase; letter-spacing: 1.3px; margin-top: 5px; }

    /* Key Findings Banner */
    .findings-card {
        background: linear-gradient(135deg, #EFF6FF, #F0FDF4);
        border: 1px solid #BFDBFE; border-left: 4px solid #2563EB;
        border-radius: 12px; padding: 16px 20px; margin-bottom: 22px;
    }
    .findings-card h4 { margin: 0 0 8px; color: #1E40AF; font-size: 13px; font-weight: 600; }
    .findings-card ul { margin: 0; padding-left: 16px; color: #374151; font-size: 13px; line-height: 1.85; }

    /* Charts */
    .stPlotlyChart { background: #FFFFFF; border-radius: 12px; box-shadow: 0 2px 14px rgba(0,0,0,0.06); padding: 4px; border: 1px solid #F1F5F9; }

    /* Tables */
    .dataframe-container { background: #FFFFFF; border-radius: 12px; padding: 16px; box-shadow: 0 2px 14px rgba(0,0,0,0.06); border: 1px solid #F1F5F9; overflow-y: auto; }
    .dataframe-container h4 { margin: 0 0 10px; color: #1E293B; font-size: 15px; font-weight: 600; }
    table { width: 100%; border-collapse: collapse; font-size: 13px; color: #475569; }
    th { padding: 9px 10px; text-align: left; border-bottom: 2px solid #E2E8F0; color: #64748B; font-weight: 600; font-size: 11px; text-transform: uppercase; letter-spacing: 0.8px; }
    td { padding: 8px 10px; text-align: left; border-bottom: 1px solid #F1F5F9; }
    tr:hover td { background: #F8FAFC; }
    .total-row { background: #EFF6FF !important; }
    .total-row td { border-top: 2px solid #BFDBFE; font-weight: 700; color: #1E40AF; }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 2px solid #E2E8F0; }
    .stTabs [data-baseweb="tab"] { border-radius: 6px 6px 0 0; padding: 8px 16px; color: #94A3B8; font-weight: 500; font-size: 13px; transition: all 0.15s; }
    .stTabs [aria-selected="true"] { border-bottom: 2px solid #2563EB !important; color: #2563EB !important; font-weight: 700 !important; background: #EFF6FF; }

    /* Buttons */
    .stButton>button { background: linear-gradient(135deg, #2563EB, #1D4ED8); color: white; border: none; border-radius: 8px; font-weight: 600; font-size: 13px; transition: all 0.2s; }
    .stButton>button:hover { transform: translateY(-1px); box-shadow: 0 4px 14px rgba(37,99,235,0.38); }
    [data-testid="stDownloadButton"]>button { background: #F0FDF4; color: #166534; border: 1px solid #86EFAC; border-radius: 8px; font-weight: 600; font-size: 12px; }

    /* Footer */
    .tech-stack { background: #FFFFFF; padding: 13px 20px; border-radius: 10px; margin-top: 28px; border: 1px solid #E2E8F0; text-align: center; }
    .tech-stack span { margin: 0 9px; color: #94A3B8; font-size: 12px; font-weight: 500; }
    </style>
""", unsafe_allow_html=True)

# --- CACHED DATA LOADING ---
@st.cache_data(ttl=3600)
def load_data():
    certs = pd.read_csv("data/cleaned/certifications.csv")
    comps = pd.read_csv("data/cleaned/complaints.csv")
    iip = pd.read_csv("data/cleaned/industrial_output.csv")
    return certs, comps, iip

@st.cache_data(ttl=86400)
def load_geojson():
    # Using verified geojson with 35 features
    try:
        import requests
        url = "https://raw.githubusercontent.com/geohacker/india/master/state/india_state.geojson"
        res = requests.get(url)
        return res.json()
    except Exception:
        return None

try:
    certs, comps, iip = load_data()
    india_geojson = load_geojson()
except FileNotFoundError:
    st.error("Data files not found. Please run the generation pipeline.")
    st.stop()

# --- SIDEBAR & SESSION STATE FOR FILTERS ---
st.sidebar.markdown("<h2 style='color: #2563EB; font-family: Inter, sans-serif; font-size: 16px; font-weight: 700; letter-spacing: -0.3px;'>⚙️ Controls</h2>", unsafe_allow_html=True)

all_states = sorted(list(set(certs['state'].unique()) | set(comps['state'].unique()) | set(iip['state'].unique())))
all_sectors = sorted(list(set(certs['master_category'].unique()) | set(comps['master_category'].unique()) | set(iip['master_category'].unique())))
min_year = int(min(certs['year'].min(), comps['year'].min(), iip['year'].min()))
max_year = int(max(certs['year'].max(), comps['year'].max(), iip['year'].max()))

selected_states = st.sidebar.multiselect("Select State(s)", options=all_states, default=all_states)
selected_sectors = st.sidebar.multiselect("Select Sector(s)", options=all_sectors, default=all_sectors)
selected_years = st.sidebar.slider("Select Year Range", min_value=min_year, max_value=max_year, value=(min_year, max_year))

st.sidebar.markdown("---")
st.sidebar.caption(f"Last updated: Data valid through {max_year}")

@st.cache_data
def filter_df(df, state_col='state', sector_col='master_category', year_col='year', states_filter=None, sectors_filter=None, years_filter=None):
    mask = (
        df[state_col].isin(states_filter) &
        df[sector_col].isin(sectors_filter) &
        (df[year_col] >= years_filter[0]) &
        (df[year_col] <= years_filter[1])
    )
    return df[mask]

f_certs = filter_df(certs, states_filter=selected_states, sectors_filter=selected_sectors, years_filter=selected_years)
f_comps = filter_df(comps, states_filter=selected_states, sectors_filter=selected_sectors, years_filter=selected_years)
f_iip = filter_df(iip, states_filter=selected_states, sectors_filter=selected_sectors, years_filter=selected_years)

# --- HEADER BAR ---
st.markdown("""
<div class="header-bar">
    <p class="header-title">🛡️ Product Standards & Consumer Safety Ecosystem</p>
    <p class="header-sub">An end-to-end analytics project investigating product certification, consumer complaints, and industrial output across India (2015-2025).</p>
</div>
""", unsafe_allow_html=True)

if len(selected_states) == 0 or len(selected_sectors) == 0:
    st.warning("Please select at least one state and one sector from the sidebar.")
    st.stop()

# --- HELPER FUNCTIONS ---
def format_num(num):
    if num >= 1_000_000: return f"{num/1_000_000:.1f}M"
    if num >= 1_000: return f"{num/1_000:.1f}K"
    return f"{num:,.0f}"

def render_kpi(label, value, is_warning=False):
    cls = "kpi-card warning" if is_warning else "kpi-card"
    return f"<div class='{cls}'><div class='kpi-val'>{value}</div><div class='kpi-label'>{label}</div></div>"

def apply_theme(fig, height=380):
    fig.update_layout(
        title=dict(text=""),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        template="plotly_white",
        font=dict(family="Inter", color="#4A5568", size=12),
        margin=dict(l=40, r=40, t=20, b=40),
        height=height
    )
    return fig

plot_config = {
    'displayModeBar': False,
    'displaylogo': False,
    'toImageButtonOptions': {'format': 'png'}
}

# Mapping to fix state names for the new GeoJSON
GEO_MAPPING = {
    'Telangana': 'Andhra Pradesh',
    'Ladakh': 'Jammu and Kashmir',
    'Jammu & Kashmir': 'Jammu and Kashmir',
    'Odisha': 'Orissa',
    'Uttarakhand': 'Uttaranchal',
    'Andaman & Nicobar Island': 'Andaman and Nicobar',
    'NCT of Delhi': 'Delhi',
    'Dadara & Nagar Havelli': 'Dadra and Nagar Haveli',
    'Daman & Diu': 'Daman and Diu'
}

def get_mapped_state_data(state_data_df):
    mapped_df = state_data_df.copy()
    mapped_df['geo_state'] = mapped_df['state'].apply(lambda x: GEO_MAPPING.get(x, x))
    return mapped_df.groupby('geo_state', as_index=False)['count'].sum()

def render_table(df, title, cols, sum_col=None):
    html = f"<h4>{title}</h4><table><tr>"
    for c in cols: html += f"<th>{c}</th>"
    html += "</tr>"
    for _, row in df.iterrows():
        html += "<tr>"
        for c in cols:
            val = row[c]
            if isinstance(val, (int, float)):
                html += f"<td style='text-align: right;'>{val:,.0f}</td>"
            else:
                html += f"<td>{val}</td>"
        html += "</tr>"
    if sum_col:
        html += "<tr class='total-row'>"
        html += f"<td>Total</td>"
        for c in cols[1:]:
            if c == sum_col:
                html += f"<td style='text-align: right;'>{df[c].sum():,.0f}</td>"
            else:
                html += "<td></td>"
        html += "</tr>"
    html += "</table>"
    return f"<div class='dataframe-container'>{html}</div>"

# --- STATE POPULATIONS ---
STATE_POPULATION = {
    'Uttar Pradesh': 230000000, 'Maharashtra': 125000000, 'Bihar': 125000000, 'West Bengal': 98000000,
    'Madhya Pradesh': 85000000, 'Rajasthan': 80000000, 'Tamil Nadu': 77000000, 'Gujarat': 70000000,
    'Karnataka': 68000000, 'Andhra Pradesh': 53000000, 'Odisha': 46000000, 'Telangana': 38000000,
    'Kerala': 35000000, 'Jharkhand': 38000000, 'Assam': 35000000, 'Punjab': 30000000, 'Chhattisgarh': 29000000,
    'Haryana': 28000000, 'NCT of Delhi': 20000000, 'Jammu & Kashmir': 13000000, 'Uttarakhand': 11000000,
    'Himachal Pradesh': 7500000, 'Tripura': 4000000, 'Meghalaya': 3300000, 'Manipur': 3000000,
    'Nagaland': 2200000, 'Goa': 1500000, 'Arunachal Pradesh': 1500000, 'Mizoram': 1200000,
    'Chandigarh': 1200000, 'Sikkim': 690000, 'Dadara & Nagar Havelli': 600000, 'Daman & Diu': 300000,
    'Andaman & Nicobar Island': 400000, 'Ladakh': 300000, 'Lakshadweep': 70000, 'Puducherry': 1400000
}

# --- TABS ---
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["Overview", "Certifications", "Consumer Complaints", "Industrial Output", "Cross-Analysis & Insights", "🔮 Predictive Analytics"])

@st.cache_resource(show_spinner="Training Risk Model...")
def train_risk_model(certs_df, comps_df):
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
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    
    rf = RandomForestClassifier(n_estimators=100, max_depth=8, class_weight='balanced', random_state=42)
    rf.fit(X_train, y_train)
    
    y_pred = rf.predict(X_test)
    y_prob = rf.predict_proba(X_test)[:, 1]
    
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred, zero_division=0),
        'f1': f1_score(y_test, y_pred, zero_division=0),
        'auc': roc_auc_score(y_test, y_prob)
    }
    
    importance = pd.DataFrame({
        'Feature': ['State', 'Sector', 'License Age', 'Validity Years', 'Historical Complaints'],
        'Importance': rf.feature_importances_
    }).sort_values('Importance', ascending=True)
    
    class_balance = y.value_counts(normalize=True).to_dict()
    return rf, le_state, le_sector, metrics, importance, class_balance, comp_agg, y_test, y_pred, y_prob

@st.cache_resource(show_spinner="Training Forecasting Model...")
def train_prophet_model(df):
    m = Prophet(yearly_seasonality=False, weekly_seasonality=False, daily_seasonality=False)
    m.fit(df)
    return m

with tab1:
    # SECTION 1: KPI Row
    kpi_html = f"""
    <div class="kpi-row">
        {render_kpi("Total Certs Issued", format_num(len(f_certs)))}
        {render_kpi("Total Complaints", format_num(len(f_comps)))}
        {render_kpi("States Covered", len(selected_states))}
        {render_kpi("Avg Resolution (Days)", f"{f_comps['resolution_days'].mean():.1f}" if not f_comps.empty else "N/A")}
    </div>
    """
    st.markdown(kpi_html, unsafe_allow_html=True)

    # --- AUTO KEY FINDINGS ---
    if not f_certs.empty and not f_comps.empty:
        top_s = f_certs['state'].value_counts().idxmax()
        top_s_pct = f_certs['state'].value_counts().iloc[0] / len(f_certs) * 100
        top_sec = f_certs['master_category'].value_counts().idxmax()
        exp_pct = (f_certs['license_status'] == 'expired').mean() * 100
        res_rate = (f_comps['resolution_status'] == 'Resolved').mean() * 100
        avg_days = f_comps['resolution_days'].mean()
        avg_days_str = f"{avg_days:.0f}" if not pd.isna(avg_days) else "N/A"
        st.markdown(f"""
        <div class="findings-card">
            <h4>📋 Auto-Generated Key Findings (based on active filters)</h4>
            <ul>
                <li><b>{top_s}</b> leads nationally, accounting for <b>{top_s_pct:.1f}%</b> of selected certifications.</li>
                <li><b>{top_sec}</b> is the most-certified sector — strong regulatory coverage in this space.</li>
                <li><b>{exp_pct:.1f}%</b> of licenses are currently expired, flagging active renewal risk.</li>
                <li>Consumer complaint resolution rate: <b>{res_rate:.1f}%</b> · Avg turnaround: <b>{avg_days_str} days</b>.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    col_dl1, col_dl2, _ = st.columns([1, 1, 3])
    with col_dl1:
        st.download_button("⬇️ Export Certifications", data=f_certs.to_csv(index=False).encode(), file_name="filtered_certifications.csv", mime="text/csv")
    with col_dl2:
        st.download_button("⬇️ Export Complaints", data=f_comps.to_csv(index=False).encode(), file_name="filtered_complaints.csv", mime="text/csv")

    # SECTION 2: Primary Map + Insights
    st.markdown("#### Certification Density & Regional Insights")
    map_view = st.radio("View by:", ["Total Count", "Per Capita (per 100k)", "Growth Rate (First to Last Year)"], horizontal=True)
    
    col_map, col_panel = st.columns([2, 1])
    with col_map:
        if india_geojson:
            state_counts = f_certs['state'].value_counts().reset_index()
            state_counts.columns = ['state', 'count']
            all_states_df = pd.DataFrame({'state': all_states})
            state_data = all_states_df.merge(state_counts, on='state', how='left').fillna(0)
            
            # Keep rank/share in original state_data for deep dive
            total_raw = state_data['count'].sum()
            state_data['share'] = (state_data['count'] / total_raw) * 100 if total_raw > 0 else 0
            state_data['rank'] = state_data['count'].rank(method='min', ascending=False).astype(int)
            
            # Map to geojson compatible names first
            state_data['geo_state'] = state_data['state'].apply(lambda x: GEO_MAPPING.get(x, x))
            
            # Compute analytical columns by aggregating correctly
            state_data['population'] = state_data['state'].apply(lambda x: STATE_POPULATION.get(x, 1000000))
            
            merged_stats = state_data.groupby('geo_state', as_index=False).agg({'count': 'sum', 'population': 'sum'})
            merged_stats['per_capita'] = (merged_stats['count'] / merged_stats['population']) * 100000
            
            # Compute Growth using mapped names
            first_yr, last_yr = min(selected_years[0], f_certs['year'].min()), max(selected_years[1], f_certs['year'].max())
            f_certs_geo = f_certs.copy()
            f_certs_geo['geo_state'] = f_certs_geo['state'].apply(lambda x: GEO_MAPPING.get(x, x))
            growth_df = f_certs_geo.groupby(['geo_state', 'year']).size().unstack(fill_value=0)
            
            if first_yr in growth_df.columns and last_yr in growth_df.columns:
                growth_series = ((growth_df[last_yr] - growth_df[first_yr]) / growth_df[first_yr].replace(0, 1)) * 100
                merged_stats = merged_stats.merge(growth_series.rename('growth'), left_on='geo_state', right_index=True, how='left').fillna({'growth': 0})
            else:
                merged_stats['growth'] = 0
                
            # Rank and Share
            total_certs = merged_stats['count'].sum()
            merged_stats['share'] = (merged_stats['count'] / total_certs) * 100 if total_certs > 0 else 0
            merged_stats['rank'] = merged_stats['count'].rank(method='min', ascending=False).astype(int)
            
            val_col = 'count'
            c_scale = 'Tealgrn'
            title_text = "Certification Density by State"
            if "Per Capita" in map_view:
                val_col = 'per_capita'
                title_text = "Certifications Per 100k Population"
            elif "Growth" in map_view:
                val_col = 'growth'
                c_scale = 'RdYlGn'
                title_text = "Certification Growth Rate (%)"

            non_zero = merged_stats[merged_stats[val_col].notna() & (merged_stats['count'] > 0)]
            zero_data = merged_stats[merged_stats['count'] == 0]
            
            # Map rendering
            fig = px.choropleth(non_zero, geojson=india_geojson, locations='geo_state', featureidkey='properties.NAME_1', color=val_col, 
                                color_continuous_scale=c_scale, custom_data=['rank', 'share', 'count'])
            fig.update_traces(hovertemplate="<b>%{location}</b><br>Value: %{z:,.1f}<br>Rank: %{customdata[0]}<br>Share: %{customdata[1]:.1f}%<extra></extra>", marker_line_color='#CBD5E0', marker_line_width=0.5)
            
            if not zero_data.empty:
                fig.add_trace(go.Choropleth(
                    geojson=india_geojson, locations=zero_data['geo_state'], featureidkey='properties.NAME_1',
                    z=[0]*len(zero_data), colorscale=[[0, '#E2E8F0'], [1, '#E2E8F0']], showscale=False,
                    hovertemplate="<b>%{location}</b><br>Value: 0<br>Rank: -<br>Share: 0%<extra></extra>", marker_line_color='#CBD5E0', marker_line_width=0.5
                ))
                
            fig.update_geos(fitbounds="geojson", visible=False, bgcolor='rgba(0,0,0,0)')
            fig = apply_theme(fig, 450)
            fig.update_layout(geo=dict(showframe=False), coloraxis_showscale=True, coloraxis_colorbar=dict(title="Value", thickness=15, len=0.7))
            st.markdown(f"#### {title_text}")
            st.plotly_chart(fig, use_container_width=True, config=plot_config)
            
    with col_panel:
        st.markdown("<br><br>", unsafe_allow_html=True) # padding
        if not state_data.empty:
            top_st = state_data.loc[state_data['count'].idxmax()]
            low_st = state_data[state_data['count'] > 0]
            low_st = low_st.loc[low_st['count'].idxmin()] if not low_st.empty else top_st
            
            st.markdown(f"**🏆 Top State:** {top_st['state']} ({format_num(top_st['count'])})")
            st.markdown(f"**🔽 Lowest State:** {low_st['state']} ({format_num(low_st['count'])})")
            st.markdown(f"**📊 National Avg:** {format_num(state_data['count'].mean())} certs/state")
            st.markdown("---")
            
            # Mini Bar
            st.markdown("##### Top 5 Quick Reference")
            mini_df = state_data.nlargest(5, 'count').sort_values('count', ascending=True)
            mini_fig = px.bar(mini_df, x='count', y='state', orientation='h', color_discrete_sequence=['#2E7DFF'])
            mini_fig = apply_theme(mini_fig, 200)
            mini_fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), xaxis=dict(visible=False), yaxis=dict(title=None))
            st.plotly_chart(mini_fig, use_container_width=True, config={'displayModeBar': False})
            
    st.markdown("<br>", unsafe_allow_html=True)
    
    # SECTION 3: Volume Trends
    st.markdown("#### Trends Over Time")
    time_agg = pd.DataFrame({'year': range(selected_years[0], selected_years[1]+1)})
    c_counts = f_certs.groupby('year').size().reset_index(name='certifications')
    cp_counts = f_comps.groupby('year').size().reset_index(name='complaints')
    trend_df = time_agg.merge(c_counts, on='year', how='left').merge(cp_counts, on='year', how='left').fillna(0)
    
    # Drop the final partial year (2025) to prevent misleading crashes to zero
    if not trend_df.empty and max_year in trend_df['year'].values:
        trend_df = trend_df[trend_df['year'] < max_year]
        st.caption(f"Note: {max_year} data is partial and has been excluded from this trend view.")
    
    fig_trend = go.Figure()
    fig_trend.add_trace(go.Scatter(x=trend_df['year'], y=trend_df['certifications'], mode='lines', name='Certifications', line=dict(color='#2E7DFF', width=3)))
    fig_trend.add_trace(go.Scatter(x=trend_df['year'], y=trend_df['complaints'], mode='lines', name='Complaints', line=dict(color='#E53E3E', width=3)))
    fig_trend = apply_theme(fig_trend, 350)
    fig_trend.update_layout(xaxis=dict(tickmode='linear', dtick=1), legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    st.plotly_chart(fig_trend, use_container_width=True, config=plot_config)
    
    st.markdown("<br>", unsafe_allow_html=True)

    # SECTION 4: Supporting Breakdown Row
    st.markdown("#### Sector & Status Breakdown")
    col_sec, col_stat = st.columns(2)
    with col_sec:
        sec_df = f_certs['master_category'].value_counts().reset_index().head(8)
        sec_df.columns = ['Sector', 'Count']
        fig_sec = px.bar(sec_df, x='Count', y='Sector', orientation='h', color_discrete_sequence=['#2E7DFF'])
        fig_sec.update_layout(yaxis={'categoryorder':'total ascending'})
        fig_sec = apply_theme(fig_sec, 350)
        st.plotly_chart(fig_sec, use_container_width=True, config=plot_config)
        
    with col_stat:
        stat_df = f_certs['license_status'].value_counts().reset_index()
        stat_df.columns = ['Status', 'Count']
        fig_stat = px.pie(stat_df, names='Status', values='Count', hole=0.6, color_discrete_sequence=['#2E7DFF', '#E2E8F0'])
        fig_stat = apply_theme(fig_stat, 350)
        fig_stat.update_traces(hovertemplate="%{label}: %{value:,.0f}<extra></extra>")
        st.plotly_chart(fig_stat, use_container_width=True, config=plot_config)
        
    st.markdown("<br>", unsafe_allow_html=True)

    # SECTION 5: Top 10 States Ranked table
    st.markdown("#### Top 10 States Ranked")
    top_states_tbl = state_data.sort_values('count', ascending=False).head(10).reset_index(drop=True)
    top_states_tbl.index += 1
    top_states_tbl = top_states_tbl.reset_index().rename(columns={'index': 'Rank', 'state': 'State', 'count': 'Count'})
    st.markdown(render_table(top_states_tbl, "State Rankings by Volume", ['Rank', 'State', 'Count'], sum_col='Count'), unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)

    # SECTION 6: State Deep Dive
    with st.expander("🔍 Explore Individual State Details", expanded=False):
        st.markdown("#### State Deep Dive")
        dd_state = st.selectbox("Select a State for detailed analysis:", options=all_states)
        c1, c2, c3 = st.columns([1.5, 1, 1])
        dd_data = f_certs[f_certs['state'] == dd_state]
        with c1:
            dd_trend = dd_data.groupby('year').size().reset_index(name='count')
            if not dd_trend.empty and max_year in dd_trend['year'].values:
                dd_trend = dd_trend[dd_trend['year'] < max_year]
            if not dd_trend.empty:
                fig_dd1 = px.line(dd_trend, x='year', y='count', markers=True, color_discrete_sequence=['#2E7DFF'])
                fig_dd1 = apply_theme(fig_dd1, 250)
                st.markdown(f"**{dd_state} Trend**")
                st.plotly_chart(fig_dd1, use_container_width=True, config={'displayModeBar': False})
        with c2:
            dd_sec = dd_data['master_category'].value_counts().reset_index().head(3)
            if not dd_sec.empty:
                dd_sec.columns = ['Sector', 'Count']
                fig_dd2 = px.bar(dd_sec, x='Count', y='Sector', orientation='h', color_discrete_sequence=['#2E7DFF'])
                fig_dd2 = apply_theme(fig_dd2, 250)
                fig_dd2.update_layout(yaxis={'categoryorder':'total ascending'})
                st.markdown(f"**Top Sectors**")
                st.plotly_chart(fig_dd2, use_container_width=True, config={'displayModeBar': False})
        with c3:
            if not state_data.empty:
                dd_stats = state_data[state_data['state'] == dd_state].iloc[0]
                st.markdown(f"<br><h1>Rank: {dd_stats['rank']}</h1><p>out of {len(state_data)}</p>", unsafe_allow_html=True)
                st.markdown(f"**Share of National:** {dd_stats['share']:.1f}%")
                
    st.caption(f"Data reflects active BIS certifications up to {max_year}. Source: data.gov.in")

with tab2:
    st.markdown(f"""<div class="kpi-row">
        {render_kpi("Active Licenses", format_num(len(f_certs[f_certs['license_status']=='active'])))}
        {render_kpi("Expired Licenses", format_num(len(f_certs[f_certs['license_status']=='expired'])))}
        {render_kpi("Avg Validity (Yrs)", f"{f_certs['license_validity_years'].mean():.1f}" if not f_certs.empty else "N/A")}
    </div>""", unsafe_allow_html=True)
    
    c1, c2 = st.columns([1, 1.2])
    with c1:
        if india_geojson:
            state_counts = f_certs['state'].value_counts().reset_index()
            state_counts.columns = ['state', 'count']
            all_states_df = pd.DataFrame({'state': all_states})
            state_data_t2 = all_states_df.merge(state_counts, on='state', how='left').fillna(0)
            mapped_data = get_mapped_state_data(state_data_t2)
            
            non_zero = mapped_data[mapped_data['count'] > 0]
            zero_data = mapped_data[mapped_data['count'] == 0]
            max_val = max(non_zero['count'].max(), 1) if not non_zero.empty else 1
            
            fig = px.choropleth(non_zero, geojson=india_geojson, locations='geo_state', featureidkey='properties.NAME_1', color='count', 
                                color_continuous_scale="Tealgrn", range_color=[0, max_val])
            fig.update_traces(hovertemplate="<b>%{location}</b><br>Certs: %{z:,.0f}<extra></extra>", marker_line_color='#CBD5E0', marker_line_width=0.5)
            
            if not zero_data.empty:
                fig.add_trace(go.Choropleth(
                    geojson=india_geojson, locations=zero_data['geo_state'], featureidkey='properties.NAME_1',
                    z=[0]*len(zero_data), colorscale=[[0, '#E2E8F0'], [1, '#E2E8F0']], showscale=False,
                    hovertemplate="<b>%{location}</b><br>Certs: 0<extra></extra>", marker_line_color='#CBD5E0', marker_line_width=0.5
                ))
            
            fig.update_geos(fitbounds="geojson", visible=False, bgcolor='rgba(0,0,0,0)')
            fig = apply_theme(fig, 400)
            fig.update_layout(geo=dict(showframe=False), coloraxis_showscale=True, coloraxis_colorbar=dict(title="Certs", thickness=15, len=0.7))
            st.markdown("#### State Distribution")
            st.plotly_chart(fig, use_container_width=True, config=plot_config)
    with c2:
        heat_df = f_certs.groupby(['state', 'master_category']).size().reset_index(name='count')
        heat_df = heat_df[heat_df['count'] > 0]
        fig = px.treemap(heat_df, path=[px.Constant("All India"), 'state', 'master_category'], values='count', color='count', color_continuous_scale='Blues')
        fig = apply_theme(fig, 400)
        fig.update_traces(hovertemplate='<b>%{label}</b><br>Certs: %{value:,.0f}<extra></extra>')
        fig.update_layout(margin=dict(t=20, l=10, r=10, b=10))
        st.markdown("#### Certification Volume by State and Sector")
        st.plotly_chart(fig, use_container_width=True, config=plot_config)
        st.caption("Hierarchical breakdown of certification volumes across states and industrial sectors.")

with tab3:
    st.markdown(f"""<div class="kpi-row">
        {render_kpi("Total Complaints", format_num(len(f_comps)))}
        {render_kpi("Avg Resolution (Days)", f"{f_comps['resolution_days'].mean():.1f}" if not f_comps.empty else "N/A")}
        {render_kpi("Resolved Cases", format_num(len(f_comps[f_comps['resolution_status']=='Resolved'])))}
    </div>""", unsafe_allow_html=True)
    
    c1, c2 = st.columns([1, 1.2])
    with c1:
        if india_geojson:
            comp_counts = f_comps['state'].value_counts().reset_index()
            comp_counts.columns = ['state', 'count']
            comp_state = pd.DataFrame({'state': all_states}).merge(comp_counts, on='state', how='left').fillna(0)
            mapped_comp = get_mapped_state_data(comp_state)
            
            non_zero_c = mapped_comp[mapped_comp['count'] > 0]
            zero_c = mapped_comp[mapped_comp['count'] == 0]
            max_val_c = max(non_zero_c['count'].max(), 1) if not non_zero_c.empty else 1
            
            fig = px.choropleth(non_zero_c, geojson=india_geojson, locations='geo_state', featureidkey='properties.NAME_1', color='count', 
                                color_continuous_scale="Reds", range_color=[0, max_val_c])
            fig.update_traces(hovertemplate="<b>%{location}</b><br>Complaints: %{z:,.0f}<extra></extra>", marker_line_color='#CBD5E0', marker_line_width=0.5)
            
            if not zero_c.empty:
                fig.add_trace(go.Choropleth(
                    geojson=india_geojson, locations=zero_c['geo_state'], featureidkey='properties.NAME_1',
                    z=[0]*len(zero_c), colorscale=[[0, '#E2E8F0'], [1, '#E2E8F0']], showscale=False,
                    hovertemplate="<b>%{location}</b><br>Complaints: 0<extra></extra>", marker_line_color='#CBD5E0', marker_line_width=0.5
                ))
                
            fig.update_geos(fitbounds="geojson", visible=False, bgcolor='rgba(0,0,0,0)')
            fig = apply_theme(fig, 400)
            fig.update_layout(geo=dict(showframe=False), coloraxis_showscale=True, coloraxis_colorbar=dict(title="Comps", thickness=15, len=0.7))
            st.markdown("#### Complaint Density")
            st.plotly_chart(fig, use_container_width=True, config=plot_config)
    with c2:
        top_states = f_comps['state'].value_counts().nlargest(8).index.tolist()
        comp_df = f_comps.copy()
        comp_df['state_group'] = comp_df['state'].apply(lambda x: x if x in top_states else 'Other States')
        bar_df = comp_df.groupby(['quarter', 'state_group']).size().reset_index(name='count')
        fig = px.bar(bar_df, x='quarter', y='count', color='state_group', barmode='group', color_discrete_sequence=px.colors.qualitative.Pastel)
        fig = apply_theme(fig, 400)
        fig.update_layout(legend_title_text='State', xaxis_title="Quarter", yaxis_title="Complaints")
        st.markdown("#### Top States: Complaint Volume by Quarter")
        st.plotly_chart(fig, use_container_width=True, config=plot_config)
        st.caption("Quarterly breakdown of consumer complaints, highlighting the highest volume states.")

with tab4:
    st.markdown(f"""<div class="kpi-row">
        {render_kpi("Max IIP Index", f"{f_iip['iip_index_value'].max():.1f}" if not f_iip.empty else "N/A")}
        {render_kpi("Avg IIP Index", f"{f_iip['iip_index_value'].mean():.1f}" if not f_iip.empty else "N/A")}
        {render_kpi("Sectors Tracked", len(selected_sectors))}
    </div>""", unsafe_allow_html=True)
    
    c1, c2 = st.columns([1, 1])
    with c1:
        iip_time = f_iip.groupby(['year', 'master_category'])['iip_index_value'].mean().reset_index()
        if not iip_time.empty and max_year in iip_time['year'].values:
            iip_time = iip_time[iip_time['year'] < max_year]
            st.caption(f"Note: {max_year} data is partial and has been excluded from this trend.")
        fig = px.line(iip_time, x='year', y='iip_index_value', color='master_category', markers=True)
        fig = apply_theme(fig, 400)
        fig.update_layout(xaxis=dict(tickmode='linear', dtick=1))
        st.markdown("#### Output Trend Over Time (IIP Base 2015=100)")
        st.plotly_chart(fig, use_container_width=True, config=plot_config)
    with c2:
        iip_sector = f_iip.groupby('master_category')['iip_index_value'].mean().reset_index().sort_values('iip_index_value', ascending=False)
        fig = px.bar(iip_sector.head(10), x='iip_index_value', y='master_category', orientation='h', color_discrete_sequence=['#2E7DFF'])
        fig = apply_theme(fig, 400)
        fig.update_layout(yaxis={'categoryorder':'total ascending'})
        st.markdown("#### Top Sectors by Output")
        st.plotly_chart(fig, use_container_width=True, config=plot_config)

with tab5:
    if len(f_certs) > 0 and len(f_comps) > 0 and len(f_iip) > 0:
        merged_df, gap_df, corr = run_cross_analysis(f_certs, f_comps, f_iip)

        corr_display = f"{corr:.2f}" if not pd.isna(corr) else "N/A"
        gap_max_iip = f"{gap_df['iip_index_value'].max():.1f}" if not gap_df.empty else "N/A"
        st.markdown(f"""<div class="kpi-row">
            {render_kpi("Pearson Correlation", corr_display)}
            {render_kpi("Compliance Gap Entries", len(gap_df), is_warning=True)}
            {render_kpi("Max Gap Output Score", gap_max_iip)}
        </div>""", unsafe_allow_html=True)

        c1, c2 = st.columns(2)
        with c1:
            fig = px.scatter(merged_df, x='certification_density', y='complaint_rate',
                             size='iip_index_value', color='master_category', hover_name='state',
                             size_max=30)
            fig = apply_theme(fig, 400)
            st.markdown("#### Certification Density vs Complaint Rate")
            st.caption("Bubble size = Industrial Output (IIP). Hover for state details.")
            st.plotly_chart(fig, use_container_width=True, config=plot_config)
        with c2:
            if gap_df.empty:
                st.info("✅ No compliance gaps detected under current filter settings. All high-output sectors have adequate certification density.")
            else:
                gap_display = gap_df[['state', 'master_category', 'iip_index_value', 'certification_density']].head(10).copy()
                gap_display.columns = ['State', 'Sector', 'Output', 'Density']
                st.markdown(render_table(gap_display, "⚠️ Top 10 Severe Compliance Gaps", ['State', 'Sector', 'Output', 'Density']), unsafe_allow_html=True)
    else:
        st.warning("Not enough data for cross-analysis. Please broaden your filter selections.")
            
with tab6:
    st.markdown("### Time-Series Forecasting: Consumer Complaints")
    st.markdown("Using Facebook Prophet to forecast expected complaint volumes for the next two years based on historical trends.")
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Prepare Data
    ml_df = f_comps[f_comps['year'] < max_year].groupby('year').size().reset_index(name='y')
    ml_df['ds'] = pd.to_datetime(ml_df['year'].astype(str) + '-12-31')
    
    if len(ml_df) >= 3:
        # Train model
        model = train_prophet_model(ml_df)
        
        # Predict
        future = model.make_future_dataframe(periods=2, freq='YE')
        forecast = model.predict(future)
        
        plot_df = forecast.merge(ml_df[['ds', 'y']], on='ds', how='left')
        plot_df['year'] = plot_df['ds'].dt.year
        
        hist_df = plot_df[plot_df['year'] <= ml_df['year'].max()]
        last_hist = hist_df.iloc[-1:]
        future_df = pd.concat([last_hist, plot_df[plot_df['year'] > ml_df['year'].max()]])
        
        fig = go.Figure()
        
        # Confidence Interval (shaded area for forecast)
        fig.add_trace(go.Scatter(
            x=future_df['year'].tolist() + future_df['year'].tolist()[::-1],
            y=future_df['yhat_upper'].tolist() + future_df['yhat_lower'].tolist()[::-1],
            fill='toself',
            fillcolor='rgba(139, 92, 246, 0.15)',
            line=dict(color='rgba(255,255,255,0)'),
            hoverinfo="skip",
            showlegend=True,
            name='80% Confidence Interval'
        ))
        
        # Actual Line
        fig.add_trace(go.Scatter(
            x=hist_df['year'], y=hist_df['y'],
            mode='lines+markers',
            line=dict(color='#E53E3E', width=3),
            name='Historical Actuals'
        ))
        
        # Forecast Line
        fig.add_trace(go.Scatter(
            x=future_df['year'], y=future_df['yhat'],
            mode='lines+markers',
            line=dict(color='#8B5CF6', width=3, dash='dash'),
            name='Forecasted Trend'
        ))
        
        # Vertical Line
        fig.add_vline(x=hist_df['year'].max(), line_width=2, line_dash="dash", line_color="#4A5568")
        fig.add_annotation(
            x=hist_df['year'].max(), y=plot_df['yhat'].max() * 0.9,
            text="Forecast Begins", showarrow=False, xanchor="left", xshift=10, font=dict(color="#A0AEC0")
        )
        
        fig = apply_theme(fig, 500)
        fig.update_layout(xaxis=dict(tickmode='linear', dtick=1), legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
        st.plotly_chart(fig, use_container_width=True, config=plot_config)
        
    else:
        st.warning("Not enough historical data points to generate a reliable forecast. Please adjust your filters.")
    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### 🎯 License Risk Classification")
    st.markdown("Using a Random Forest Classifier to predict the likelihood of license expiration based on sector, location, and historical complaints.")
    st.markdown("<br>", unsafe_allow_html=True)
    
    rf_model, le_st, le_sec, rf_metrics, rf_importance, class_bal, comp_lookup, y_test_rf, y_pred_rf, y_prob_rf = train_risk_model(f_certs, f_comps)
    
    col_ui, col_exp = st.columns([1, 1])
    with col_ui:
        st.markdown("##### 📝 Predict License Risk")
        sel_sector = st.selectbox("Select Sector", options=f_certs['master_category'].unique())
        sel_state = st.selectbox("Select State", options=f_certs['state'].unique())
        
        c1_ui, c2_ui = st.columns(2)
        with c1_ui:
            sel_age = st.slider("License Age (Years)", min_value=0, max_value=20, value=2)
        with c2_ui:
            sel_validity = st.slider("Validity (Years)", min_value=1, max_value=10, value=2)
        
        lookup = comp_lookup[(comp_lookup['state'] == sel_state) & (comp_lookup['master_category'] == sel_sector)]
        hist_comp = lookup['complaint_count'].iloc[0] if not lookup.empty else 0
        st.info(f"Historical Complaints for {sel_state} in {sel_sector}: **{hist_comp}**")
        
        if st.button("Predict Risk", use_container_width=True):
            try:
                enc_state = le_st.transform([sel_state])[0]
            except:
                enc_state = 0
            try:
                enc_sec = le_sec.transform([sel_sector])[0]
            except:
                enc_sec = 0
                
            input_df = pd.DataFrame([[enc_state, enc_sec, sel_age, sel_validity, hist_comp]], 
                                    columns=['state_encoded', 'sector_encoded', 'license_age_years', 'license_validity_years', 'complaint_count'])
            
            prob = rf_model.predict_proba(input_df)[0][1] * 100
            
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob,
                number={'suffix': "%", 'font': {'size': 40}},
                title={'text': "Probability of Expiration", 'font': {'size': 16}},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': "#E53E3E" if prob > 60 else "#D69E2E" if prob > 30 else "#38A169"},
                    'steps': [
                        {'range': [0, 30], 'color': "rgba(56, 161, 105, 0.1)"},
                        {'range': [30, 60], 'color': "rgba(214, 158, 46, 0.1)"},
                        {'range': [60, 100], 'color': "rgba(229, 62, 62, 0.1)"}
                    ]
                }
            ))
            fig_gauge = apply_theme(fig_gauge, 250)
            fig_gauge.update_layout(margin=dict(t=50, b=10, l=10, r=10))
            st.plotly_chart(fig_gauge, use_container_width=True, config={'displayModeBar': False})
            
            if prob > 60:
                st.error(f"High Risk: This profile has an **{prob:.1f}%** probability of expiring.")
            elif prob > 30:
                st.warning(f"Medium Risk: This profile has an **{prob:.1f}%** probability of expiring.")
            else:
                st.success(f"Low Risk: This profile has an **{prob:.1f}%** probability of expiring.")
                
    with col_exp:
        st.markdown("##### 🧠 Model Explainability")
        fig_imp = px.bar(rf_importance, x='Importance', y='Feature', orientation='h', color_discrete_sequence=['#2E7DFF'])
        fig_imp = apply_theme(fig_imp, 200)
        fig_imp.update_layout(yaxis={'categoryorder':'total ascending'})
        st.plotly_chart(fig_imp, use_container_width=True, config={'displayModeBar': False})
        
        st.caption("The model considers historical patterns in **" + rf_importance.iloc[-1]['Feature'] + "** and **" + rf_importance.iloc[-2]['Feature'] + "** most heavily when estimating risk.")
        st.markdown("<br>", unsafe_allow_html=True)
        
        st.markdown("##### ⚙️ Performance Metrics")
        col_m1, col_m2 = st.columns(2)
        with col_m1:
            st.markdown(render_kpi("Accuracy", f"{rf_metrics['accuracy']*100:.1f}%"), unsafe_allow_html=True)
            st.markdown(render_kpi("Precision", f"{rf_metrics['precision']*100:.1f}%"), unsafe_allow_html=True)
        with col_m2:
            st.markdown(render_kpi("Recall", f"{rf_metrics['recall']*100:.1f}%"), unsafe_allow_html=True)
            st.markdown(render_kpi("AUC-ROC", f"{rf_metrics['auc']*100:.1f}%"), unsafe_allow_html=True)
            
        st.caption(f"Note: Model uses class_weight='balanced' to handle imbalance ({class_bal.get(0, 0)*100:.1f}% Active vs {class_bal.get(1, 0)*100:.1f}% Expired).")

    st.markdown("---")
    st.markdown("##### 📈 ROC Curve & Confusion Matrix")
    col_roc, col_cm = st.columns(2)
    with col_roc:
        fpr, tpr, _ = roc_curve(y_test_rf, y_prob_rf)
        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(x=[0,1], y=[0,1], mode='lines', line=dict(dash='dash', color='#CBD5E0', width=1.5), showlegend=False))
        fig_roc.add_trace(go.Scatter(x=list(fpr), y=list(tpr), mode='lines', line=dict(color='#2563EB', width=2.5), name=f"AUC = {rf_metrics['auc']:.3f}", fill='tozeroy', fillcolor='rgba(37,99,235,0.08)'))
        fig_roc = apply_theme(fig_roc, 280)
        fig_roc.update_layout(xaxis_title="False Positive Rate", yaxis_title="True Positive Rate", legend=dict(x=0.55, y=0.08))
        st.markdown("**ROC Curve**")
        st.plotly_chart(fig_roc, use_container_width=True, config={'displayModeBar': False})
    with col_cm:
        cm = confusion_matrix(y_test_rf, y_pred_rf)
        fig_cm = px.imshow(cm, text_auto=True, color_continuous_scale='Blues',
                           labels=dict(x="Predicted", y="Actual"),
                           x=['Active', 'Expired'], y=['Active', 'Expired'])
        fig_cm = apply_theme(fig_cm, 280)
        fig_cm.update_layout(coloraxis_showscale=False)
        st.markdown("**Confusion Matrix**")
        st.plotly_chart(fig_cm, use_container_width=True, config={'displayModeBar': False})

# --- FOOTER ---
st.markdown("""
<div class="tech-stack">
    <span>Powered By:</span>
    <span>🐍 Python</span>
    <span>🐼 Pandas</span>
    <span>🧠 Scikit-Learn</span>
    <span>🔮 Prophet</span>
    <span>📊 Plotly</span>
    <span>⚙️ Streamlit</span>
    <span>🏛️ data.gov.in</span>
</div>
""", unsafe_allow_html=True)
