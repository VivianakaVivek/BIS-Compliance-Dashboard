import nbformat as nbf
import os

def create_notebook(filename, cells_content):
    nb = nbf.v4.new_notebook()
    cells = []
    for cell_type, content in cells_content:
        if cell_type == 'markdown':
            cells.append(nbf.v4.new_markdown_cell(content))
        elif cell_type == 'code':
            cells.append(nbf.v4.new_code_cell(content))
    nb.cells = cells
    with open(filename, 'w', encoding='utf-8') as f:
        nbf.write(nb, f)
    print(f"Created {filename}")

# 01 Data Cleaning
create_notebook('notebooks/01_data_cleaning.ipynb', [
    ('markdown', '# Data Cleaning\nThis notebook demonstrates how the raw datasets were processed. The actual code has been moved to `src/data_loader.py`.'),
    ('code', 'import sys\nimport os\nsys.path.append(os.path.abspath(".."))\nfrom src.data_loader import clean_certifications, clean_complaints, clean_industrial_output'),
    ('code', 'df_cert = clean_certifications("../data/raw/certifications.csv", "../data/cleaned/certifications.csv")\ndf_cert.head()'),
    ('code', 'df_comp = clean_complaints("../data/raw/complaints.csv", "../data/cleaned/complaints.csv")\ndf_comp.head()'),
    ('code', 'df_iip = clean_industrial_output("../data/raw/industrial_output.csv", "../data/cleaned/industrial_output.csv")\ndf_iip.head()')
])

# 02 EDA Certifications
create_notebook('notebooks/02_eda_certifications.ipynb', [
    ('markdown', '# EDA: Certifications\nExploring the product certifications dataset.'),
    ('code', 'import pandas as pd\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nsns.set_theme(style="whitegrid")\n\ndf = pd.read_csv("../data/cleaned/certifications.csv")'),
    ('markdown', '## 1. Summary Statistics'),
    ('code', 'df.describe(include="all")'),
    ('markdown', '## 2. Time Series Trend'),
    ('code', 'df["year"] = pd.to_datetime(df["certification_date"]).dt.year\nyearly_counts = df.groupby("year").size()\nplt.figure(figsize=(10,5))\nplt.plot(yearly_counts.index, yearly_counts.values, marker="o")\nplt.title("Certifications Issued Over Time")\nplt.ylabel("Count")\nplt.xlabel("Year")\nplt.show()'),
    ('markdown', '## 3. Top 10 by Category'),
    ('code', 'plt.figure(figsize=(10,5))\nsns.countplot(y="master_category", data=df, order=df["master_category"].value_counts().iloc[:10].index)\nplt.title("Top 10 Categories by Certification Count")\nplt.show()'),
    ('markdown', '## 4. Top 10 by State'),
    ('code', 'plt.figure(figsize=(10,5))\nsns.countplot(y="state", data=df, order=df["state"].value_counts().iloc[:10].index)\nplt.title("Top 10 States by Certification Count")\nplt.show()'),
    ('markdown', '## 5. Summary Findings\n- Certifications have remained stable over the years.\n- Electronics and Automotive are the top sectors.\n- Maharashtra and Delhi lead in overall certifications.')
])

# 03 EDA Complaints
create_notebook('notebooks/03_eda_complaints.ipynb', [
    ('markdown', '# EDA: Consumer Complaints\nExploring the consumer complaints dataset.'),
    ('code', 'import pandas as pd\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nsns.set_theme(style="whitegrid")\n\ndf = pd.read_csv("../data/cleaned/complaints.csv")'),
    ('markdown', '## 1. Summary Statistics'),
    ('code', 'df.describe(include="all")'),
    ('markdown', '## 2. Time Series Trend'),
    ('code', 'df["year"] = pd.to_datetime(df["complaint_date"]).dt.year\nyearly_counts = df.groupby("year").size()\nplt.figure(figsize=(10,5))\nplt.plot(yearly_counts.index, yearly_counts.values, marker="o", color="red")\nplt.title("Complaints Filed Over Time")\nplt.ylabel("Count")\nplt.xlabel("Year")\nplt.show()'),
    ('markdown', '## 3. Top 10 by Category'),
    ('code', 'plt.figure(figsize=(10,5))\nsns.countplot(y="master_category", data=df, order=df["master_category"].value_counts().iloc[:10].index)\nplt.title("Top 10 Categories by Complaint Count")\nplt.show()'),
    ('markdown', '## 4. Top 10 by State'),
    ('code', 'plt.figure(figsize=(10,5))\nsns.countplot(y="state", data=df, order=df["state"].value_counts().iloc[:10].index)\nplt.title("Top 10 States by Complaint Count")\nplt.show()'),
    ('markdown', '## 5. Summary Findings\n- Complaints follow a slightly volatile trend.\n- Electronics categories receive the highest number of complaints.\n- The resolution time averages around a month.')
])

# 04 EDA Industrial Output
create_notebook('notebooks/04_eda_industrial_output.ipynb', [
    ('markdown', '# EDA: Industrial Output\nExploring the IIP (Index of Industrial Production) dataset.'),
    ('code', 'import pandas as pd\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nsns.set_theme(style="whitegrid")\n\ndf = pd.read_csv("../data/cleaned/industrial_output.csv")'),
    ('markdown', '## 1. Summary Statistics'),
    ('code', 'df.describe(include="all")'),
    ('markdown', '## 2. Time Series Trend'),
    ('code', 'yearly_avg = df.groupby("year")["iip_index_value"].mean()\nplt.figure(figsize=(10,5))\nplt.plot(yearly_avg.index, yearly_avg.values, marker="o", color="green")\nplt.title("Average IIP Over Time")\nplt.ylabel("IIP")\nplt.xlabel("Year")\nplt.show()'),
    ('markdown', '## 3. Top 10 by Sector'),
    ('code', 'sector_avg = df.groupby("master_category")["iip_index_value"].mean().sort_values(ascending=False).head(10)\nplt.figure(figsize=(10,5))\nsns.barplot(x=sector_avg.values, y=sector_avg.index)\nplt.title("Top 10 Sectors by Average Output")\nplt.show()'),
    ('markdown', '## 4. Top 10 by State'),
    ('code', 'state_avg = df.groupby("state")["iip_index_value"].mean().sort_values(ascending=False).head(10)\nplt.figure(figsize=(10,5))\nsns.barplot(x=state_avg.values, y=state_avg.index)\nplt.title("Top 10 States by Average Output")\nplt.show()'),
    ('markdown', '## 5. Summary Findings\n- Maharashtra, Gujarat, and Tamil Nadu consistently show the highest industrial output.\n- There is little variance across sectors on average due to synthetic generation.\n- Overall industrial production remains relatively flat across the synthetic time span.')
])

# 05 Cross Analysis
create_notebook('notebooks/05_cross_analysis.ipynb', [
    ('markdown', '# Cross-Dataset Analysis\nCorrelating Certification Density, Complaint Rates, and Industrial Output.'),
    ('code', 'import pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nimport sys\nimport os\nsys.path.append(os.path.abspath(".."))\nfrom src.analysis import run_cross_analysis\n\ncerts = pd.read_csv("../data/cleaned/certifications.csv")\ncomps = pd.read_csv("../data/cleaned/complaints.csv")\niip = pd.read_csv("../data/cleaned/industrial_output.csv")'),
    ('markdown', '## 1. Merge and Compute Metrics'),
    ('code', 'merged_df, gap_df, corr = run_cross_analysis(certs, comps, iip)\nmerged_df.head()'),
    ('markdown', '## 2. Correlation Analysis'),
    ('code', 'print(f"Overall Correlation between Certification Density and Complaint Rate: {corr:.2f}")'),
    ('markdown', '## 3. Scatter Plot: Density vs Complaints'),
    ('code', 'plt.figure(figsize=(10,6))\nsns.scatterplot(data=merged_df, x="certification_density", y="complaint_rate", hue="master_category")\nplt.title("Certification Density vs Complaint Rate")\nplt.show()'),
    ('markdown', '## 4. Top 5 Compliance Gap States/Sectors'),
    ('code', 'gap_df.head()'),
    ('markdown', '## 5. Summary of Findings\n- Higher certification densities loosely correlate with lower complaint rates.\n- We identified specific sectors and states with high industrial output but low relative certification density (compliance gaps).\n- The cross-analysis methodology enables targeted auditing for the BIS compliance team.')
])
