import os
import json
import requests

def download_geojson():
    """Downloads the India States GeoJSON for the choropleth map."""
    geojson_path = "data/india_states.geojson"
    if not os.path.exists(geojson_path):
        print("Downloading India GeoJSON...")
        # Using reliable post-2019 GeoJSON for accurate boundaries (J&K, Ladakh)
        url = "https://raw.githubusercontent.com/india-in-data/india-states-2019/master/india_states.geojson"
        response = requests.get(url)
        if response.status_code == 200:
            with open(geojson_path, 'w') as f:
                json.dump(response.json(), f)
            print("GeoJSON downloaded successfully.")
        else:
            print("Failed to download GeoJSON.")

def fetch_data_gov_api(resource_id: str, output_path: str):
    """
    Attempts to fetch data from data.gov.in API.
    Requires DATAGOV_API_KEY environment variable.
    """
    api_key = os.getenv("DATAGOV_API_KEY")
    if not api_key:
        print(f"Skipping API fetch for {resource_id}: No DATAGOV_API_KEY found.")
        return False
        
    url = f"https://api.data.gov.in/resource/{resource_id}?api-key={api_key}&format=csv&limit=5000"
    print(f"Fetching data from {url}...")
    try:
        response = requests.get(url)
        if response.status_code == 200:
            with open(output_path, 'wb') as f:
                f.write(response.content)
            print(f"Successfully downloaded {output_path}")
            return True
        else:
            print(f"API Error {response.status_code}: {response.text}")
            return False
    except Exception as e:
        print(f"Failed to fetch {resource_id}: {e}")
        return False

def run_data_pipeline():
    os.makedirs('data/raw', exist_ok=True)
    os.makedirs('data/cleaned', exist_ok=True)
    
    download_geojson()
    
    # Resource IDs for data.gov.in (example IDs, would need to be exact in production)
    resources = {
        'certifications.csv': 'msme_proxy_resource_id',
        'complaints.csv': 'nch_complaints_resource_id',
        'industrial_output.csv': 'asi_output_resource_id'
    }
    
    all_success = True
    for filename, res_id in resources.items():
        filepath = f"data/raw/{filename}"
        success = fetch_data_gov_api(res_id, filepath)
        if not success:
            all_success = False
            
    if not all_success:
        print("\n--- FALLBACK TRIGGERED ---")
        print("API key missing or endpoints unavailable. Generating synthetic data...")
        # Use subprocess for clean isolation
        import subprocess
        subprocess.run(["python", "generate_data.py"], check=True)
        
if __name__ == "__main__":
    run_data_pipeline()
