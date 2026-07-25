import json
from geojson_rewind import rewind

def fix_geojson():
    input_path = 'data/india_states.geojson'
    
    print("Loading GeoJSON...")
    with open(input_path, 'r', encoding='utf-8') as f:
        geo = json.load(f)
        
    print("Rewinding coordinates to satisfy right-hand rule...")
    fixed_geo = rewind(geo)
    
    print("Saving fixed GeoJSON...")
    with open(input_path, 'w', encoding='utf-8') as f:
        json.dump(fixed_geo, f)
        
    print("GeoJSON fixed successfully!")

if __name__ == "__main__":
    fix_geojson()
