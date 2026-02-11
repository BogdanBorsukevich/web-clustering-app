import pandas as pd
import numpy as np


def haversine_distance(lat1, lon1, lat2, lon2):
    R = 6371
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)

    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    return R * c


def load_table(filepath):
    if filepath.endswith('.csv'):
        df = pd.read_csv(filepath)
    elif filepath.endswith(('.xls', '.xlsx')):
        df = pd.read_excel(filepath)
    else:
        raise ValueError("Unsupported file format")

    df.columns = [c.lower() for c in df.columns]

    lat_col = next((c for c in df.columns if c in ['lat', 'latitude']), None)
    lon_col = next((c for c in df.columns if c in ['lon', 'longitude', 'lng']), None)

    if lat_col and lon_col:
        center_lat = df[lat_col].mean()
        center_lon = df[lon_col].mean()

        df['distance_km'] = haversine_distance(
            center_lat, center_lon,
            df[lat_col].values, df[lon_col].values
        ).round(2)
    else:
        df['distance_km'] = 0.0

    if 'weight' not in df.columns and 'weight_kg' not in df.columns:
        df['weight_kg'] = 0.0
    else:
        w_col = 'weight' if 'weight' in df.columns else 'weight_kg'
        df['weight_kg'] = df[w_col]

    if 'avg_amount' not in df.columns:
        df['avg_amount'] = 0.0

    return df.dropna(), df