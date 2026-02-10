import pandas as pd
import numpy as np


def haversine_distance(lat1, lon1, lat2, lon2):
    """
    Розраховує відстань у кілометрах між двома точками (формула гаверсинуса).
    """
    R = 6371  # Радіус Землі в км
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)

    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    return R * c


def load_table(filepath):
    """
    Завантажує файл і готує дані:
    1. Рахує відстань від центру маси замовлень (distance_km).
    2. Якщо немає ваги, створює заглушку (0), щоб код не впав.
    """
    if filepath.endswith('.csv'):
        df = pd.read_csv(filepath)
    elif filepath.endswith(('.xls', '.xlsx')):
        df = pd.read_excel(filepath)
    else:
        raise ValueError("Unsupported file format")

    # Нормалізація назв колонок (щоб не залежати від регістру)
    df.columns = [c.lower() for c in df.columns]

    # Пошук координат
    lat_col = next((c for c in df.columns if c in ['lat', 'latitude']), None)
    lon_col = next((c for c in df.columns if c in ['lon', 'longitude', 'lng']), None)

    if lat_col and lon_col:
        # Визначаємо "Центр" (або склад) як середнє арифметичне всіх точок
        center_lat = df[lat_col].mean()
        center_lon = df[lon_col].mean()

        # Рахуємо відстань (Критерій №1)
        df['distance_km'] = haversine_distance(
            center_lat, center_lon,
            df[lat_col].values, df[lon_col].values
        ).round(2)
    else:
        df['distance_km'] = 0.0

    # Перевірка інших критеріїв
    if 'weight' not in df.columns and 'weight_kg' not in df.columns:
        # Якщо ваги немає у файлі, заповнюємо нулями (або рандомом для тесту)
        df['weight_kg'] = 0.0
    else:
        # Уніфікуємо назву
        w_col = 'weight' if 'weight' in df.columns else 'weight_kg'
        df['weight_kg'] = df[w_col]

    # Ціна (avg_amount) зазвичай є, але про всяк випадок
    if 'avg_amount' not in df.columns:
        df['avg_amount'] = 0.0

    return df.dropna(), df