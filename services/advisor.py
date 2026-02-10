import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


class SmartAdvisor:
    """
    Модуль Smart Advisor.
    Версія: 'Large Data Aware'.
    - Зберігає ідеальні налаштування DBSCAN (eps 0.14-0.18, min=5).
    - ВИПРАВЛЕНО: Для великих наборів (>2000) примусово вмикає K-Means.
    """

    def analyze(self, df: pd.DataFrame):
        report = {
            "rows": len(df),
            "columns": len(df.columns),
            "outlier_percentage": 0.0,
            "recommendation": "kmeans",
            "reason": "",
            "suggested_k": 5,
            "suggested_eps": 0.15,
            "suggested_min_samples": 5
        }

        # 1. Підготовка
        numeric_df = df.select_dtypes(include=[np.number]).dropna()
        if numeric_df.empty:
            report["reason"] = "Дані не містять числових колонок."
            return report

        scaler = StandardScaler()
        sample_size = min(3000, len(numeric_df))
        sample_df = numeric_df.sample(sample_size, random_state=42)
        X_scaled = scaler.fit_transform(sample_df.values)

        # 2. Розрахунок K
        opt_k = int(len(df) / 100)
        opt_k = max(5, min(opt_k, 25))
        report["suggested_k"] = opt_k

        # 3. Аналіз шуму
        outlier_ratio = 0.0
        try:
            iso = IsolationForest(contamination='auto', random_state=42, n_jobs=-1)
            preds = iso.fit_predict(X_scaled)
            outlier_ratio = (preds == -1).sum() / len(sample_df)
            report["outlier_percentage"] = round(outlier_ratio * 100, 1)
        except:
            pass

        # 4. РОЗУМНИЙ EPS (Ті налаштування, що вам сподобались)
        try:
            nn = NearestNeighbors(n_neighbors=2)
            nn.fit(X_scaled)
            dists, _ = nn.kneighbors(X_scaled)
            neighbors_dist = dists[:, 1]

            calculated_eps = np.percentile(neighbors_dist, 20)
            eps = round(calculated_eps, 2)

            if eps < 0.14: eps = 0.14
            if eps > 0.18: eps = 0.18

            report["suggested_eps"] = eps
            report["suggested_min_samples"] = 5

        except Exception as e:
            print(f"Error calculating eps: {e}")
            report["suggested_eps"] = 0.15

        # 5. ВИБІР АЛГОРИТМУ (ВИПРАВЛЕНО)

        # Сценарій 1: Малі дані -> Hierarchical
        if len(df) <= 600:
            report["recommendation"] = "hierarchical"
            report["reason"] = "Малий набір даних. Ієрархічний метод краще."

        # Сценарій 2: ВЕЛИКІ ДАНІ -> K-Means (Повернули цю умову!)
        # Якщо рядків > 2000, K-Means працює швидше і стабільніше.
        elif len(df) > 2000:
            report["recommendation"] = "kmeans"
            report["reason"] = (
                f"Великий масив даних ({len(df)} записів). "
                f"K-Means забезпечить найкращу продуктивність та чіткий поділ на {opt_k} зон."
            )

        # Сценарій 3: Середні шумні дані -> DBSCAN
        elif outlier_ratio > 0.10:
            report["recommendation"] = "dbscan"
            report["reason"] = (
                f"Виявлено {report['outlier_percentage']}% складних точок. "
                f"Рекомендовано DBSCAN (eps={report['suggested_eps']}) для точного виділення зон."
            )

        # Сценарій 4: Стандарт -> K-Means
        else:
            report["recommendation"] = "kmeans"
            report["reason"] = f"Стандартний розподіл. K-Means розділить на {opt_k} зон."

        return report