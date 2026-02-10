from sklearn.metrics import silhouette_score, davies_bouldin_score
import numpy as np
import pandas as pd


def evaluate_clustering(df, labels):
    numeric_df = df.select_dtypes(include=[np.number]).dropna()

    if len(numeric_df) != len(labels):
        labels = labels[:len(numeric_df)]

    mask = labels != -1
    X_clean = numeric_df[mask].values
    labels_clean = labels[mask]

    # Треба мінімум 2 кластери для метрик
    if len(set(labels_clean)) < 2 or len(X_clean) < 2:
        return None

    try:
        # Оптимізація для великих даних
        if len(X_clean) > 10000:
            indices = np.random.choice(len(X_clean), 10000, replace=False)
            sil = silhouette_score(X_clean[indices], labels_clean[indices])
        else:
            sil = silhouette_score(X_clean, labels_clean)

        db = davies_bouldin_score(X_clean, labels_clean)

        return {
            "SILHOUETTE": sil,
            "DAVIES_BOULDIN": db
        }
    except Exception:
        return None