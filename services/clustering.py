import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.neighbors import KNeighborsClassifier


def run_clustering(df, n_clusters=3, method='kmeans', dbscan_eps=0.5, dbscan_min_samples=5):
    numeric_df = df.select_dtypes(include=[np.number]).dropna()

    if numeric_df.empty:
        return np.full(len(df), -1), None, None

    X = numeric_df.values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = None
    labels = []

    if method == 'kmeans':
        model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = model.fit_predict(X_scaled)

    elif method == 'hierarchical':
        model = AgglomerativeClustering(n_clusters=n_clusters)
        labels = model.fit_predict(X_scaled)

    elif method == 'dbscan':
        model = DBSCAN(eps=dbscan_eps, min_samples=dbscan_min_samples)
        labels = model.fit_predict(X_scaled)

        if -1 in labels and len(set(labels)) > 1:
            core_mask = labels != -1
            noise_mask = labels == -1

            X_core = X_scaled[core_mask]
            y_core = labels[core_mask]

            knn = KNeighborsClassifier(n_neighbors=1)
            knn.fit(X_core, y_core)

            X_noise = X_scaled[noise_mask]
            new_labels = knn.predict(X_noise)

            labels[noise_mask] = new_labels

    return labels, model, scaler