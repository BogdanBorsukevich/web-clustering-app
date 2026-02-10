import os
import uuid
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage
import plotly.graph_objects as go
import plotly.express as px
from scipy.spatial import ConvexHull, QhullError
from sklearn.decomposition import PCA


def plot_2d_clusters(df, labels, out_dir, prefix="clusters", centers=None, scaler=None):
    os.makedirs(out_dir, exist_ok=True)

    # 1. Тільки числа для PCA
    numeric_df = df.select_dtypes(include=[np.number]).dropna()
    X = numeric_df.values

    if scaler is not None:
        X = scaler.transform(X)

    pca = PCA(n_components=2)
    X2 = pca.fit_transform(X)

    plot_df = pd.DataFrame(X2, columns=['x', 'y'])
    plot_df['Cluster'] = [str(l) if l != -1 else 'Шум/Викиди' for l in labels]

    # Додаємо бізнес-дані з оригінального df
    limit = len(plot_df)
    if 'avg_amount' in df.columns:
        plot_df['Сума'] = df['avg_amount'].values[:limit]
    if 'vehicle' in df.columns:
        plot_df['Транспорт'] = df['vehicle'].values[:limit]
    if 'region' in df.columns:
        plot_df['Регіон'] = df['region'].values[:limit]

    fig = go.Figure()
    unique_labels = sorted(list(set(labels)))
    colors = px.colors.qualitative.Bold

    for i, label in enumerate(unique_labels):
        cluster_name = str(label)
        if label == -1:
            cluster_name = "Шум (Віддалені)"
            color = "#bdc3c7"
            opacity = 0.5
            symbol = "x"
        else:
            cluster_name = f"Зона {label}"
            color = colors[i % len(colors)]
            opacity = 0.8
            symbol = "circle"

        mask = labels == label
        subset = plot_df[mask]

        hover_text = []
        for _, row in subset.iterrows():
            txt = f"Коорд: ({row['x']:.1f}, {row['y']:.1f})<br>"
            for col in ['Сума', 'Транспорт', 'Регіон']:
                if col in row:
                    txt += f"{col}: {row[col]}<br>"
            hover_text.append(txt)

        fig.add_trace(go.Scatter(
            x=subset['x'],
            y=subset['y'],
            mode='markers',
            name=cluster_name,
            marker=dict(size=8, color=color, opacity=opacity, symbol=symbol),
            text=hover_text,
            hoverinfo='text'
        ))

        if label != -1 and len(subset) > 2:
            try:
                points = subset[['x', 'y']].values
                hull = ConvexHull(points)
                hull_points = points[hull.vertices]
                hull_points = np.vstack([hull_points, hull_points[0]])

                fig.add_trace(go.Scatter(
                    x=hull_points[:, 0],
                    y=hull_points[:, 1],
                    mode='lines',
                    line=dict(color=color, width=1, dash='dash'),
                    showlegend=False,
                    hoverinfo='skip'
                ))
            except QhullError:
                pass

    if centers is not None:
        centers_2d = pca.transform(centers)
        fig.add_trace(go.Scatter(
            x=centers_2d[:, 0],
            y=centers_2d[:, 1],
            mode='markers',
            name='Рекомендовані Бази',
            marker=dict(size=15, color='black', symbol='star', line=dict(width=2, color='white')),
            hoverinfo='name'
        ))

    fig.update_layout(
        title="Інтерактивна карта розподілу зон",
        xaxis_title="PC1 (Гео-компонента 1)",
        yaxis_title="PC2 (Гео-компонента 2)",
        legend_title="Легенда зон",
        plot_bgcolor='#f8f9fa',
        hovermode='closest',
        margin=dict(l=20, r=20, t=40, b=20),
        dragmode='zoom',
    )

    fname = f"{prefix}_{uuid.uuid4().hex}.html"
    path = os.path.join(out_dir, fname)
    fig.write_html(path, include_plotlyjs='cdn')

    return path


def plot_dendrogram(df, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    numeric_df = df.select_dtypes(include=[np.number]).dropna()
    X = numeric_df.values

    linked = linkage(X, "ward")

    plt.figure(figsize=(10, 6))
    dendrogram(linked, truncate_mode="lastp", p=30, show_leaf_counts=True, no_labels=True)
    plt.title("Ієрархія районів")
    plt.xlabel("Кластери")
    plt.ylabel("Відстань")
    plt.grid(True, linestyle='--', alpha=0.3)

    fname = f"dendrogram_{uuid.uuid4().hex}.png"
    path = os.path.join(out_dir, fname)
    plt.savefig(path, bbox_inches="tight", dpi=100)
    plt.close()
    return path