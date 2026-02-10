from __future__ import annotations

from dataclasses import dataclass
from typing import List, Dict, Any, Tuple

import numpy as np
import pandas as pd

AVAILABLE_ORDERED_METHODS = {
    "weighted_sum": "Адитивна (зважена) згортка",
    "main_criterion": "Метод головного критерію",
    "successive_concessions": "Метод послідовних поступок",
}

@dataclass
class OrderedResult:
    labels: np.ndarray
    info: Dict[str, Any]

def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    res = (df - df.min()) / (df.max() - df.min()).replace(0, 1)
    return res.fillna(0.0)

def _split_by_threshold(values: np.ndarray, k: int) -> np.ndarray:

    quantiles = np.linspace(0, 1, k + 1)
    bounds = np.quantile(values, quantiles)
    labels = np.zeros_like(values, dtype=int)
    for i, v in enumerate(values):
        for c in range(k):
            if bounds[c] <= v <= bounds[c + 1]:
                labels[i] = c
                break
    return labels

def _weighted_sum(df: pd.DataFrame, weights: np.ndarray, k: int) -> OrderedResult:
    scores = (df.values * weights).sum(axis=1)
    labels = _split_by_threshold(scores, k)
    return OrderedResult(labels=labels, info={"scores": scores.tolist(), "weights": weights.tolist()})

def _main_criterion(df: pd.DataFrame, main_index: int, thresholds: List[float], k: int) -> OrderedResult:
    col = df.iloc[:, main_index].values
    if not thresholds:
        thresholds = np.linspace(col.min(), col.max(), k + 1)[1:-1].tolist()
    labels = np.zeros(len(col), dtype=int)
    for i, v in enumerate(col):
        label = 0
        for t in thresholds:
            if v > t:
                label += 1
        labels[i] = min(label, k - 1)
    return OrderedResult(
        labels=labels,
        info={"main_criterion": df.columns[main_index], "thresholds": thresholds},
    )

def _successive_concessions(df: pd.DataFrame, deltas: List[float], k: int) -> OrderedResult:
    n, m = df.shape
    norm = _normalize_columns(df)

    order = list(range(m))
    if len(deltas) < m:
        deltas = deltas + [0.05] * (m - len(deltas))

    current_cluster = np.zeros(n, dtype=int)
    cluster_count = 1

    for crit_idx in order:
        new_labels = current_cluster.copy()
        for cl in range(cluster_count):
            idx = np.where(current_cluster == cl)[0]
            if len(idx) <= 1:
                continue
            col_vals = norm.iloc[idx, crit_idx].values
            base = np.min(col_vals)
            tol = deltas[crit_idx]
            mask_far = col_vals > base + tol
            if mask_far.any():
                new_cluster_id = cluster_count
                new_labels[idx[mask_far]] = new_cluster_id
                cluster_count += 1
                if cluster_count >= k:
                    break
        current_cluster = new_labels
        if cluster_count >= k:
            break

    return OrderedResult(
        labels=current_cluster,
        info={
            "deltas": deltas,
            "real_clusters": int(cluster_count),
        },
    )

def run_ordered_clustering(
    df: pd.DataFrame,
    method: str = "weighted_sum",
    params: Dict[str, Any] | None = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:

    params = params or {}
    k = int(params.get("k", 3))
    norm_df = _normalize_columns(df)

    if method == "weighted_sum":
        w = params.get("weights")
        if w is None:
            w = np.ones(norm_df.shape[1]) / norm_df.shape[1]
        else:
            w = np.array(w, dtype=float)
        res = _weighted_sum(norm_df, w, k)
        return res.labels, res.info

    if method == "main_criterion":
        main_index = int(params.get("main_index", 0))
        thresholds = params.get("thresholds", [])
        res = _main_criterion(norm_df, main_index, thresholds, k)
        return res.labels, res.info

    if method == "successive_concessions":
        deltas = params.get("deltas", [])
        res = _successive_concessions(norm_df, deltas, k)
        return res.labels, res.info

    raise ValueError(f"Невідомий впорядкований метод: {method}")
