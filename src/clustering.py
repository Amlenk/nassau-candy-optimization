"""Two-level K-Means segmentation: routes and Region x Product cells.

Lead time is dominated by Ship Mode, so raw average lead time mostly measures a
route's ship-mode mix. Clusters therefore use the *ship-mode-adjusted* lead
time (actual minus the ship-mode mean) and the ship-mode-relative delay rate,
which isolate routes that are slow *for the service level they bought*.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from . import config

log = logging.getLogger(__name__)

ROUTE_FEATURES = ["AdjLeadDelta", "StdLeadTime", "DelayRate", "AvgDistanceKm",
                  "LogOrders", "GrossProfitPerOrder"]
CELL_FEATURES = ["AdjLeadDelta", "DelayRate", "LogOrders", "GrossMarginPct",
                 "GrossProfitPerOrder", "AvgDistanceKm"]

PHRASES = {
    "AdjLeadDelta": ("consistently slow", "faster than service level"),
    "DelayRate": ("delay-prone", "reliable"),
    "StdLeadTime": ("volatile", "predictable"),
    "AvgDistanceKm": ("long-haul", "short-haul"),
    "LogOrders": ("high-volume", "low-volume"),
    "GrossProfitPerOrder": ("high-profit", "low-profit"),
    "GrossMarginPct": ("high-margin", "low-margin"),
}


def _aggregate(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    d = df.copy()
    d["AdjLead"] = d["LeadTimeDays"] - d.groupby("Ship Mode")["LeadTimeDays"].transform("mean")
    g = d.groupby(keys, observed=True).agg(
        Orders=("Order ID", "nunique"), Lines=("Row ID", "size"),
        AvgLeadTime=("LeadTimeDays", "mean"), StdLeadTime=("LeadTimeDays", "std"),
        AdjLeadDelta=("AdjLead", "mean"), DelayRate=("Delayed", "mean"),
        AvgDistanceKm=("DistanceKm", "mean"), Sales=("Sales", "sum"),
        Units=("Units", "sum"), GrossProfit=("Gross Profit", "sum")).reset_index()
    g["StdLeadTime"] = g["StdLeadTime"].fillna(0.0)
    g["LogOrders"] = np.log1p(g["Orders"])
    g["GrossProfitPerOrder"] = g["GrossProfit"] / g["Orders"]
    g["GrossMarginPct"] = g["GrossProfit"] / g["Sales"]
    return g


def choose_k(X: np.ndarray, ks=config.K_CANDIDATES) -> tuple[int, dict[int, float]]:
    scores = {}
    for k in ks:
        if k >= len(X):
            continue
        labels = KMeans(n_clusters=k, n_init=20, random_state=config.RANDOM_STATE).fit_predict(X)
        scores[k] = float(silhouette_score(X, labels))
    best = max(scores, key=scores.get)
    return best, scores


def label_clusters(centers_z: pd.DataFrame, features: list[str]) -> dict[int, str]:
    """Business label from the two most extreme standardised centroid features."""
    labels: dict[int, str] = {}
    for cid, row in centers_z.iterrows():
        top = row[features].abs().sort_values(ascending=False).index[:2]
        words = [PHRASES[f][0] if row[f] > 0 else PHRASES[f][1] for f in top
                 if abs(row[f]) >= 0.35]
        label = " & ".join(words).capitalize() if words else "Typical / balanced"
        labels[cid] = label
    seen: dict[str, int] = {}
    for cid in sorted(labels):
        base = labels[cid]
        seen[base] = seen.get(base, 0) + 1
        if seen[base] > 1:
            labels[cid] = f"{base} ({seen[base]})"
    return labels


def cluster_table(agg: pd.DataFrame, features: list[str], level: str) -> dict[str, Any]:
    scaler = StandardScaler()
    X = scaler.fit_transform(agg[features])
    k, scores = choose_k(X)
    km = KMeans(n_clusters=k, n_init=20, random_state=config.RANDOM_STATE).fit(X)
    agg = agg.copy()
    agg["Cluster"] = km.labels_
    centers_z = pd.DataFrame(km.cluster_centers_, columns=features)
    names = label_clusters(centers_z, features)
    agg["ClusterLabel"] = agg["Cluster"].map(names)
    profile = agg.groupby(["Cluster", "ClusterLabel"]).agg(
        Members=("Orders", "size"), Orders=("Orders", "sum"),
        **{f: (f, "mean") for f in features}).reset_index()
    log.info("%s clustering: k=%d (silhouette %s) -> %s", level, k,
             {kk: round(v, 3) for kk, v in scores.items()}, list(names.values()))
    return {"table": agg, "profile": profile, "k": k, "silhouette": scores,
            "labels": names}


def route_clusters(df: pd.DataFrame, min_orders: int = config.MIN_CELL_ORDERS) -> dict[str, Any]:
    agg = _aggregate(df, ["Origin Factory", "State/Province", "Region"])
    agg["Route"] = agg["Origin Factory"] + " -> " + agg["State/Province"]
    low = agg[agg["Orders"] < min_orders]
    res = cluster_table(agg[agg["Orders"] >= min_orders].reset_index(drop=True),
                        ROUTE_FEATURES, "route")
    res["low_volume"] = low.reset_index(drop=True)
    region_level = _aggregate(df, ["Origin Factory", "Region"])
    res["region_routes"] = region_level
    return res


def region_product_clusters(df: pd.DataFrame,
                            min_orders: int = config.MIN_CELL_ORDERS) -> dict[str, Any]:
    agg = _aggregate(df, ["Region", "Product Name", "Division", "Origin Factory"])
    low = agg[agg["Orders"] < min_orders]
    res = cluster_table(agg[agg["Orders"] >= min_orders].reset_index(drop=True),
                        CELL_FEATURES, "region x product")
    res["low_volume"] = low.reset_index(drop=True)
    log.info("region x product: %d cells clustered, %d low-volume cells logged separately",
             len(res["table"]), len(low))
    return res
