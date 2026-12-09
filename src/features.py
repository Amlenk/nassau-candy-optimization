"""Geospatial, financial and calendar feature engineering (100% offline)."""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from . import config

log = logging.getLogger(__name__)


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km; vectorised over numpy arrays / Series."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * config.EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def dist_col(factory: str) -> str:
    """Column name holding the counterfactual distance to ``factory``."""
    return "DistKm__" + factory


def load_postal_centroids(path=config.POSTAL_CENTROIDS_CSV) -> pd.DataFrame:
    if not path.exists():
        log.warning("postal centroid file %s missing; using state centroids only", path)
        return pd.DataFrame(columns=["Country/Region", "PostalKey", "Latitude", "Longitude"])
    return pd.read_csv(path, dtype={"PostalKey": str})


def postal_key(country: pd.Series, code: pd.Series) -> pd.Series:
    code = code.astype(str).str.strip().str.upper()
    us = country.eq("United States")
    return np.where(us, code.str.zfill(5), code.str[:3])


def add_destination_coords(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Postal centroid first, state/province centroid fallback; never an API call."""
    df = df.copy()
    df["PostalKey"] = postal_key(df["Country/Region"], df["Postal Code"])
    pc = load_postal_centroids()[["Country/Region", "PostalKey", "Latitude", "Longitude"]]
    df = df.merge(pc.rename(columns={"Latitude": "DestLat", "Longitude": "DestLon"}),
                  on=["Country/Region", "PostalKey"], how="left")
    postal_hit = df["DestLat"].notna()
    st_lat = df["State/Province"].map({k: v[0] for k, v in config.STATE_CENTROIDS.items()})
    st_lon = df["State/Province"].map({k: v[1] for k, v in config.STATE_CENTROIDS.items()})
    fallback = ~postal_hit & st_lat.notna()
    df["DestLat"] = df["DestLat"].astype(float).where(~fallback, st_lat)
    df["DestLon"] = df["DestLon"].astype(float).where(~fallback, st_lon)
    df["GeoSource"] = np.where(postal_hit, "postal", np.where(fallback, "state", "none"))
    unresolved = int(df["DestLat"].isna().sum())
    audit = {"rows_postal_centroid": int(postal_hit.sum()),
             "rows_state_centroid_fallback": int(fallback.sum()),
             "rows_unresolved": unresolved,
             "external_api_calls": 0}
    if unresolved:
        raise ValueError(f"{unresolved} rows have no destination coordinates")
    log.info("geocoding: %d postal centroids, %d state fallbacks, 0 unresolved",
             audit["rows_postal_centroid"], audit["rows_state_centroid_fallback"])
    return df, audit


def add_distances(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for f, (lat, lon) in config.FACTORIES.items():
        df[dist_col(f)] = haversine_km(lat, lon, df["DestLat"].values, df["DestLon"].values)
    df["OriginLat"] = df["Origin Factory"].map({k: v[0] for k, v in config.FACTORIES.items()})
    df["OriginLon"] = df["Origin Factory"].map({k: v[1] for k, v in config.FACTORIES.items()})
    df["DistanceKm"] = haversine_km(df["OriginLat"], df["OriginLon"], df["DestLat"], df["DestLon"])
    df["DistanceMiles"] = df["DistanceKm"] / config.KM_PER_MILE
    df["NearestFactory"] = df[[dist_col(f) for f in config.FACTORY_NAMES]].idxmin(axis=1) \
        .str.replace("DistKm__", "", regex=False)
    df["NearestDistanceKm"] = df[[dist_col(f) for f in config.FACTORY_NAMES]].min(axis=1)
    return df


def safe_divide(num, den):
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    return np.divide(num, den, out=np.zeros_like(num), where=den != 0)


def add_financial_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["UnitPrice"] = safe_divide(df["Sales"], df["Units"])
    df["UnitCost"] = safe_divide(df["Cost"], df["Units"])
    df["GrossMarginPct"] = safe_divide(df["Gross Profit"], df["Sales"])
    df["ProfitPerUnit"] = safe_divide(df["Gross Profit"], df["Units"])
    return df


def add_calendar_and_route(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["OrderMonth"] = df["Order Date"].dt.month
    df["OrderQuarter"] = df["Order Date"].dt.quarter
    df["OrderDayOfWeek"] = df["Order Date"].dt.dayofweek
    df["OrderYear"] = df["Order Date"].dt.year
    df["RouteRegion"] = df["Origin Factory"] + " -> " + df["Region"]
    df["RouteState"] = df["Origin Factory"] + " -> " + df["State/Province"]
    return df


def add_delay_flag(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """Delayed = slower than the 75th percentile of the *same ship mode*.

    Used only for diagnostics and clustering (never as a model feature).
    """
    df = df.copy()
    p75 = df.groupby("Ship Mode")["LeadTimeDays"].quantile(0.75)
    df["ShipModeP75"] = df["Ship Mode"].map(p75)
    df["Delayed"] = (df["LeadTimeDays"] > df["ShipModeP75"]).astype(int)
    return df, {k: float(v) for k, v in p75.items()}


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    df, geo = add_destination_coords(df)
    df = add_distances(df)
    df = add_financial_features(df)
    df = add_calendar_and_route(df)
    df, p75 = add_delay_flag(df)
    audit = {"geocoding": geo, "delay_threshold_p75_by_ship_mode": p75,
             "distance_km": {"min": float(df["DistanceKm"].min()),
                             "mean": float(df["DistanceKm"].mean()),
                             "max": float(df["DistanceKm"].max())},
             "rows_already_at_nearest_factory": int((df["NearestFactory"] == df["Origin Factory"]).sum())}
    return df, audit
