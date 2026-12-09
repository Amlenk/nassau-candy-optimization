"""Exploratory statistics, hypothesis tests and signal-strength diagnostics."""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as ss
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config

log = logging.getLogger(__name__)

SEGMENTS = ["Origin Factory", "Division", "Product Name", "Region", "Ship Mode"]


def group_summary(df: pd.DataFrame, by: str | list[str]) -> pd.DataFrame:
    g = df.groupby(by, observed=True)
    out = g.agg(
        Orders=("Order ID", "nunique"), Lines=("Row ID", "size"),
        AvgLeadTime=("LeadTimeDays", "mean"), MedianLeadTime=("LeadTimeDays", "median"),
        StdLeadTime=("LeadTimeDays", "std"), DelayRate=("Delayed", "mean"),
        AvgDistanceKm=("DistanceKm", "mean"), Sales=("Sales", "sum"), Units=("Units", "sum"),
        GrossProfit=("Gross Profit", "sum"),
    ).reset_index()
    out["GrossMarginPct"] = out["GrossProfit"] / out["Sales"]
    return out


def segment_summaries(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {seg: group_summary(df, seg) for seg in SEGMENTS}


def _eta_squared_kw(h: float, k: int, n: int) -> float:
    return float(max(0.0, (h - k + 1) / (n - k)))


def kruskal_tests(df: pd.DataFrame, target: str = "LeadTimeDays") -> pd.DataFrame:
    rows = []
    for seg in SEGMENTS + ["State/Province"]:
        groups = [g[target].values for _, g in df.groupby(seg) if len(g) >= 2]
        h, p = ss.kruskal(*groups)
        f, p_anova = ss.f_oneway(*groups)
        rows.append({"Factor": seg, "Groups": len(groups), "KruskalH": float(h),
                     "KruskalP": float(p), "AnovaF": float(f), "AnovaP": float(p_anova),
                     "EtaSquaredH": _eta_squared_kw(h, len(groups), len(df))})
    return pd.DataFrame(rows).sort_values("EtaSquaredH", ascending=False)


def spearman_distance(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    rho, p = ss.spearmanr(df["DistanceKm"], df["LeadTimeDays"])
    rows.append({"Scope": "All rows", "N": len(df), "SpearmanRho": rho, "P": p})
    for mode, g in df.groupby("Ship Mode"):
        rho, p = ss.spearmanr(g["DistanceKm"], g["LeadTimeDays"])
        rows.append({"Scope": f"Within {mode}", "N": len(g), "SpearmanRho": rho, "P": p})
    return pd.DataFrame(rows)


def chi_square_delay(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for seg in ["Origin Factory", "Region", "Ship Mode", "Division"]:
        tab = pd.crosstab(df[seg], df["Delayed"])
        chi2, p, dof, _ = ss.chi2_contingency(tab)
        n = tab.values.sum()
        v = np.sqrt(chi2 / (n * (min(tab.shape) - 1)))
        rows.append({"Factor": seg, "Chi2": chi2, "Dof": dof, "P": p, "CramersV": v})
    return pd.DataFrame(rows)


def cramers_v(a: pd.Series, b: pd.Series) -> float:
    tab = pd.crosstab(a, b)
    chi2 = ss.chi2_contingency(tab, correction=False)[0]
    n = tab.values.sum()
    r, k = tab.shape
    return float(np.sqrt(chi2 / (n * (min(r, k) - 1))))


def _cv_r2(df: pd.DataFrame, cats: list[str], nums: list[str], target: str) -> float:
    transformers = []
    if cats:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore"), cats))
    if nums:
        transformers.append(("num", StandardScaler(), nums))
    pre = ColumnTransformer(transformers)
    pipe = Pipeline([("pre", pre), ("lr", LinearRegression())])
    pred = cross_val_predict(pipe, df[cats + nums], df[target],
                             cv=GroupKFold(n_splits=config.N_FOLDS), groups=df["Order ID"])
    y = df[target].values
    return float(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def signal_decomposition(df: pd.DataFrame, target: str = "LeadTimeDays") -> pd.DataFrame:
    """Out-of-fold linear R^2 of single drivers vs. combinations (empirical honesty)."""
    specs = {
        "Ship Mode only": (["Ship Mode"], []),
        "Distance only": ([], ["DistanceKm"]),
        "Origin Factory only": (["Origin Factory"], []),
        "Region only": (["Region"], []),
        "State/Province only": (["State/Province"], []),
        "Distance + Factory + Region": (["Origin Factory", "Region"], ["DistanceKm"]),
        "Ship Mode + Distance + Factory + Region": (["Ship Mode", "Origin Factory", "Region"],
                                                    ["DistanceKm"]),
    }
    rows = [{"Spec": k, "Target": target, "OOF_R2": _cv_r2(df, c, n, target)}
            for k, (c, n) in specs.items()]
    return pd.DataFrame(rows)


def run_diagnostics(df: pd.DataFrame) -> dict[str, Any]:
    kw = kruskal_tests(df)
    sp = spearman_distance(df)
    chi = chi_square_delay(df)
    sig = signal_decomposition(df)
    sig_raw = signal_decomposition(df, target="LeadTimeDaysRaw")
    shift_v = {seg: cramers_v(df[seg], df["ShiftYears"]) for seg in
               ["Ship Mode", "Origin Factory", "Region", "Product Name"]}
    r2 = dict(zip(sig["Spec"], sig["OOF_R2"]))
    driver = "Ship Mode" if r2["Ship Mode only"] > 5 * max(r2["Distance + Factory + Region"], 1e-3) \
        else "Both / spatial"
    verdict = (f"Lead time is driven predominantly by {driver}: Ship Mode alone explains "
               f"R2={r2['Ship Mode only']:.3f} out-of-fold, while distance+factory+region "
               f"explain R2={r2['Distance + Factory + Region']:.3f}. Spatial levers therefore "
               f"have limited leverage over lead time in this dataset.")
    log.info(verdict)
    return {"kruskal": kw, "spearman": sp, "chi_square": chi, "signal": sig,
            "signal_raw_target": sig_raw, "shift_years_cramers_v": shift_v,
            "verdict": verdict, "dominant_driver": driver}
