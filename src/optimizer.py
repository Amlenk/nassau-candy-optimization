"""Counterfactual factory-reassignment simulator, economics, KPIs and ranking.

Two stages keep the Streamlit app fast and the maths auditable:

1. ``simulate_rows`` (pipeline, needs the model): every historical order line is
   re-sourced from each of the 5 factories; the counterfactual distance and the
   model's predicted lead time (+ fold-ensemble spread) are stored per row.
2. Everything else (aggregation, cost assumptions, ranking, flags, KPIs) is pure
   pandas on that table, so the app can re-run it instantly whenever a filter,
   the Speed-vs-Profit slider or an assumption changes.

MEASURED vs ASSUMED: Sales, Units, Cost, Gross Profit, destinations and
historical lead times are measured. Freight cost per unit-mile, transition cost
and division-mismatch penalty are scenario assumptions (``DEFAULT_ASSUMPTIONS``)
because the dataset carries no freight data.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from . import config
from .features import dist_col
from .model import counterfactual_frame

log = logging.getLogger(__name__)

ROW_KEYS = ["Row ID", "Order ID", "Product Name", "Division", "Region", "State/Province",
            "Ship Mode", "Origin Factory", "Units", "Sales", "Gross Profit", "Cost",
            "LeadTimeDays", "DistanceKm", "DestLat", "DestLon", "City"]


def pred_col(f: str) -> str:
    return "PredLT__" + f


def sd_col(f: str) -> str:
    return "PredSD__" + f


def dsd_col(f: str) -> str:
    return "DeltaSD__" + f


# --------------------------------------------------------------------------- #
# Stage 1: row-level counterfactual predictions (pipeline only)
# --------------------------------------------------------------------------- #
def simulate_rows(df: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    feats = bundle["features"]
    out = df[ROW_KEYS + [dist_col(f) for f in config.FACTORY_NAMES]].copy()
    cur_fold = np.vstack([m.predict(df[feats]) for m in bundle["fold_models"]])
    out["PredLT__current"] = bundle["final_model"].predict(df[feats])
    for f in config.FACTORY_NAMES:
        cf = counterfactual_frame(df, f)
        out[pred_col(f)] = bundle["final_model"].predict(cf[feats])
        fold = np.vstack([m.predict(cf[feats]) for m in bundle["fold_models"]])
        out[sd_col(f)] = fold.std(axis=0)
        out[dsd_col(f)] = (fold - cur_fold).std(axis=0)
    # sanity: predicting the current factory through the counterfactual path must
    # reproduce the factual prediction exactly
    cur = np.array([out.at[i, pred_col(f)] for i, f in zip(out.index, out["Origin Factory"])])
    assert np.allclose(cur, out["PredLT__current"]), "counterfactual path is inconsistent"
    return out


# --------------------------------------------------------------------------- #
# Stage 2: aggregation & economics (pure pandas)
# --------------------------------------------------------------------------- #
def filter_rows(rows: pd.DataFrame, products=None, regions=None, ship_modes=None) -> pd.DataFrame:
    m = pd.Series(True, index=rows.index)
    if products:
        m &= rows["Product Name"].isin(products)
    if regions:
        m &= rows["Region"].isin(regions)
    if ship_modes:
        m &= rows["Ship Mode"].isin(ship_modes)
    return rows[m]


def aggregate_scenarios(rows: pd.DataFrame,
                        slice_cols=("Product Name", "Region")) -> pd.DataFrame:
    """One row per slice x candidate factory, unit-weighted."""
    slice_cols = list(slice_cols)
    if rows.empty:
        return pd.DataFrame()
    w = rows["Units"].astype(float)
    recs = []
    product_units = rows.groupby("Product Name")["Units"].sum()
    for key, g in rows.groupby(slice_cols, observed=True):
        key = key if isinstance(key, tuple) else (key,)
        wg = w.loc[g.index]
        cur_f = g["Origin Factory"].iloc[0]
        base = dict(zip(slice_cols, key))
        base.update({
            "Division": g["Division"].iloc[0], "CurrentFactory": cur_f,
            "Orders": g["Order ID"].nunique(), "Lines": len(g), "Units": float(wg.sum()),
            "Sales": float(g["Sales"].sum()), "GrossProfit": float(g["Gross Profit"].sum()),
            "ActualLeadTime": float(np.average(g["LeadTimeDays"], weights=wg)),
            "PredLeadCurrent": float(np.average(g["PredLT__current"], weights=wg)),
            "DistCurrentKm": float(np.average(g["DistanceKm"], weights=wg)),
            "ProductUnitsInScope": float(product_units.get(g["Product Name"].iloc[0], wg.sum())),
        })
        for f in config.FACTORY_NAMES:
            recs.append({**base, "Candidate": f, "IsCurrent": f == cur_f,
                         "PredLeadCandidate": float(np.average(g[pred_col(f)], weights=wg)),
                         "PredSD": float(np.average(g[sd_col(f)], weights=wg)),
                         "DeltaSD": float(np.average(g[dsd_col(f)], weights=wg)),
                         "DistCandidateKm": float(np.average(g[dist_col(f)], weights=wg))})
    return pd.DataFrame(recs)


def apply_economics(scen: pd.DataFrame, assumptions: dict | None = None) -> pd.DataFrame:
    a = {**config.DEFAULT_ASSUMPTIONS, **(assumptions or {})}
    s = scen.copy()
    if s.empty:
        return s
    rate = a["freight_cost_per_unit_mile"]
    miles_cur = s["DistCurrentKm"] / config.KM_PER_MILE
    miles_cand = s["DistCandidateKm"] / config.KM_PER_MILE
    s["FreightCurrent"] = s["Units"] * miles_cur * rate
    s["FreightCandidate"] = s["Units"] * miles_cand * rate
    s["CapabilityMatch"] = [d in config.FACTORY_CAPABILITIES[c] or (c == cf)
                            for d, c, cf in zip(s["Division"], s["Candidate"], s["CurrentFactory"])]
    share = (s["Units"] / s["ProductUnitsInScope"].replace(0, np.nan)).fillna(1.0)
    s["TransitionCost"] = np.where(s["IsCurrent"], 0.0, a["transition_cost_per_move"] * share)
    s["MismatchPenalty"] = np.where(~s["CapabilityMatch"],
                                    a["division_mismatch_penalty_pct"] * s["GrossProfit"].clip(lower=0), 0.0)
    s["FreightSaving"] = s["FreightCurrent"] - s["FreightCandidate"]
    s["ProfitDelta"] = s["FreightSaving"] - s["TransitionCost"] - s["MismatchPenalty"]
    s["BaselineNetProfit"] = s["GrossProfit"] - s["FreightCurrent"]
    s["ScenarioNetProfit"] = s["BaselineNetProfit"] + s["ProfitDelta"]
    denom = s["BaselineNetProfit"].abs().replace(0, np.nan)
    s["ProfitDeltaPct"] = (s["ProfitDelta"] / denom).fillna(0.0)
    s["ProfitRetentionPct"] = (s["ScenarioNetProfit"] / denom).fillna(1.0)
    s["LeadGainDays"] = s["PredLeadCurrent"] - s["PredLeadCandidate"]
    s["LeadTimeReductionPct"] = (s["LeadGainDays"] / s["PredLeadCurrent"].replace(0, np.nan)).fillna(0.0)
    s["DistanceReductionPct"] = ((s["DistCurrentKm"] - s["DistCandidateKm"])
                                 / s["DistCurrentKm"].replace(0, np.nan)).fillna(0.0)
    s["RiskReduction"] = s["DistanceReductionPct"]
    s["Confidence"] = confidence_score(s)
    return s


def confidence_score(s: pd.DataFrame) -> pd.Series:
    """0-1 reliability: sample size (40%), model stability (40%), capability (20%)."""
    sample = np.sqrt(np.clip(s["Orders"] / 30.0, 0, 1))
    model = np.exp(-s["PredSD"] / 0.25)
    cap = np.where(s["CapabilityMatch"], 1.0, 0.5)
    return pd.Series(0.4 * sample + 0.4 * model + 0.2 * cap, index=s.index)


def _minmax(x: pd.Series) -> pd.Series:
    lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo) if hi > lo else pd.Series(0.5, index=x.index)


def score(s: pd.DataFrame, speed_weight: float = config.DEFAULT_SPEED_WEIGHT) -> pd.DataFrame:
    """Composite = w * mean(LeadTime, Risk) + (1 - w) * Profit, each min-max normalised."""
    s = s.copy()
    w = float(np.clip(speed_weight, 0, 1))
    s["nLead"] = _minmax(s["LeadTimeReductionPct"])
    s["nRisk"] = _minmax(s["RiskReduction"])
    s["nProfit"] = _minmax(s["ProfitDeltaPct"].clip(-1, 1))
    s["Score"] = w * 0.5 * (s["nLead"] + s["nRisk"]) + (1 - w) * s["nProfit"]
    cur = s[s["IsCurrent"]].set_index(_slice_cols(s))["Score"]
    s["ScoreGain"] = s["Score"] - s.set_index(_slice_cols(s)).index.map(cur).values
    return s


def _slice_cols(s: pd.DataFrame) -> list[str]:
    return [c for c in ("Product Name", "Region", "State/Province", "Ship Mode") if c in s.columns]


def recommend(scen: pd.DataFrame, speed_weight: float = config.DEFAULT_SPEED_WEIGHT,
              assumptions: dict | None = None) -> pd.DataFrame:
    """Best candidate per slice, with risk flags. Returns one row per slice."""
    a = {**config.DEFAULT_ASSUMPTIONS, **(assumptions or {})}
    if scen.empty:
        return pd.DataFrame()
    s = score(apply_economics(scen, a), speed_weight)
    keys = _slice_cols(s)
    best = (s.sort_values(["ScoreGain", "IsCurrent"], ascending=[False, True])
            .groupby(keys, observed=True).head(1).copy())
    movers = best[(~best["IsCurrent"]) & (best["ScoreGain"] > 1e-9)]
    moved_keys = set(map(tuple, movers[keys].values))
    stay = s[s["IsCurrent"] & ~pd.Series([tuple(k) in moved_keys for k in s[keys].values],
                                          index=s.index)]
    best = pd.concat([movers, stay], ignore_index=True)
    best["Action"] = np.where(best["IsCurrent"], "Keep current", "Reassign")
    best["RecommendedFactory"] = best["Candidate"]
    best["Validated"] = ((best["Orders"] >= a["min_slice_orders"])
                         & (best["Confidence"] >= a["min_confidence"]))
    best = add_flags(best, a)
    return best.sort_values(["Action", "ScoreGain"], ascending=[False, False]).reset_index(drop=True)


def factory_workload(recs: pd.DataFrame) -> pd.DataFrame:
    before = recs.groupby("CurrentFactory")["Units"].sum()
    after = recs.groupby("RecommendedFactory")["Units"].sum()
    wl = pd.DataFrame({"Factory": config.FACTORY_NAMES})
    wl["UnitsBefore"] = wl["Factory"].map(before).fillna(0.0)
    wl["UnitsAfter"] = wl["Factory"].map(after).fillna(0.0)
    tot = wl["UnitsBefore"].sum() or 1.0
    wl["ShareBefore"] = wl["UnitsBefore"] / tot
    wl["ShareAfter"] = wl["UnitsAfter"] / tot
    return wl


def add_flags(recs: pd.DataFrame, a: dict) -> pd.DataFrame:
    r = recs.copy()
    wl = factory_workload(r).set_index("Factory")
    growth = (wl["UnitsAfter"] / wl["UnitsBefore"].replace(0, np.nan))
    overloaded = set(growth[(growth > a["capacity_growth_limit"]) |
                            (wl["UnitsBefore"].eq(0) & wl["UnitsAfter"].gt(0))].index)
    moving = r["Action"].eq("Reassign")
    threshold = np.maximum(a["min_material_gain_days"], 1.96 * r["DeltaSD"])
    r["FlagCapacity"] = moving & r["RecommendedFactory"].isin(overloaded)
    r["FlagDivisionMismatch"] = moving & ~r["CapabilityMatch"]
    r["FlagNegativeProfit"] = moving & (r["ProfitDelta"] < 0)
    r["FlagLowConfidence"] = moving & (r["Confidence"] < a["min_confidence"])
    r["FlagNegligibleLeadGain"] = moving & (r["LeadGainDays"].abs() < threshold)
    flag_cols = ["FlagCapacity", "FlagDivisionMismatch", "FlagNegativeProfit",
                 "FlagLowConfidence", "FlagNegligibleLeadGain"]
    names = {"FlagCapacity": "Capacity concentration", "FlagDivisionMismatch": "Division mismatch",
             "FlagNegativeProfit": "Negative profit impact", "FlagLowConfidence": "Low confidence",
             "FlagNegligibleLeadGain": "Negligible lead-time gain"}
    r["RiskFlags"] = r[flag_cols].apply(
        lambda row: "; ".join(names[c] for c in flag_cols if row[c]), axis=1)
    r["RiskLevel"] = np.select(
        [r["FlagNegativeProfit"] | r["FlagDivisionMismatch"],
         r["FlagCapacity"] | r["FlagLowConfidence"], moving],
        ["High", "Medium", "Low"], default="None")
    return r


# --------------------------------------------------------------------------- #
# KPIs
# --------------------------------------------------------------------------- #
def compute_kpis(recs: pd.DataFrame, rows_in_scope: pd.DataFrame | None = None) -> dict[str, Any]:
    if recs.empty:
        return {k: 0.0 for k in ["lead_time_reduction_pct", "profit_impact_stability_pct",
                                 "scenario_confidence", "coverage_revenue_pct"]}
    w = recs["Units"]
    pred_new = recs["PredLeadCandidate"]
    lt_red = 1 - (w * pred_new).sum() / (w * recs["PredLeadCurrent"]).sum()
    dist_red = 1 - (w * recs["DistCandidateKm"]).sum() / (w * recs["DistCurrentKm"]).sum()
    base_np = recs["BaselineNetProfit"].sum()
    scen_np = recs["ScenarioNetProfit"].sum()
    moved = recs[recs["Action"] == "Reassign"]
    conf_pool = moved if len(moved) else recs
    conf = float(np.average(conf_pool["Confidence"], weights=conf_pool["Units"]))
    val = recs[recs["Validated"]]
    tot_orders = recs["Orders"].sum()
    products_total = recs["Product Name"].nunique()
    products_cov = val.groupby("Product Name")["Units"].sum().index.nunique()
    return {
        "lead_time_reduction_pct": float(lt_red * 100),
        "lead_time_reduction_days": float(((w * (recs["PredLeadCurrent"] - pred_new)).sum()) / w.sum()),
        "distance_reduction_pct": float(dist_red * 100),
        "profit_impact_stability_pct": float(scen_np / base_np * 100) if base_np else 100.0,
        "profit_delta_usd": float(recs["ProfitDelta"].sum()),
        "freight_saving_usd": float(moved["FreightSaving"].sum()),
        "share_moves_profit_safe_pct": float((moved["ProfitDelta"] >= 0).mean() * 100) if len(moved) else 100.0,
        "scenario_confidence": conf,
        "coverage_revenue_pct": float(val["Sales"].sum() / recs["Sales"].sum() * 100),
        "coverage_orders_pct": float(val["Orders"].sum() / tot_orders * 100) if tot_orders else 0.0,
        "coverage_products_pct": float(products_cov / products_total * 100) if products_total else 0.0,
        "slices_evaluated": int(len(recs)),
        "slices_validated": int(recs["Validated"].sum()),
        "reassignments": int(len(moved)),
        "reassignments_validated": int(moved["Validated"].sum()),
        "high_risk_reassignments": int((moved["RiskLevel"] == "High").sum()),
    }


def top_n(recs: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    moved = recs[recs["Action"] == "Reassign"].sort_values("ScoreGain", ascending=False)
    return moved.head(n)


ACTION_COLUMNS = ["Product Name", "Region", "Division", "CurrentFactory", "RecommendedFactory",
                  "Orders", "Units", "Sales", "PredLeadCurrent", "PredLeadCandidate",
                  "LeadGainDays", "LeadTimeReductionPct", "DistCurrentKm", "DistCandidateKm",
                  "DistanceReductionPct", "FreightSaving", "TransitionCost", "MismatchPenalty",
                  "ProfitDelta", "ProfitRetentionPct", "Confidence", "Score", "ScoreGain",
                  "Validated", "RiskLevel", "RiskFlags"]
