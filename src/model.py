"""Leak-free lead-time modelling: identical grouped 5-fold CV, ablation, selection.

* All preprocessing lives inside a scikit-learn ``Pipeline`` so scalers and
  one-hot encoders are fit on training folds only.
* Folds are ``GroupKFold`` on ``Order ID``: lines of the same order share their
  dates, so letting them straddle folds would leak the target.
* Identifiers (Row ID, Order ID, Customer ID), Ship Date and any target-derived
  aggregates are never in a feature matrix.
"""
from __future__ import annotations

import logging
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config
from .features import dist_col
from .stats import cramers_v

log = logging.getLogger(__name__)

FORBIDDEN_FEATURES = {"Ship Date", "Row ID", "Order ID", "Customer ID", "LeadTimeDays",
                      "LeadTimeDaysRaw", "ShiftYears", "Delayed", "ShipModeP75"}

SPECS = {"Literal Spec Baseline": config.LITERAL_SPEC,
         "Counterfactual-Safe Spatial Spec": config.COUNTERFACTUAL_SPEC}


def make_estimators() -> dict[str, Any]:
    return {
        "LinearRegression": LinearRegression(),
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=200, min_samples_leaf=10, max_features=0.5, n_jobs=-1,
            random_state=config.RANDOM_STATE),
        "GradientBoostingRegressor": GradientBoostingRegressor(
            n_estimators=250, learning_rate=0.05, max_depth=3, subsample=0.8,
            random_state=config.RANDOM_STATE),
    }


def build_pipeline(estimator, spec: dict[str, list[str]]) -> Pipeline:
    feats = spec["categorical"] + spec["numeric"]
    leaked = FORBIDDEN_FEATURES & set(feats)
    if leaked:
        raise ValueError(f"leaky features in spec: {leaked}")
    transformers = [("cat", OneHotEncoder(handle_unknown="ignore"), spec["categorical"])]
    if spec["numeric"]:
        transformers.append(("num", StandardScaler(), spec["numeric"]))
    return Pipeline([("pre", ColumnTransformer(transformers)), ("model", estimator)])


def make_folds(df: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    """One fixed list of grouped splits reused by every model and spec."""
    gkf = GroupKFold(n_splits=config.N_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    return list(gkf.split(df, df[config.TARGET], groups=df["Order ID"]))


def _metrics(y, p) -> dict[str, float]:
    return {"RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "MAE": float(mean_absolute_error(y, p)), "R2": float(r2_score(y, p))}


def cross_validate(df, spec, estimator, folds) -> tuple[np.ndarray, list[Pipeline], list[dict]]:
    feats = spec["categorical"] + spec["numeric"]
    X, y = df[feats], df[config.TARGET].values
    oof = np.zeros(len(df))
    models, fold_metrics = [], []
    for i, (tr, te) in enumerate(folds):
        pipe = build_pipeline(clone(estimator), spec)
        pipe.fit(X.iloc[tr], y[tr])
        oof[te] = pipe.predict(X.iloc[te])
        models.append(pipe)
        fold_metrics.append({"fold": i, **_metrics(y[te], oof[te])})
    return oof, models, fold_metrics


def identifiability_check(df: pd.DataFrame) -> dict[str, Any]:
    per_product = df.groupby("Product Name")["Origin Factory"].nunique()
    v = cramers_v(df["Product Name"], df["Origin Factory"])
    return {"products_with_single_factory": int((per_product == 1).sum()),
            "n_products": int(len(per_product)),
            "cramers_v_product_factory": v,
            "verdict": ("Product Name fully determines Origin Factory (Cramer's V = "
                        f"{v:.3f}); a model that keys on Product Name cannot attribute any "
                        "effect to the factory, so it cannot answer 'what if this product "
                        "moved?'. The counterfactual-safe spec drops Product Name and "
                        "represents the factory through DistanceKm plus factory identity.")}


def run_benchmark(df: pd.DataFrame) -> dict[str, Any]:
    folds = make_folds(df)
    y = df[config.TARGET].values
    rows, per_mode, fold_rows = [], [], []
    store: dict[tuple[str, str], dict[str, Any]] = {}

    # Reference baselines (same folds)
    base_oof = np.zeros(len(df))
    mode_oof = np.zeros(len(df))
    for tr, te in folds:
        base_oof[te] = DummyRegressor().fit(np.zeros((len(tr), 1)), y[tr]).predict(
            np.zeros((len(te), 1)))
        mode_means = df.iloc[tr].groupby("Ship Mode")[config.TARGET].mean()
        mode_oof[te] = df.iloc[te]["Ship Mode"].map(mode_means).fillna(y[tr].mean()).values
    rows.append({"Spec": "Reference", "Model": "Global mean (Dummy)", **_metrics(y, base_oof)})
    rows.append({"Spec": "Reference", "Model": "Ship-mode mean", **_metrics(y, mode_oof)})

    for spec_name, spec in SPECS.items():
        for name, est in make_estimators().items():
            oof, models, fm = cross_validate(df, spec, est, folds)
            m = _metrics(y, oof)
            fold_r2 = [f["R2"] for f in fm]
            rows.append({"Spec": spec_name, "Model": name, **m,
                         "R2_fold_std": float(np.std(fold_r2))})
            fold_rows += [{"Spec": spec_name, "Model": name, **f} for f in fm]
            for mode, idx in df.groupby("Ship Mode").indices.items():
                per_mode.append({"Spec": spec_name, "Model": name, "Ship Mode": mode,
                                 "N": len(idx), **_metrics(y[idx], oof[idx])})
            store[(spec_name, name)] = {"oof": oof, "models": models, "metrics": m}
            log.info("%-34s %-26s RMSE=%.3f MAE=%.3f R2=%.3f", spec_name, name,
                     m["RMSE"], m["MAE"], m["R2"])

    bench = pd.DataFrame(rows)
    winner = select_model(bench[bench["Spec"] == "Counterfactual-Safe Spatial Spec"])
    return {"folds": folds, "benchmark": bench, "per_ship_mode": pd.DataFrame(per_mode),
            "fold_metrics": pd.DataFrame(fold_rows), "store": store, "winner": winner}


def select_model(bench: pd.DataFrame) -> dict[str, Any]:
    """Lowest RMSE, but prefer a more interpretable model within tolerance."""
    best_rmse = bench["RMSE"].min()
    ok = bench[bench["RMSE"] <= best_rmse * (1 + config.SELECTION_RMSE_TOLERANCE)].copy()
    ok["interp"] = ok["Model"].map(config.INTERPRETABILITY_RANK)
    pick = ok.sort_values(["interp", "RMSE"]).iloc[0]
    best = bench.sort_values("RMSE").iloc[0]
    gap = pick["RMSE"] / best_rmse - 1
    rationale = (f"{pick['Model']} selected for the counterfactual simulator (OOF RMSE "
                 f"{pick['RMSE']:.3f}, MAE {pick['MAE']:.3f}, R2 {pick['R2']:.3f}). Rule: models "
                 f"within {config.SELECTION_RMSE_TOLERANCE:.0%} of the best OOF RMSE "
                 f"({best_rmse:.3f}, {best['Model']}) are treated as equivalent and the most "
                 "interpretable wins (LinearRegression > GradientBoosting > RandomForest). ")
    lin = bench[bench["Model"] == "LinearRegression"]
    if pick["Model"] != "LinearRegression" and len(lin):
        lr_gap = lin["RMSE"].iloc[0] / best_rmse - 1
        rationale += (f"LinearRegression is {lr_gap:.1%} worse, outside tolerance, so the "
                      f"accuracy edge is kept; interpretability is recovered through held-out "
                      "permutation importance and partial-dependence style counterfactuals.")
    elif gap == 0:
        rationale += "It is also the most accurate model."
    return {"Model": pick["Model"], "Spec": "Counterfactual-Safe Spatial Spec",
            "RMSE": float(pick["RMSE"]), "MAE": float(pick["MAE"]), "R2": float(pick["R2"]),
            "rationale": rationale}


def permutation_importance_oof(df, spec, models, folds, n_repeats=5) -> pd.DataFrame:
    """Column-level permutation importance measured on held-out folds only."""
    feats = spec["categorical"] + spec["numeric"]
    out = []
    for pipe, (_, te) in zip(models, folds):
        r = permutation_importance(pipe, df.iloc[te][feats], df.iloc[te][config.TARGET],
                                   n_repeats=n_repeats, random_state=config.RANDOM_STATE,
                                   scoring="neg_root_mean_squared_error")
        out.append(r.importances_mean)
    imp = np.vstack(out)
    return (pd.DataFrame({"Feature": feats, "RMSE_Increase": imp.mean(0), "Std": imp.std(0)})
            .sort_values("RMSE_Increase", ascending=False).reset_index(drop=True))


def linear_coefficients(pipe: Pipeline) -> pd.DataFrame:
    names = pipe.named_steps["pre"].get_feature_names_out()
    coef = pipe.named_steps["model"].coef_
    return (pd.DataFrame({"Term": names, "Coefficient": coef})
            .assign(Abs=lambda d: d["Coefficient"].abs())
            .sort_values("Abs", ascending=False).drop(columns="Abs").reset_index(drop=True))


def fit_final(df, spec, estimator) -> Pipeline:
    feats = spec["categorical"] + spec["numeric"]
    pipe = build_pipeline(clone(estimator), spec)
    return pipe.fit(df[feats], df[config.TARGET])


def counterfactual_frame(rows: pd.DataFrame, factory: str) -> pd.DataFrame:
    """Same orders, re-sourced from ``factory``: swap origin + distance only."""
    cf = rows.copy()
    cf["Origin Factory"] = factory
    cf["DistanceKm"] = rows[dist_col(factory)].values
    return cf


def predict_with_uncertainty(bundle: dict, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Mean of the full-data model; spread = std across the 5 fold models."""
    feats = bundle["features"]
    point = bundle["final_model"].predict(rows[feats])
    fold_preds = np.vstack([m.predict(rows[feats]) for m in bundle["fold_models"]])
    return point, fold_preds.std(axis=0)


def save_bundle(bundle: dict, path=config.MODEL_BUNDLE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path, compress=3)
    log.info("saved model bundle -> %s", path)


def load_bundle(path=config.MODEL_BUNDLE) -> dict:
    return joblib.load(path)
