"""Single-command pipeline: audit -> features -> stats -> models -> clusters ->
optimisation -> artefacts -> (optional) PDF reports.

    python run_pipeline.py            # full run incl. reports
    python run_pipeline.py --no-reports
"""
from __future__ import annotations

import argparse
import json
import logging
import time

import numpy as np
import pandas as pd

from src import clustering, config, data, features, model, optimizer, stats

log = logging.getLogger("pipeline")


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


def write_json(obj, name):
    path = config.OUTPUT_DIR / name
    path.write_text(json.dumps(obj, indent=2, default=_json_default))
    log.info("wrote %s", path.relative_to(config.ROOT))


def write_csv(df: pd.DataFrame, name: str, **kw):
    path = config.OUTPUT_DIR / name
    df.to_csv(path, index=False, **kw)
    log.info("wrote %s (%d rows)", path.relative_to(config.ROOT), len(df))


def marginal_distance_effect(df: pd.DataFrame, bundle: dict, delta_km: float = 1000.0) -> float:
    feats = bundle["features"]
    shifted = df.copy()
    shifted["DistanceKm"] = shifted["DistanceKm"] + delta_km
    m = bundle["final_model"]
    return float(np.mean(m.predict(shifted[feats]) - m.predict(df[feats])))


def sensitivity(scen: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for w in np.round(np.linspace(0, 1, 11), 2):
        for rate in [0.0001, 0.0002, 0.0004, 0.0008]:
            a = {**config.DEFAULT_ASSUMPTIONS, "freight_cost_per_unit_mile": rate}
            k = optimizer.compute_kpis(optimizer.recommend(scen, w, a))
            rows.append({"SpeedWeight": w, "FreightPerUnitMile": rate, **k})
    return pd.DataFrame(rows)


def main(make_reports: bool = True) -> dict:
    t0 = time.time()
    for d in (config.OUTPUT_DIR, config.ARTIFACT_DIR, config.REPORT_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # 1. audit & clean ------------------------------------------------------
    df, audit = data.load_and_clean()
    df, feat_audit = features.build_features(df)
    audit["features"] = feat_audit
    write_json(audit, "data_audit.json")

    # 2. statistics ---------------------------------------------------------
    diag = stats.run_diagnostics(df)
    seg = pd.concat([s.rename(columns={k: "Segment Value"}).assign(Segment=k)
                     for k, s in stats.segment_summaries(df).items()], ignore_index=True)
    write_csv(seg, "segment_summaries.csv")
    write_csv(stats.group_summary(df, ["Origin Factory", "Ship Mode"]), "factory_shipmode_summary.csv")
    for key in ["kruskal", "spearman", "chi_square", "signal", "signal_raw_target"]:
        write_csv(diag[key], f"stats_{key}.csv")

    # 3. models -------------------------------------------------------------
    ident = model.identifiability_check(df)
    bench = model.run_benchmark(df)
    write_csv(bench["benchmark"], "model_benchmark.csv")
    write_csv(bench["per_ship_mode"], "model_errors_by_ship_mode.csv")
    write_csv(bench["fold_metrics"], "model_fold_metrics.csv")
    win = bench["winner"]
    spec = config.COUNTERFACTUAL_SPEC
    est = model.make_estimators()[win["Model"]]
    fold_models = bench["store"][(win["Spec"], win["Model"])]["models"]
    final = model.fit_final(df, spec, est)
    imp = model.permutation_importance_oof(df, spec, fold_models, bench["folds"])
    write_csv(imp, "feature_importance.csv")
    lr_pipe = model.fit_final(df, spec, model.make_estimators()["LinearRegression"])
    write_csv(model.linear_coefficients(lr_pipe), "linear_coefficients.csv")
    oof = bench["store"][(win["Spec"], win["Model"])]["oof"]
    write_csv(df[["Row ID", "Ship Mode", "Origin Factory", "Region", "LeadTimeDays"]]
              .assign(OOF_Prediction=oof), "oof_predictions.csv")
    bundle = {"final_model": final, "fold_models": fold_models,
              "features": spec["categorical"] + spec["numeric"], "spec": spec,
              "model_name": win["Model"], "metrics": win,
              "trained_rows": int(len(df)), "target": config.TARGET}
    model.save_bundle(bundle)

    # 4. clustering ---------------------------------------------------------
    rc = clustering.route_clusters(df)
    pc = clustering.region_product_clusters(df)
    write_csv(rc["table"], "route_clusters.csv")
    write_csv(rc["profile"], "route_cluster_profile.csv")
    write_csv(rc["low_volume"], "route_low_volume.csv")
    write_csv(rc["region_routes"], "route_region_summary.csv")
    write_csv(pc["table"], "region_product_clusters.csv")
    write_csv(pc["profile"], "region_product_cluster_profile.csv")
    write_csv(pc["low_volume"], "region_product_low_volume.csv")

    # 5. optimisation -------------------------------------------------------
    rows = optimizer.simulate_rows(df, bundle)
    write_csv(rows, "row_counterfactuals.csv.gz", compression="gzip")
    scen = optimizer.aggregate_scenarios(rows)
    recs = optimizer.recommend(scen, config.DEFAULT_SPEED_WEIGHT)
    write_csv(optimizer.apply_economics(scen), "scenarios_product_region.csv")
    write_csv(recs[optimizer.ACTION_COLUMNS + ["Action"]], "recommendations.csv")
    write_csv(optimizer.factory_workload(recs), "factory_workload.csv")
    kpis = optimizer.compute_kpis(recs)
    sens = sensitivity(scen)
    write_csv(sens, "sensitivity.csv")
    prod_scen = optimizer.apply_economics(optimizer.aggregate_scenarios(rows, ["Product Name"]))
    write_csv(prod_scen, "scenarios_product.csv")

    summary = {
        "generated_seconds": round(time.time() - t0, 1),
        "rows_modelled": int(len(df)),
        "lead_time_handling": {
            "raw_range_days": [audit["lead_time"]["raw_lead_time_days"]["min"],
                               audit["lead_time"]["raw_lead_time_days"]["max"]],
            "calendar_offset_days": audit["lead_time"]["estimated_calendar_offset_days"],
            "reconstructed_range_days": audit["lead_time"]["reconstructed_range"],
            "ship_mode_ordering_validates": audit["lead_time"]["ship_mode_ordering_validates"],
            "outliers_removed": audit["outliers"]["rows_removed_total"],
        },
        "signal": {"verdict": diag["verdict"], "dominant_driver": diag["dominant_driver"],
                   "oof_r2": dict(zip(diag["signal"]["Spec"], diag["signal"]["OOF_R2"])),
                   "oof_r2_raw_target": dict(zip(diag["signal_raw_target"]["Spec"],
                                                 diag["signal_raw_target"]["OOF_R2"])),
                   "spearman_distance_all": float(diag["spearman"]["SpearmanRho"].iloc[0])},
        "identifiability": ident,
        "model": {**win, "marginal_effect_days_per_1000km": marginal_distance_effect(df, bundle),
                  "benchmark": bench["benchmark"].to_dict("records")},
        "clustering": {"route_k": rc["k"], "route_silhouette": rc["silhouette"],
                       "route_labels": rc["labels"], "cell_k": pc["k"],
                       "cell_silhouette": pc["silhouette"], "cell_labels": pc["labels"],
                       "route_low_volume": int(len(rc["low_volume"])),
                       "cell_low_volume": int(len(pc["low_volume"]))},
        "kpis_default": kpis,
        "default_speed_weight": config.DEFAULT_SPEED_WEIGHT,
        "assumptions_default": config.DEFAULT_ASSUMPTIONS,
    }
    write_json(summary, "metrics_summary.json")

    if make_reports:
        from src import reporting
        reporting.build_all()
    log.info("pipeline finished in %.1fs", time.time() - t0)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-reports", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    main(make_reports=not args.no_reports)
