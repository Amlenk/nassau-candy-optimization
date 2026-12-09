"""Automated verification of the Nassau Candy pipeline (run: ``pytest``)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from src import clustering, config, data, features, model, optimizer, stats


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="session")
def raw():
    return data.load_raw()


@pytest.fixture(scope="session")
def cleaned():
    return data.load_and_clean()


@pytest.fixture(scope="session")
def feat(cleaned):
    df, _ = cleaned
    out, audit = features.build_features(df)
    return out, audit


@pytest.fixture(scope="session")
def bundle(feat):
    """Fast linear bundle (same interface as the production bundle)."""
    df, _ = feat
    spec = config.COUNTERFACTUAL_SPEC
    folds = model.make_folds(df)
    _, fold_models, _ = model.cross_validate(df, spec, LinearRegression(), folds)
    return {"final_model": model.fit_final(df, spec, LinearRegression()),
            "fold_models": fold_models, "features": spec["categorical"] + spec["numeric"]}


@pytest.fixture(scope="session")
def sim_rows(feat, bundle):
    return optimizer.simulate_rows(feat[0], bundle)


@pytest.fixture(scope="session")
def scenarios(sim_rows):
    return optimizer.aggregate_scenarios(sim_rows)


# --------------------------------------------------------------------------- #
# Data audit
# --------------------------------------------------------------------------- #
def test_schema_has_expected_18_columns(raw):
    assert list(raw.columns) == config.EXPECTED_COLUMNS
    assert raw.shape[1] == 18


def test_no_missing_values_or_duplicates(raw):
    a = data.audit_schema(raw)
    assert a["total_missing_values"] == 0
    assert a["duplicate_rows"] == 0
    assert a["row_id_is_unique_line_key"]


def test_dates_are_unambiguously_day_first(raw):
    a = data.audit_date_formats(raw)
    for col in config.DATE_COLUMNS:
        assert a[col]["verdict"].startswith("DD-MM-YYYY")
        assert a[col]["max_field2"] <= 12 < a[col]["max_field1"]


def test_date_parsing_produces_no_nat(raw):
    _, nat = data.parse_dates(raw)
    assert nat == {"Order Date": 0, "Ship Date": 0}


def test_gross_profit_identity_holds(raw):
    a = data.audit_financials(raw)
    assert a["rows_violating_identity"] == 0
    assert a["rows_units_le_0"] == 0 and a["rows_sales_le_0"] == 0


def test_normalize_key_handles_hyphen_spacing():
    assert data.normalize_key("Wonka Bar -Scrumdiddlyumptious") == \
        data.normalize_key("Wonka Bar - Scrumdiddlyumptious")
    assert data.normalize_key("  Laffy   Taffy ") == "laffy taffy"


def test_factory_join_is_100_percent(cleaned):
    df, audit = cleaned
    assert audit["factory_join"]["unmapped_rows"] == 0
    assert audit["factory_join"]["match_rate"] == 1.0
    assert df["Origin Factory"].notna().all()


def test_each_product_maps_to_its_reference_factory(cleaned):
    df, _ = cleaned
    ref = {data.normalize_key(p): f for _, p, f in config.PRODUCT_FACTORY_TABLE}
    got = df.groupby("ProductKey")["Origin Factory"].unique()
    assert len(got) == 15
    for key, facs in got.items():
        assert list(facs) == [ref[key]]


def test_raw_lead_time_artifact_is_detected(cleaned):
    _, audit = cleaned
    lt = audit["lead_time"]
    assert lt["raw_lead_time_days"]["rows_over_365"] == audit["schema"]["rows"]
    assert set(lt["shift_years_distribution"]) <= {2, 3, 4}


def test_reconstructed_lead_time_is_plausible_and_orders_ship_modes(cleaned):
    df, audit = cleaned
    assert df["LeadTimeDays"].between(0, config.LEAD_TIME_MAX_DAYS_DOMAIN).all()
    assert audit["lead_time"]["ship_mode_ordering_validates"]
    med = df.groupby("Ship Mode")["LeadTimeDays"].median()
    assert med["Same Day"] < med["Standard Class"]


def test_outlier_removal_is_logged_and_consistent(cleaned):
    df, audit = cleaned
    o = audit["outliers"]
    assert o["rows_after"] == audit["schema"]["rows"] - o["rows_removed_total"] == len(df)
    assert o["rows_removed_total"] == (o["rows_removed_negative"] + o["rows_removed_domain_bound"]
                                       + o["rows_removed_iqr"])


# --------------------------------------------------------------------------- #
# Features
# --------------------------------------------------------------------------- #
def test_haversine_known_distances():
    assert features.haversine_km(40.7128, -74.0060, 40.7128, -74.0060) == pytest.approx(0)
    nyc_la = features.haversine_km(40.7128, -74.0060, 34.0522, -118.2437)
    assert nyc_la == pytest.approx(3936, rel=0.01)


def test_all_destinations_geocoded_offline(feat):
    df, audit = feat
    assert audit["geocoding"]["rows_unresolved"] == 0
    assert audit["geocoding"]["external_api_calls"] == 0
    assert df["DestLat"].between(24, 62).all() and df["DestLon"].between(-130, -50).all()


def test_distance_matches_origin_counterfactual_column(feat):
    df, _ = feat
    own = np.array([df.at[i, features.dist_col(f)] for i, f in zip(df.index, df["Origin Factory"])])
    assert np.allclose(own, df["DistanceKm"])
    assert (df["DistanceKm"] >= df["NearestDistanceKm"] - 1e-9).all()


def test_financial_features_and_safe_divide(feat):
    df, _ = feat
    assert np.allclose(df["UnitPrice"] * df["Units"], df["Sales"])
    assert np.allclose(df["GrossMarginPct"], df["Gross Profit"] / df["Sales"])
    assert features.safe_divide([1.0, 2.0], [0.0, 4.0]).tolist() == [0.0, 0.5]


def test_route_identifiers(feat):
    df, _ = feat
    assert (df["RouteRegion"] == df["Origin Factory"] + " -> " + df["Region"]).all()
    assert df["OrderMonth"].between(1, 12).all()


# --------------------------------------------------------------------------- #
# Statistics & modelling
# --------------------------------------------------------------------------- #
def test_ship_mode_dominates_lead_time_signal(feat):
    df, _ = feat
    sig = stats.signal_decomposition(df).set_index("Spec")["OOF_R2"]
    assert sig["Ship Mode only"] > 0.5
    assert sig["Distance + Factory + Region"] < 0.05


def test_product_fully_determines_factory(feat):
    ident = model.identifiability_check(feat[0])
    assert ident["cramers_v_product_factory"] == pytest.approx(1.0)
    assert ident["products_with_single_factory"] == 15


def test_specs_exclude_leaky_columns():
    for spec in model.SPECS.values():
        assert not (model.FORBIDDEN_FEATURES & set(spec["categorical"] + spec["numeric"]))
    with pytest.raises(ValueError):
        model.build_pipeline(LinearRegression(), {"categorical": ["Order ID"], "numeric": []})


def test_folds_are_grouped_by_order_and_deterministic(feat):
    df, _ = feat
    f1, f2 = model.make_folds(df), model.make_folds(df)
    assert len(f1) == config.N_FOLDS
    for (tr, te), (tr2, te2) in zip(f1, f2):
        assert np.array_equal(te, te2)
        assert not set(df["Order ID"].iloc[tr]) & set(df["Order ID"].iloc[te])


def test_pipeline_handles_unseen_categories(feat):
    df, _ = feat
    spec = config.COUNTERFACTUAL_SPEC
    pipe = model.fit_final(df.head(2000), spec, LinearRegression())
    probe = df.head(3).copy()
    probe["State/Province"] = "Atlantis"
    assert np.isfinite(pipe.predict(probe[spec["categorical"] + spec["numeric"]])).all()


def test_model_selection_prefers_interpretable_within_tolerance():
    bench = pd.DataFrame({"Model": ["LinearRegression", "RandomForestRegressor"],
                          "RMSE": [1.005, 1.000], "MAE": [0.9, 0.9], "R2": [0.6, 0.6]})
    assert model.select_model(bench)["Model"] == "LinearRegression"
    bench.loc[0, "RMSE"] = 1.2
    assert model.select_model(bench)["Model"] == "RandomForestRegressor"


# --------------------------------------------------------------------------- #
# Optimiser
# --------------------------------------------------------------------------- #
def test_counterfactual_frame_swaps_only_factory_and_distance(feat):
    df, _ = feat
    rows = df.head(50)
    cf = model.counterfactual_frame(rows, "Sugar Shack")
    assert (cf["Origin Factory"] == "Sugar Shack").all()
    assert np.allclose(cf["DistanceKm"], rows[features.dist_col("Sugar Shack")])
    same = [c for c in rows.columns if c not in ("Origin Factory", "DistanceKm")]
    pd.testing.assert_frame_equal(cf[same], rows[same])


def test_simulated_current_factory_reproduces_factual_prediction(sim_rows):
    cur = [sim_rows.at[i, optimizer.pred_col(f)] for i, f in
           zip(sim_rows.index, sim_rows["Origin Factory"])]
    assert np.allclose(cur, sim_rows["PredLT__current"])


def test_economics_current_candidate_is_neutral(scenarios):
    s = optimizer.apply_economics(scenarios)
    cur = s[s["IsCurrent"]]
    assert np.allclose(cur["ProfitDelta"], 0) and np.allclose(cur["TransitionCost"], 0)
    assert np.allclose(cur["LeadGainDays"], 0)
    assert s["Confidence"].between(0, 1).all()


def test_division_mismatch_penalised(scenarios):
    s = optimizer.apply_economics(scenarios)
    choc_to_sugar = s[(s["Division"] == "Chocolate") & (s["Candidate"] == "Sugar Shack")]
    assert len(choc_to_sugar) and (~choc_to_sugar["CapabilityMatch"]).all()
    assert (choc_to_sugar["MismatchPenalty"] > 0).all()


def test_recommend_one_row_per_slice_and_flags(scenarios):
    recs = optimizer.recommend(scenarios, 0.5)
    assert not recs.duplicated(["Product Name", "Region"]).any()
    assert len(recs) == scenarios.groupby(["Product Name", "Region"]).ngroups
    moved = recs[recs["Action"] == "Reassign"]
    assert (moved["ScoreGain"] > 0).all()
    assert (moved["RecommendedFactory"] != moved["CurrentFactory"]).all()
    assert (moved.loc[moved["ProfitDelta"] < 0, "FlagNegativeProfit"]).all()


def test_profit_only_weight_never_recommends_loss_making_moves(scenarios):
    recs = optimizer.recommend(scenarios, speed_weight=0.0)
    moved = recs[recs["Action"] == "Reassign"]
    assert (moved["ProfitDelta"] >= 0).all()


def test_kpis_are_in_valid_ranges(scenarios):
    k = optimizer.compute_kpis(optimizer.recommend(scenarios, 0.5))
    assert 0 <= k["coverage_revenue_pct"] <= 100
    assert 0 <= k["coverage_products_pct"] <= 100
    assert 0 <= k["scenario_confidence"] <= 1
    assert k["profit_impact_stability_pct"] > 0
    assert -100 < k["lead_time_reduction_pct"] < 100


def test_workload_conserves_units(scenarios):
    wl = optimizer.factory_workload(optimizer.recommend(scenarios, 1.0))
    assert wl["UnitsBefore"].sum() == pytest.approx(wl["UnitsAfter"].sum())


# --------------------------------------------------------------------------- #
# Clustering
# --------------------------------------------------------------------------- #
def test_clustering_two_levels(feat):
    df, _ = feat
    rc = clustering.route_clusters(df)
    pc = clustering.region_product_clusters(df)
    for res in (rc, pc):
        assert res["k"] in config.K_CANDIDATES
        assert (res["table"]["Orders"] >= config.MIN_CELL_ORDERS).all()
        assert res["table"]["ClusterLabel"].str.len().gt(0).all()
        assert (res["low_volume"]["Orders"] < config.MIN_CELL_ORDERS).all()
    total = rc["table"]["Orders"].sum() + rc["low_volume"]["Orders"].sum()
    assert total == df.groupby(["Origin Factory", "State/Province"])["Order ID"].nunique().sum()


# --------------------------------------------------------------------------- #
# Saved artefacts (produced by run_pipeline.py)
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not (config.OUTPUT_DIR / "metrics_summary.json").exists(),
                    reason="run_pipeline.py has not been run")
def test_saved_artifacts_are_complete():
    summary = json.loads((config.OUTPUT_DIR / "metrics_summary.json").read_text())
    for key in ["lead_time_reduction_pct", "profit_impact_stability_pct",
                "scenario_confidence", "coverage_revenue_pct"]:
        assert key in summary["kpis_default"]
    bench = pd.read_csv(config.OUTPUT_DIR / "model_benchmark.csv")
    assert {"LinearRegression", "RandomForestRegressor",
            "GradientBoostingRegressor"} <= set(bench["Model"])
    assert set(bench["Spec"]) >= set(model.SPECS)
    assert config.MODEL_BUNDLE.exists()
    b = model.load_bundle()
    assert len(b["fold_models"]) == config.N_FOLDS
