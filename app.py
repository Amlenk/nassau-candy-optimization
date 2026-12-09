"""Nassau Candy - Factory Reallocation & Shipping Optimization dashboard.

Reads the precomputed artefacts in outputs/ (run ``python run_pipeline.py``
first). Every ranking, KPI and flag is recomputed live from the row-level
counterfactual table whenever a filter, the Speed-vs-Profit slider or a cost
assumption changes.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import config, optimizer
from src.features import dist_col

st.set_page_config(page_title="Nassau Candy | Factory Optimization", page_icon="🍫",
                   layout="wide")

OUT = config.OUTPUT_DIR
FCOL = config.FACTORY_COLORS
TEMPLATE = "plotly_white"


# --------------------------------------------------------------------------- #
# Data loading (cached)
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def load_json(name: str) -> dict:
    return json.loads((OUT / name).read_text())


@st.cache_data(show_spinner=False)
def load_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(OUT / name)


@st.cache_data(show_spinner=False)
def load_rows() -> pd.DataFrame:
    return pd.read_csv(OUT / "row_counterfactuals.csv.gz")


@st.cache_data(show_spinner=False)
def run_scenario(products: tuple, regions: tuple, modes: tuple, speed: float,
                 assumptions: tuple) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    rows = optimizer.filter_rows(load_rows(), list(products), list(regions), list(modes))
    scen = optimizer.aggregate_scenarios(rows)
    if scen.empty:
        return pd.DataFrame(), {}, pd.DataFrame()
    a = dict(assumptions)
    recs = optimizer.recommend(scen, speed, a)
    return recs, optimizer.compute_kpis(recs), optimizer.factory_workload(recs)


@st.cache_data(show_spinner=False)
def simulate_product(product: str, regions: tuple, modes: tuple, assumptions: tuple) -> pd.DataFrame:
    rows = optimizer.filter_rows(load_rows(), [product], list(regions), list(modes))
    scen = optimizer.aggregate_scenarios(rows, ["Product Name"])
    return optimizer.apply_economics(scen, dict(assumptions)) if len(scen) else scen


if not (OUT / "metrics_summary.json").exists():
    st.error("Precomputed outputs not found. Run `python run_pipeline.py` first.")
    st.stop()

summary = load_json("metrics_summary.json")
audit = load_json("data_audit.json")
rows_all = load_rows()
ALL_PRODUCTS = sorted(rows_all["Product Name"].unique())
ALL_REGIONS = sorted(rows_all["Region"].unique())
ALL_MODES = ["Same Day", "First Class", "Second Class", "Standard Class"]

# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
st.sidebar.title("🍫 Nassau Candy")
st.sidebar.caption("Factory Reallocation & Shipping Optimization")
product_choice = st.sidebar.selectbox("Product", ["All products"] + ALL_PRODUCTS)
region_choice = st.sidebar.multiselect("Region", ALL_REGIONS, default=ALL_REGIONS)
mode_choice = st.sidebar.multiselect("Ship mode", ALL_MODES, default=ALL_MODES)
speed = st.sidebar.slider("Optimization priority: Speed ◀ ▶ Profit", 0.0, 1.0,
                          1 - config.DEFAULT_SPEED_WEIGHT, 0.05,
                          help="0 = rank purely on speed & risk (lead time, distance); "
                               "1 = rank purely on profit impact.")
speed_weight = 1 - speed  # internal weight on speed
top_n_count = st.sidebar.number_input("Top-N recommendations", 3, 50, 10)

D = config.DEFAULT_ASSUMPTIONS
with st.sidebar.expander("Model & Logistics Cost Assumptions (scenario inputs)"):
    st.caption("These are **assumptions**, not measured data. The CSV has no freight costs.")
    a_freight = st.number_input("Freight cost per unit-mile (USD)", 0.0, 0.01,
                                D["freight_cost_per_unit_mile"], 0.0001, format="%.4f")
    a_trans = st.number_input("Transition / retooling cost per product move (USD)", 0.0,
                              100000.0, D["transition_cost_per_move"], 50.0)
    a_pen = st.slider("Division-mismatch penalty (% of slice gross profit)", 0.0, 0.5,
                      D["division_mismatch_penalty_pct"], 0.01)
    a_cap = st.slider("Capacity growth limit (x current units)", 1.0, 3.0,
                      D["capacity_growth_limit"], 0.1)
    a_gain = st.number_input("Material lead-time gain threshold (days)", 0.0, 2.0,
                             D["min_material_gain_days"], 0.05)
    a_conf = st.slider("Minimum scenario confidence", 0.0, 1.0, D["min_confidence"], 0.05)
    a_n = st.number_input("Minimum orders per slice (validation)", 1, 100,
                          int(D["min_slice_orders"]))
assumptions = (("freight_cost_per_unit_mile", a_freight), ("transition_cost_per_move", a_trans),
               ("division_mismatch_penalty_pct", a_pen), ("capacity_growth_limit", a_cap),
               ("min_material_gain_days", a_gain), ("min_confidence", a_conf),
               ("min_slice_orders", a_n))

products = tuple(ALL_PRODUCTS if product_choice == "All products" else [product_choice])
regions = tuple(region_choice or ALL_REGIONS)
modes = tuple(mode_choice or ALL_MODES)
recs, kpis, workload = run_scenario(products, regions, modes, speed_weight, assumptions)

st.sidebar.divider()
st.sidebar.caption(f"Model: **{summary['model']['Model']}** (counterfactual-safe spec) · "
                   f"OOF R² {summary['model']['R2']:.3f} · RMSE {summary['model']['RMSE']:.2f} d")

# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #
st.title("Factory Reallocation & Shipping Optimization")
scope_txt = (f"{product_choice} · {len(regions)} region(s) · {len(modes)} ship mode(s) · "
             f"speed weight {speed_weight:.2f}")
st.caption(f"Scope: {scope_txt}")

if recs.empty:
    st.warning("No orders match the current filters.")
    st.stop()

tabs = st.tabs(["📊 Executive Overview", "🏭 Factory Simulator", "🔀 What-If Analysis",
                "✅ Recommendations", "⚠️ Risk & Impact"])


def fmt_pct(x, d=1):
    return f"{x:.{d}f}%"


# =========================================================================== #
# 1. Executive overview
# =========================================================================== #
with tabs[0]:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Lead Time Reduction", fmt_pct(kpis["lead_time_reduction_pct"], 2),
              f"{kpis['lead_time_reduction_days']:+.3f} days/unit", delta_color="off",
              help="Volume-weighted reduction in model-predicted lead time if all "
                   "recommended reassignments in scope are applied.")
    c2.metric("Profit Impact Stability", fmt_pct(kpis["profit_impact_stability_pct"]),
              f"${kpis['profit_delta_usd']:,.0f} net vs. today", delta_color="off",
              help="Scenario net gross profit (after assumed freight, transition and "
                   "mismatch costs) as % of today's net gross profit. ≥100% = no erosion.")
    c3.metric("Scenario Confidence", f"{kpis['scenario_confidence']:.2f}",
              f"{kpis['reassignments']} moves · {kpis['high_risk_reassignments']} high-risk",
              delta_color="off",
              help="Unit-weighted 0-1 score: sample size (40%), fold-ensemble stability "
                   "(40%), division capability match (20%).")
    c4.metric("Recommendation Coverage", fmt_pct(kpis["coverage_revenue_pct"]),
              f"{fmt_pct(kpis['coverage_orders_pct'])} orders · "
              f"{fmt_pct(kpis['coverage_products_pct'], 0)} products", delta_color="off",
              help="Share of revenue / orders / products in slices with a validated "
                   "recommendation (enough orders and confidence).")

    st.info(f"**Empirical finding.** {summary['signal']['verdict']} "
            f"Recommended moves still cut average shipping distance by "
            f"**{kpis['distance_reduction_pct']:.1f}%**, which is where the freight-cost "
            f"and risk value comes from.", icon="🔎")

    st.subheader("Network map: factories, customers and slow corridors")
    rc = load_csv("route_clusters.csv")
    slow_labels = [l for l in rc["ClusterLabel"].unique()
                   if any(w in l.lower() for w in ["slow", "delay", "volatile"])]
    rows_f = optimizer.filter_rows(rows_all, list(products), list(regions), list(modes))
    city = (rows_f.groupby(["City", "State/Province", "DestLat", "DestLon"], as_index=False)
            .agg(Units=("Units", "sum"), Orders=("Order ID", "nunique")))
    fig = go.Figure()
    fig.add_trace(go.Scattergeo(lat=city["DestLat"], lon=city["DestLon"], mode="markers",
                                marker=dict(size=np.clip(np.sqrt(city["Units"]) * 1.2, 3, 20),
                                            color="#9c9c9c", opacity=0.45,
                                            line=dict(width=0)),
                                text=city["City"] + ", " + city["State/Province"] +
                                "<br>Units: " + city["Units"].astype(str),
                                hoverinfo="text", name="Customer cities"))
    slow = rc[rc["ClusterLabel"].isin(slow_labels)]
    slow = slow[slow["Origin Factory"].isin(rows_f["Origin Factory"].unique())]
    st_lat = {k: v[0] for k, v in config.STATE_CENTROIDS.items()}
    st_lon = {k: v[1] for k, v in config.STATE_CENTROIDS.items()}
    first = True
    for _, r in slow.iterrows():
        f_lat, f_lon = config.FACTORIES[r["Origin Factory"]]
        fig.add_trace(go.Scattergeo(
            lat=[f_lat, st_lat[r["State/Province"]]], lon=[f_lon, st_lon[r["State/Province"]]],
            mode="lines", line=dict(width=1.5, color="#dc3c3d"), opacity=0.6,
            name="Slow / delay-prone corridor", showlegend=first, legendgroup="slow",
            hoverinfo="text",
            text=f"{r['Route']}<br>{r['ClusterLabel']}<br>Delay rate {r['DelayRate']:.0%}"))
        first = False
    for f, (lat, lon) in config.FACTORIES.items():
        fig.add_trace(go.Scattergeo(lat=[lat], lon=[lon], mode="markers+text", text=[f],
                                    textposition="top center",
                                    marker=dict(size=16, color=FCOL[f], symbol="square",
                                                line=dict(width=2, color="white")),
                                    name=f, hoverinfo="text"))
    fig.update_geos(scope="north america", showland=True, landcolor="#f7f7f7",
                    showcountries=True, countrycolor="#c2c2c2", showsubunits=True,
                    subunitcolor="#e0e0e0", lataxis_range=[22, 58], lonaxis_range=[-128, -55])
    fig.update_layout(height=520, margin=dict(l=0, r=0, t=10, b=0), template=TEMPLATE,
                      legend=dict(orientation="h", y=-0.05))
    st.plotly_chart(fig, width="stretch")
    st.caption(f"Red lines: routes in the clusters {', '.join(slow_labels) or 'none'} "
               "(ship-mode-adjusted). Grey dots: customer cities sized by units.")

    st.subheader("Model benchmark & ablation (5-fold grouped CV, identical splits)")
    bench = load_csv("model_benchmark.csv")
    st.dataframe(bench.style.format({"RMSE": "{:.3f}", "MAE": "{:.3f}", "R2": "{:.3f}",
                                     "R2_fold_std": "{:.4f}"}, na_rep="–"),
                 width="stretch", hide_index=True)
    st.caption(summary["model"]["rationale"])
    st.caption("Ablation: " + summary["identifiability"]["verdict"])


# =========================================================================== #
# 2. Factory optimization simulator
# =========================================================================== #
with tabs[1]:
    default_prod = product_choice if product_choice != "All products" else ALL_PRODUCTS[
        int(np.argmax([rows_all.loc[rows_all["Product Name"] == p, "Sales"].sum()
                       for p in ALL_PRODUCTS]))]
    sim_prod = st.selectbox("Product to simulate", ALL_PRODUCTS,
                            index=ALL_PRODUCTS.index(default_prod))
    sim = simulate_product(sim_prod, regions, modes, assumptions)
    if sim.empty:
        st.warning("No orders for this product with the current region / ship-mode filters.")
    else:
        cur_f = sim["CurrentFactory"].iloc[0]
        st.markdown(f"**{sim_prod}** · currently made at **{cur_f}** · "
                    f"{int(sim['Orders'].iloc[0])} orders, {int(sim['Units'].iloc[0])} units, "
                    f"${sim['Sales'].iloc[0]:,.0f} revenue in scope")
        sim = sim.assign(Label=np.where(sim["IsCurrent"], sim["Candidate"] + " (current)",
                                        sim["Candidate"]))
        g1, g2 = st.columns(2)
        fig = px.bar(sim, x="Candidate", y="PredLeadCandidate", color="Candidate",
                     color_discrete_map=FCOL, error_y=1.96 * sim["PredSD"],
                     labels={"PredLeadCandidate": "Predicted lead time (days)", "Candidate": ""},
                     title="Predicted lead time (±1.96 × fold-ensemble SD)", template=TEMPLATE)
        fig.update_layout(showlegend=False, height=360)
        g1.plotly_chart(fig, width="stretch")
        fig = px.bar(sim, x="Candidate", y="DistCandidateKm", color="Candidate",
                     color_discrete_map=FCOL, template=TEMPLATE,
                     labels={"DistCandidateKm": "Avg shipping distance (km, unit-weighted)",
                             "Candidate": ""}, title="Shipping distance to historical customers")
        fig.update_layout(showlegend=False, height=360)
        g2.plotly_chart(fig, width="stretch")
        g3, g4 = st.columns(2)
        fig = px.bar(sim, x="Candidate", y="ProfitDelta", color="Candidate",
                     color_discrete_map=FCOL, template=TEMPLATE,
                     labels={"ProfitDelta": "Estimated profit impact vs today (USD)",
                             "Candidate": ""}, title="Estimated profit impact (assumption-driven)")
        fig.add_hline(y=0, line_color="#c2c2c2")
        fig.update_layout(showlegend=False, height=360)
        g3.plotly_chart(fig, width="stretch")
        fig = px.bar(sim, x="Candidate", y="Confidence", color="Candidate",
                     color_discrete_map=FCOL, template=TEMPLATE, range_y=[0, 1],
                     labels={"Confidence": "Scenario confidence (0-1)", "Candidate": ""},
                     title="Scenario confidence")
        fig.update_layout(showlegend=False, height=360)
        g4.plotly_chart(fig, width="stretch")
        show = sim[["Label", "PredLeadCandidate", "LeadGainDays", "DistCandidateKm",
                    "DistanceReductionPct", "FreightSaving", "TransitionCost", "MismatchPenalty",
                    "ProfitDelta", "CapabilityMatch", "Confidence"]].rename(columns={
                        "Label": "Factory", "PredLeadCandidate": "Pred. lead (d)",
                        "LeadGainDays": "Lead gain (d)", "DistCandidateKm": "Distance (km)",
                        "DistanceReductionPct": "Distance cut", "FreightSaving": "Freight saving $",
                        "TransitionCost": "Transition $", "MismatchPenalty": "Mismatch $",
                        "ProfitDelta": "Profit impact $", "CapabilityMatch": "Division fit"})
        st.dataframe(show.style.format({"Pred. lead (d)": "{:.2f}", "Lead gain (d)": "{:+.3f}",
                                        "Distance (km)": "{:,.0f}", "Distance cut": "{:.1%}",
                                        "Freight saving $": "{:,.0f}", "Transition $": "{:,.0f}",
                                        "Mismatch $": "{:,.0f}", "Profit impact $": "{:,.0f}",
                                        "Confidence": "{:.2f}"}),
                     width="stretch", hide_index=True)
        st.caption("Measured: orders, units, revenue, destinations. Model-predicted: lead time. "
                   "Assumed (sidebar): freight, transition and mismatch costs.")


# =========================================================================== #
# 3. What-if scenario analysis
# =========================================================================== #
with tabs[2]:
    st.subheader("Current vs recommended assignment")
    comp = recs.assign(
        DistW_cur=recs["DistCurrentKm"] * recs["Units"],
        DistW_new=recs["DistCandidateKm"] * recs["Units"],
        LtW_cur=recs["PredLeadCurrent"] * recs["Units"],
        LtW_new=recs["PredLeadCandidate"] * recs["Units"])
    by = st.radio("Compare by", ["Region", "Product Name"], horizontal=True)
    agg = comp.groupby(by).agg(Units=("Units", "sum"), DistW_cur=("DistW_cur", "sum"),
                               DistW_new=("DistW_new", "sum"), LtW_cur=("LtW_cur", "sum"),
                               LtW_new=("LtW_new", "sum")).reset_index()
    long_d = pd.DataFrame({by: list(agg[by]) * 2,
                           "Scenario": ["Current"] * len(agg) + ["Recommended"] * len(agg),
                           "Distance": list(agg["DistW_cur"] / agg["Units"]) +
                           list(agg["DistW_new"] / agg["Units"]),
                           "LeadTime": list(agg["LtW_cur"] / agg["Units"]) +
                           list(agg["LtW_new"] / agg["Units"])})
    w1, w2 = st.columns(2)
    cmap = {"Current": "#9c9c9c", "Recommended": "#257de0"}
    fig = px.bar(long_d, x=by, y="Distance", color="Scenario", barmode="group",
                 color_discrete_map=cmap, template=TEMPLATE,
                 labels={"Distance": "Avg shipping distance (km)"}, title="Shipping distance")
    fig.update_layout(height=400, legend=dict(orientation="h", y=1.12, title_text=""))
    w1.plotly_chart(fig, width="stretch")
    fig = px.bar(long_d, x=by, y="LeadTime", color="Scenario", barmode="group",
                 color_discrete_map=cmap, template=TEMPLATE,
                 labels={"LeadTime": "Predicted lead time (days)"}, title="Predicted lead time")
    fig.update_layout(height=400, legend=dict(orientation="h", y=1.12, title_text=""))
    w2.plotly_chart(fig, width="stretch")

    st.subheader("Route-level clusters (factory → state)")
    rc = load_csv("route_clusters.csv")
    rc = rc[rc["Region"].isin(regions)]
    cluster_palette = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
    fig = px.scatter(rc, x="AvgDistanceKm", y="AdjLeadDelta", size="Orders", color="ClusterLabel",
                     hover_name="Route", template=TEMPLATE,
                     color_discrete_sequence=cluster_palette,
                     category_orders={"ClusterLabel": sorted(rc["ClusterLabel"].unique())},
                     hover_data={"DelayRate": ":.0%", "StdLeadTime": ":.2f", "Orders": True},
                     labels={"AvgDistanceKm": "Avg distance (km)",
                             "AdjLeadDelta": "Lead time vs ship-mode norm (days)",
                             "ClusterLabel": "Cluster"})
    fig.add_hline(y=0, line_color="#c2c2c2")
    fig.update_layout(height=450)
    st.plotly_chart(fig, width="stretch")
    st.dataframe(load_csv("route_cluster_profile.csv").round(3), width="stretch",
                 hide_index=True)

    st.subheader("Region × Product clusters (cells with ≥ 10 orders)")
    pc = load_csv("region_product_clusters.csv")
    pc = pc[pc["Region"].isin(regions)]
    heat = pc.pivot_table(index="Product Name", columns="Region", values="DelayRate")
    fig = px.imshow(heat, color_continuous_scale=["#cce3fd", "#257de0", "#0e3d7e"],
                    aspect="auto", text_auto=".0%", template=TEMPLATE,
                    labels={"color": "Delay rate"}, title="Delay rate by region × product")
    fig.update_layout(height=420)
    st.plotly_chart(fig, width="stretch")
    st.dataframe(pc[["Region", "Product Name", "Orders", "AdjLeadDelta", "DelayRate",
                     "GrossMarginPct", "GrossProfit", "ClusterLabel"]]
                 .sort_values(["ClusterLabel", "Orders"], ascending=[True, False]).round(3),
                 width="stretch", hide_index=True)
    st.caption(f"{summary['clustering']['cell_low_volume']} low-volume region × product cells "
               "(< 10 orders) are excluded from clustering and listed in "
               "outputs/region_product_low_volume.csv.")


# =========================================================================== #
# 4. Recommendation dashboard
# =========================================================================== #
with tabs[3]:
    top = optimizer.top_n(recs, int(top_n_count))
    st.subheader(f"Top {len(top)} factory reassignment recommendations")
    if top.empty:
        st.info("No reassignment beats the current assignment under these settings.")
    else:
        s1, s2, s3 = st.columns(3)
        s1.metric("Distance cut on moved volume",
                  fmt_pct((1 - (top["DistCandidateKm"] * top["Units"]).sum() /
                           (top["DistCurrentKm"] * top["Units"]).sum()) * 100))
        s2.metric("Est. freight saving (Top-N)", f"${top['FreightSaving'].sum():,.0f}")
        s3.metric("Net profit impact (Top-N)", f"${top['ProfitDelta'].sum():,.0f}")
        view = top[["Product Name", "Region", "CurrentFactory", "RecommendedFactory", "Orders",
                    "LeadGainDays", "DistanceReductionPct", "ProfitDelta", "Confidence",
                    "ScoreGain", "RiskLevel", "RiskFlags"]]
        st.dataframe(view.style.format({"LeadGainDays": "{:+.3f}", "DistanceReductionPct": "{:.1%}",
                                        "ProfitDelta": "${:,.0f}", "Confidence": "{:.2f}",
                                        "ScoreGain": "{:.3f}"}),
                     width="stretch", hide_index=True)
    st.download_button("⬇️ Download full action list (CSV)",
                       recs[optimizer.ACTION_COLUMNS + ["Action"]].to_csv(index=False),
                       file_name="nassau_candy_reassignment_actions.csv", mime="text/csv")

    st.subheader("Factory workload redistribution (units)")
    wl = workload.melt(id_vars="Factory", value_vars=["UnitsBefore", "UnitsAfter"],
                       var_name="Scenario", value_name="Units")
    wl["Scenario"] = wl["Scenario"].map({"UnitsBefore": "Current", "UnitsAfter": "Recommended"})
    fig = px.bar(wl, x="Factory", y="Units", color="Scenario", barmode="group",
                 color_discrete_map=cmap, template=TEMPLATE)
    fig.update_layout(height=380, legend=dict(orientation="h", y=1.12, title_text=""))
    st.plotly_chart(fig, width="stretch")


# =========================================================================== #
# 5. Risk & impact panel
# =========================================================================== #
with tabs[4]:
    moved = recs[recs["Action"] == "Reassign"]
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Negative profit impact", int(moved["FlagNegativeProfit"].sum()))
    r2.metric("Division mismatch", int(moved["FlagDivisionMismatch"].sum()))
    r3.metric("Capacity concentration", int(moved["FlagCapacity"].sum()))
    r4.metric("Low confidence", int(moved["FlagLowConfidence"].sum()))

    st.subheader("Profit impact alerts")
    neg = moved[moved["FlagNegativeProfit"]]
    if neg.empty:
        st.success("✅ No recommended move reduces estimated net profit.")
    for _, r in neg.iterrows():
        st.error(f"⛔ **{r['Product Name']} · {r['Region']}**: {r['CurrentFactory']} → "
                 f"{r['RecommendedFactory']} lowers estimated net profit by "
                 f"${-r['ProfitDelta']:,.0f} (freight saving ${r['FreightSaving']:,.0f}, "
                 f"transition ${r['TransitionCost']:,.0f}, mismatch ${r['MismatchPenalty']:,.0f}).")

    st.subheader("High-risk reassignment warnings")
    risky = moved[moved["RiskFlags"] != ""]
    if risky.empty:
        st.success("✅ No risk flags on recommended moves.")
    for _, r in risky.sort_values("RiskLevel").iterrows():
        icon = "🔴" if r["RiskLevel"] == "High" else ("🟠" if r["RiskLevel"] == "Medium" else "🟡")
        st.warning(f"{icon} **{r['RiskLevel']}** · {r['Product Name']} · {r['Region']} "
                   f"({r['CurrentFactory']} → {r['RecommendedFactory']}): {r['RiskFlags']}")

    st.subheader("Methodology & assumptions")
    lt = summary["lead_time_handling"]
    st.markdown(f"""
**Data audit.** {audit['schema']['rows']:,} order lines, 0 missing values, 0 duplicates;
dates verified as DD-MM-YYYY; `Gross Profit = Sales − Cost` holds on every row;
100% of rows mapped to a factory after key normalisation.

**Lead-time target.** Raw `Ship Date − Order Date` is {lt['raw_range_days'][0]}–{lt['raw_range_days'][1]}
days on *every* row (a systematic 2–4-year date shift). The pipeline removes the whole-year
block, leap days and a constant {lt['calendar_offset_days']}-day offset, giving
{lt['reconstructed_range_days'][0]}–{lt['reconstructed_range_days'][1]} days, which orders
ship modes correctly (Same Day < First < Second < Standard). {lt['outliers_removed']} rows removed by the IQR fence.

**Model.** {summary['model']['Model']} on the counterfactual-safe spec
(Origin Factory, DistanceKm, Region, State/Province, Ship Mode, Division, Units, OrderMonth),
5-fold GroupKFold by Order ID, preprocessing fit inside folds. Uncertainty = SD across the 5 fold models.
Marginal effect of +1,000 km: {summary['model']['marginal_effect_days_per_1000km']:+.3f} days.

**Ranking.** Score = w·½(LeadTimeReduction + RiskReduction) + (1−w)·ProfitImpact, each min-max
normalised; a slice is reassigned only if its best candidate beats the current factory.
""")
    meas = pd.DataFrame([
        ["Sales, Units, Cost, Gross Profit", "Measured (CSV)"],
        ["Customer destination (ZIP / FSA centroid)", "Measured (offline lookup)"],
        ["Shipping distance (Haversine)", "Derived from measured coordinates"],
        ["Lead time (reconstructed)", "Derived; reconstruction is an assumption"],
        ["Counterfactual lead time", "Model prediction"],
        [f"Freight cost ${a_freight:.4f}/unit-mile", "Assumption (sidebar)"],
        [f"Transition cost ${a_trans:,.0f}/product move", "Assumption (sidebar)"],
        [f"Division-mismatch penalty {a_pen:.0%} of GP", "Assumption (sidebar)"],
        [f"Capacity growth limit {a_cap:.1f}×", "Assumption (sidebar)"],
    ], columns=["Quantity", "Status"])
    st.dataframe(meas, width="stretch", hide_index=True)
    st.caption("Factory capabilities are inferred from the divisions each factory makes today: "
               + "; ".join(f"{f}: {', '.join(sorted(c))}" for f, c in
                           config.FACTORY_CAPABILITIES.items()))
