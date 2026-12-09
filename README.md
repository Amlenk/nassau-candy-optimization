# Nassau Candy: Factory Reallocation & Shipping Optimization Recommendation System

Author: **Aman Lenka**

**Live app:** https://candyoptimizationamlenk.streamlit.app/

This is an end-to-end decision system for Nassau Candy Distributor. It runs in five steps:

1. Audit the order data.
2. Predict shipping lead time.
3. Simulate moving every product × region slice to each of the 5 factories.
4. Rank the moves with risk flags, using a Speed vs. Profit priority.
5. Serve the results in a Streamlit dashboard and two PDF reports.

```text
nassau-candy-optimization/
├── data/                  Raw CSV + offline postal-centroid lookup (no API calls)
├── src/
│   ├── config.py          Factory coordinates, product→factory map, centroids, assumptions
│   ├── data.py            Loading, schema/date/financial audits, factory join, lead-time handling
│   ├── features.py        Offline geocoding, Haversine distances (actual + 5 counterfactual), features
│   ├── stats.py           Segment KPIs, Kruskal-Wallis/ANOVA, Spearman, Chi-square, signal decomposition
│   ├── model.py           Leak-free grouped 5-fold CV, 2-spec ablation, 3 models, selection, bundle
│   ├── clustering.py      Route-level and Region×Product K-Means (k by silhouette)
│   ├── optimizer.py       Counterfactual simulator, cost model, KPIs, ranking, risk flags
│   └── reporting.py       Figures + research paper and executive summary PDFs
├── tests/test_pipeline.py 32 pytest checks
├── outputs/               metrics_summary.json, recommendations.csv, clusters, benchmarks, …
├── artifacts/             lead_time_model_bundle.joblib (final model + 5 fold models)
├── reports/               Nassau_Candy_Research_Paper.pdf, Nassau_Candy_Executive_Summary.pdf
├── scripts/               build_postal_lookup.py (one-off maintainer script)
├── run_pipeline.py        Runs the whole pipeline with one command
└── app.py                 Streamlit dashboard
```

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate     # Python 3.10+
pip install -r requirements.txt
python run_pipeline.py          # ~40 s: audit → model → clusters → optimiser → PDFs
pytest                          # 32 tests, ~8 s
streamlit run app.py
```

The pipeline runs fully offline with seed 42. `python run_pipeline.py --no-reports` skips the PDFs.

## Key findings (read these before using the numbers)

| # | Finding | How it is handled |
|---|---|---|
| 1 | **Ship dates are shifted.** Raw `Ship Date − Order Date` is 904–1,642 days on *every* row: orders are dated 2024–25 and shipments 2026–30. The values sit at 365·k + 173 days for k ∈ {2,3,4}. | `data.reconstruct_lead_time` removes the whole-year block, leap days and a constant offset. The offset is estimated from the data, not hard-coded. The result is 0–12 days, and it ranks ship modes correctly (Same Day 1 d < First 3 d < Second 4 d < Standard 5 d). The IQR fence then removes 2 rows at 12 days. This is the study's main assumption. |
| 2 | **Ship Mode drives lead time.** Ship Mode alone gives out-of-fold R² 0.627. Distance, factory and region together give R² 0.000 (Spearman ρ between distance and lead time = 0.003). | Results are reported as they came out. The KPIs show lead-time gains near 0%, and each such gain is flagged as *negligible*. The value of reallocation comes from shorter distances and lower freight cost. |
| 3 | **Product Name fully determines factory** (Cramér's V = 1). | Two feature specs are compared (ablation). The counterfactual-safe spec drops Product Name, so the model can respond when a product moves to another factory. |
| 4 | Fizzy Lifting Drinks is "Sugar" in the CSV and "Other" in the supplied mapping. | The difference is logged and the CSV label is kept. Product names are normalised before the join, and the pipeline and tests assert a 100% match. |

**Model.** GradientBoostingRegressor on the counterfactual-safe spec. Out-of-fold scores: RMSE 1.080 days, MAE 0.897, R² 0.641. The linear model is 1.5% worse, which is outside the 1% tolerance that would let interpretability win. Validation uses GroupKFold by Order ID, and all preprocessing is fit inside the folds.

**Recommendations (balanced priority).** Split Wonka Bar production by region between the two chocolate plants:

- Pacific demand → Lot's O' Nuts (AZ)
- Gulf and Atlantic demand → Wicked Choccy's (GA)

At balanced priority the full action list has 14 moves: 10 low-risk and 4 high-risk. Together they cut shipping distance by about 51%. Estimated net profit rises to about 110% of today's level under the default freight assumption, and lead time changes by about 0.2%. The 4 high-risk moves are mostly Interior chocolate into Secret Factory. They carry division-mismatch and capacity flags and should be held.

## Four KPIs

| KPI | Definition |
|---|---|
| Lead Time Reduction (%) | Volume-weighted drop in model-predicted lead time if every recommended move is applied |
| Profit Impact Stability | Scenario net gross profit ÷ today's net gross profit, after assumed freight, transition and mismatch costs |
| Scenario Confidence Score | 0.4 · sample-size term + 0.4 · fold-ensemble stability + 0.2 · division-capability match, unit-weighted |
| Recommendation Coverage | Share of revenue, orders and products in validated slices (≥ 10 orders and confidence ≥ 0.5) |

## Measured vs. assumed

The CSV contains no freight data, so the profit impact rests on these assumptions. You can change each one under **Model & Logistics Cost Assumptions** in the app sidebar, or in `config.DEFAULT_ASSUMPTIONS`:

- Freight: $0.0004 per unit per straight-line mile
- Transition cost: $250 per product move
- Division-mismatch penalty: 15% of gross profit
- Capacity flag: a factory grows past 1.5× its current units

Sales, cost, gross profit, units and destinations are measured.

## Deploy to Streamlit Community Cloud

1. Push this folder to a GitHub repository. Keep `outputs/` and `artifacts/` in the commit, because the app reads those precomputed files.
2. Go to https://share.streamlit.io → **Create app** → pick the repo and branch, and set the main file to `app.py`.
3. Under **Advanced settings**, choose Python 3.11 or newer, then deploy. `requirements.txt` is picked up automatically.

The app makes no Mapbox calls. The `scatter_geo` map loads Plotly's free base map from `cdn.plot.ly` in the viewer's browser.

## Data notes

- Destinations are matched to US ZIP centroids. The bundled `data/postal_centroids.csv` was built once with the offline `zipcodes` package. Canadian FSAs are matched to city centres, with state/province centroids as the fallback.
- Delay flag: a line counts as delayed when its lead time is above the 75th percentile for its ship mode. The flag is used for diagnostics and clustering only.
