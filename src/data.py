"""Loading, schema / date / financial audits, factory join and target handling.

Every check records its result in an ``audit`` dict that is persisted to
``outputs/data_audit.json`` so the numbers quoted in the reports and the app are
traceable to code.
"""
from __future__ import annotations

import logging
import re
from typing import Any

import numpy as np
import pandas as pd

from . import config

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Loading & schema
# --------------------------------------------------------------------------- #
def load_raw(path=config.RAW_CSV) -> pd.DataFrame:
    """Read the CSV with every identifier kept as text (no silent coercion)."""
    df = pd.read_csv(path, dtype={"Postal Code": str, "Order ID": str, "Product ID": str})
    log.info("loaded %s rows x %s columns from %s", *df.shape, path)
    return df


def audit_schema(df: pd.DataFrame) -> dict[str, Any]:
    missing_cols = [c for c in config.EXPECTED_COLUMNS if c not in df.columns]
    extra_cols = [c for c in df.columns if c not in config.EXPECTED_COLUMNS]
    order_sizes = df.groupby("Order ID").size()
    audit = {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "missing_columns": missing_cols,
        "extra_columns": extra_cols,
        "missing_values_by_column": {k: int(v) for k, v in df.isna().sum().items() if v},
        "total_missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_row_ids": int(df["Row ID"].duplicated().sum()),
        "unique_order_ids": int(df["Order ID"].nunique()),
        "unique_customers": int(df["Customer ID"].nunique()),
        "row_id_is_unique_line_key": bool(df["Row ID"].is_unique),
        "lines_per_order_distribution": {int(k): int(v) for k, v in
                                         order_sizes.value_counts().sort_index().items()},
        "granularity": "one row = one order line (Order ID x Product); "
                       "Row ID is the unique line key",
        "countries": {k: int(v) for k, v in df["Country/Region"].value_counts().items()},
        "regions": {k: int(v) for k, v in df["Region"].value_counts().items()},
        "ship_modes": {k: int(v) for k, v in df["Ship Mode"].value_counts().items()},
        "divisions": {k: int(v) for k, v in df["Division"].value_counts().items()},
        "n_products": int(df["Product Name"].nunique()),
        "n_states_provinces": int(df["State/Province"].nunique()),
    }
    if missing_cols:
        raise ValueError(f"missing expected columns: {missing_cols}")
    log.info("schema audit: %s rows, %s missing values, %s duplicate rows",
             audit["rows"], audit["total_missing_values"], audit["duplicate_rows"])
    return audit


# --------------------------------------------------------------------------- #
# Dates
# --------------------------------------------------------------------------- #
_DATE_RE = re.compile(r"^(\d{1,2})-(\d{1,2})-(\d{4})$")


def audit_date_formats(df: pd.DataFrame) -> dict[str, Any]:
    """Prove DD-MM-YYYY vs MM-DD-YYYY from the data rather than assuming it."""
    out: dict[str, Any] = {}
    for col in config.DATE_COLUMNS:
        parts = df[col].astype(str).str.extract(_DATE_RE)
        bad_pattern = int(parts[0].isna().sum())
        p1 = pd.to_numeric(parts[0], errors="coerce")
        p2 = pd.to_numeric(parts[1], errors="coerce")
        first_gt12 = int((p1 > 12).sum())
        second_gt12 = int((p2 > 12).sum())
        if first_gt12 > 0 and second_gt12 == 0:
            verdict = "DD-MM-YYYY (unambiguous: field 1 exceeds 12, field 2 never does)"
        elif second_gt12 > 0 and first_gt12 == 0:
            verdict = "MM-DD-YYYY"
        else:
            verdict = "AMBIGUOUS"
        out[col] = {"rows_not_matching_pattern": bad_pattern,
                    "rows_field1_gt_12": first_gt12, "rows_field2_gt_12": second_gt12,
                    "max_field1": int(p1.max()), "max_field2": int(p2.max()),
                    "verdict": verdict}
        log.info("%s format verdict: %s", col, verdict)
        if not verdict.startswith("DD-MM"):
            raise ValueError(f"{col}: date format is not the expected day-first format")
    return out


def parse_dates(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Parse with the verified explicit format; log (never hide) any NaT."""
    df = df.copy()
    nat_counts = {}
    for col in config.DATE_COLUMNS:
        parsed = pd.to_datetime(df[col], format=config.DATE_FORMAT, errors="coerce")
        n_nat = int(parsed.isna().sum())
        nat_counts[col] = n_nat
        if n_nat:
            log.warning("%s: %d values failed to parse and became NaT: %s", col, n_nat,
                        df.loc[parsed.isna(), col].head(5).tolist())
        df[col] = parsed
    return df, nat_counts


# --------------------------------------------------------------------------- #
# Financial identity
# --------------------------------------------------------------------------- #
def audit_financials(df: pd.DataFrame, tol: float = 0.01) -> dict[str, Any]:
    resid = df["Gross Profit"] - (df["Sales"] - df["Cost"])
    bad = resid.abs() > tol
    audit = {
        "identity": "Gross Profit == Sales - Cost",
        "tolerance_usd": tol,
        "rows_violating_identity": int(bad.sum()),
        "max_abs_residual": float(resid.abs().max()),
        "rows_units_le_0": int((df["Units"] <= 0).sum()),
        "rows_sales_le_0": int((df["Sales"] <= 0).sum()),
        "rows_cost_lt_0": int((df["Cost"] < 0).sum()),
        "rows_negative_gross_profit": int((df["Gross Profit"] < 0).sum()),
        "total_sales": float(df["Sales"].sum()),
        "total_cost": float(df["Cost"].sum()),
        "total_gross_profit": float(df["Gross Profit"].sum()),
    }
    if bad.any():
        log.warning("financial identity violated on %d rows", int(bad.sum()))
    log.info("financial identity holds within $%.2f on %d/%d rows (max residual %.2e)",
             tol, int((~bad).sum()), len(df), audit["max_abs_residual"])
    return audit


# --------------------------------------------------------------------------- #
# Product -> factory join
# --------------------------------------------------------------------------- #
def normalize_key(text: str) -> str:
    """Canonical join key: casefold, unify hyphen spacing, collapse whitespace."""
    s = str(text).replace("–", "-").replace("—", "-").replace("’", "'")
    s = re.sub(r"\s*-\s*", " - ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip().casefold()


def product_factory_frame() -> pd.DataFrame:
    ref = pd.DataFrame(config.PRODUCT_FACTORY_TABLE,
                       columns=["Reference Division", "Reference Product Name", "Origin Factory"])
    ref["ProductKey"] = ref["Reference Product Name"].map(normalize_key)
    if ref["ProductKey"].duplicated().any():
        raise ValueError("duplicate product keys in reference mapping")
    return ref


def attach_factory(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    ref = product_factory_frame()
    df = df.copy()
    df["ProductKey"] = df["Product Name"].map(normalize_key)
    raw_names = sorted(df["Product Name"].unique())
    exact = set(raw_names) & set(ref["Reference Product Name"])
    merged = df.merge(ref[["ProductKey", "Origin Factory", "Reference Division",
                           "Reference Product Name"]], on="ProductKey", how="left",
                      validate="many_to_one")
    unmapped = merged["Origin Factory"].isna()
    div_mismatch = (merged[["Product Name", "Division", "Reference Division"]]
                    .drop_duplicates())
    div_mismatch = div_mismatch[div_mismatch["Division"] != div_mismatch["Reference Division"]]
    audit = {
        "csv_product_names": raw_names,
        "csv_divisions": sorted(df["Division"].unique()),
        "products_matching_exactly_before_normalisation": len(exact),
        "products_in_reference": int(len(ref)),
        "unmapped_rows": int(unmapped.sum()),
        "match_rate": float(1 - unmapped.mean()),
        "division_label_discrepancies": div_mismatch.to_dict("records"),
    }
    for rec in audit["division_label_discrepancies"]:
        log.warning("division label differs: %s is '%s' in CSV but '%s' in reference "
                    "mapping (CSV label kept for features)", rec["Product Name"],
                    rec["Division"], rec["Reference Division"])
    if unmapped.any():
        raise ValueError(f"{int(unmapped.sum())} rows could not be mapped to a factory: "
                         f"{merged.loc[unmapped, 'Product Name'].unique()}")
    log.info("factory join: %d/%d rows mapped (100%%)", len(merged) - unmapped.sum(), len(merged))
    return merged, audit


# --------------------------------------------------------------------------- #
# Lead time: raw audit, date-shift reconstruction, outliers
# --------------------------------------------------------------------------- #
def _leap_days_between(start: pd.Series, end: pd.Series) -> pd.Series:
    years = range(int(start.dt.year.min()), int(end.dt.year.max()) + 1)
    leaps = [pd.Timestamp(y, 2, 29) for y in years if pd.Timestamp(y, 1, 1).is_leap_year]
    out = pd.Series(0, index=start.index)
    for d in leaps:
        out += ((start < d) & (end >= d)).astype(int)
    return out


def reconstruct_lead_time(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Diagnose and remove the systematic ship-date shift.

    Raw ``Ship Date - Order Date`` is 904-1642 days for every row: physically
    implausible for confectionery distribution. The raw values cluster tightly
    around 365*k + c for k in {2, 3, 4}. We therefore decompose

        raw = 365 * ShiftYears + LeapDays + CalendarOffset + LeadTimeDays

    where ``ShiftYears`` is the whole-year block, ``LeapDays`` counts 29-Feb
    crossings and ``CalendarOffset`` is a constant estimated as the minimum
    year-stripped residual (so the fastest shipment is 0 days). The recovered
    ``LeadTimeDays`` is validated externally by checking that it orders the ship
    modes as their service levels imply (Same Day < First < Second < Standard).
    """
    df = df.copy()
    raw = (df["Ship Date"] - df["Order Date"]).dt.days
    df["LeadTimeDaysRaw"] = raw
    leap = _leap_days_between(df["Order Date"], df["Ship Date"])
    no_leap = raw - leap
    # Year blocks: residual after removing k years must sit in one ~half-year window.
    approx_offset = int(np.median(no_leap % config.DAYS_PER_YEAR))
    window_floor = approx_offset - 30
    k = (no_leap - window_floor) // config.DAYS_PER_YEAR
    resid = no_leap - config.DAYS_PER_YEAR * k
    offset = int(resid.min())
    df["ShiftYears"] = k.astype(int)
    df["LeapDays"] = leap.astype(int)
    df["LeadTimeDays"] = (resid - offset).astype(int)

    mode_median = df.groupby("Ship Mode")["LeadTimeDays"].median()
    expected_order = ["Same Day", "First Class", "Second Class", "Standard Class"]
    present = [m for m in expected_order if m in mode_median.index]
    monotone = bool(np.all(np.diff(mode_median.loc[present].values) >= 0))
    audit = {
        "raw_lead_time_days": {
            "min": int(raw.min()), "max": int(raw.max()), "mean": float(raw.mean()),
            "median": float(raw.median()),
            "rows_negative": int((raw < 0).sum()), "rows_zero": int((raw == 0).sum()),
            "rows_over_365": int((raw > 365).sum()),
        },
        "order_date_range": [str(df["Order Date"].min().date()), str(df["Order Date"].max().date())],
        "ship_date_range": [str(df["Ship Date"].min().date()), str(df["Ship Date"].max().date())],
        "diagnosis": ("100% of rows have raw lead times between 2.5 and 4.5 years. Values "
                      "cluster at 365*k + offset (k in 2..4), i.e. ship dates carry a "
                      "systematic year shift plus a constant calendar offset, not real "
                      "transit time."),
        "shift_years_distribution": {int(a): int(b) for a, b in
                                     df["ShiftYears"].value_counts().sort_index().items()},
        "leap_day_crossings": {int(a): int(b) for a, b in
                               df["LeapDays"].value_counts().sort_index().items()},
        "estimated_calendar_offset_days": offset,
        "reconstructed_range": [int(df["LeadTimeDays"].min()), int(df["LeadTimeDays"].max())],
        "reconstructed_median_by_ship_mode": {k2: float(v) for k2, v in mode_median.items()},
        "ship_mode_ordering_validates": monotone,
    }
    log.warning("raw lead time is %d-%d days for every row -> treated as a date-shift "
                "artefact; reconstructed lead time range %s (offset %d days)",
                raw.min(), raw.max(), audit["reconstructed_range"], offset)
    log.info("reconstructed medians by ship mode: %s (monotone=%s)",
             audit["reconstructed_median_by_ship_mode"], monotone)
    return df, audit


def remove_lead_time_outliers(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Audit negatives / zeros / extremes, then apply domain bound + IQR fence."""
    lt = df["LeadTimeDays"]
    q1, q3 = lt.quantile([0.25, 0.75])
    iqr = q3 - q1
    upper = q3 + config.OUTLIER_IQR_MULTIPLIER * iqr
    neg = lt < 0
    over_domain = lt > config.LEAD_TIME_MAX_DAYS_DOMAIN
    over_iqr = (lt > upper) & ~over_domain
    drop = neg | over_domain | over_iqr
    audit = {
        "rows_negative": int(neg.sum()),
        "rows_zero": int((lt == 0).sum()),
        "zero_note": "0-day lead times are legitimate (same-day dispatch) and are kept",
        "q1": float(q1), "q3": float(q3), "iqr": float(iqr), "upper_fence": float(upper),
        "rows_removed_negative": int(neg.sum()),
        "rows_removed_domain_bound": int(over_domain.sum()),
        "rows_removed_iqr": int(over_iqr.sum()),
        "rows_removed_total": int(drop.sum()),
        "removed_values": {int(a): int(b) for a, b in lt[drop].value_counts().items()},
        "rows_after": int((~drop).sum()),
        "rule": (f"drop if LeadTimeDays < 0, > {config.LEAD_TIME_MAX_DAYS_DOMAIN} "
                 f"(domain bound) or > Q3 + {config.OUTLIER_IQR_MULTIPLIER}*IQR"),
    }
    log.info("outlier rule removed %d rows (negative=%d, domain=%d, IQR=%d; fence=%.1f days)",
             audit["rows_removed_total"], audit["rows_removed_negative"],
             audit["rows_removed_domain_bound"], audit["rows_removed_iqr"], upper)
    return df.loc[~drop].reset_index(drop=True), audit


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def load_and_clean(path=config.RAW_CSV) -> tuple[pd.DataFrame, dict[str, Any]]:
    raw = load_raw(path)
    audit: dict[str, Any] = {"schema": audit_schema(raw),
                             "date_formats": audit_date_formats(raw)}
    df, nat = parse_dates(raw)
    audit["date_parse_nat_counts"] = nat
    if any(nat.values()):
        n_before = len(df)
        df = df.dropna(subset=config.DATE_COLUMNS)
        log.warning("dropped %d rows with unparseable dates", n_before - len(df))
    audit["financials"] = audit_financials(df)
    pos = (df["Units"] > 0) & (df["Sales"] > 0)
    if (~pos).any():
        log.warning("dropping %d rows with Units<=0 or Sales<=0", int((~pos).sum()))
        df = df[pos]
    df, audit["factory_join"] = attach_factory(df)
    df, audit["lead_time"] = reconstruct_lead_time(df)
    df, audit["outliers"] = remove_lead_time_outliers(df)
    audit["final_rows"] = int(len(df))
    return df, audit
