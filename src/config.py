"""Central configuration: paths, reference tables and modelling constants.

Everything that is a *business fact supplied by Nassau Candy* (factory
coordinates, current product -> factory assignment) or a *fixed geographic
reference* (state / province centroids) lives here so that every other module
stays free of magic numbers.
"""
from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_CSV = DATA_DIR / "Nassau Candy Distributor.csv"
POSTAL_CENTROIDS_CSV = DATA_DIR / "postal_centroids.csv"
OUTPUT_DIR = ROOT / "outputs"
ARTIFACT_DIR = ROOT / "artifacts"
REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"
MODEL_BUNDLE = ARTIFACT_DIR / "lead_time_model_bundle.joblib"

RANDOM_STATE = 42
N_FOLDS = 5

# --------------------------------------------------------------------------- #
# Expected raw schema (18 fields)
# --------------------------------------------------------------------------- #
EXPECTED_COLUMNS = [
    "Row ID", "Order ID", "Order Date", "Ship Date", "Ship Mode", "Customer ID",
    "Country/Region", "City", "State/Province", "Postal Code", "Division",
    "Region", "Product ID", "Product Name", "Sales", "Units", "Gross Profit",
    "Cost",
]
DATE_COLUMNS = ["Order Date", "Ship Date"]
# Verified in data.audit_date_formats: first field reaches 31, second never
# exceeds 12 -> day-first is the only consistent reading.
DATE_FORMAT = "%d-%m-%Y"

# --------------------------------------------------------------------------- #
# Factories (supplied by Nassau Candy)
# --------------------------------------------------------------------------- #
FACTORIES: dict[str, tuple[float, float]] = {
    "Lot's O' Nuts": (32.881893, -111.768036),
    "Wicked Choccy's": (32.076176, -81.088371),
    "Sugar Shack": (48.11914, -96.18115),
    "Secret Factory": (41.446333, -90.565487),
    "The Other Factory": (35.1175, -89.971107),
}
FACTORY_NAMES = list(FACTORIES)

# Current product -> factory mapping exactly as supplied (division as supplied).
PRODUCT_FACTORY_TABLE: list[tuple[str, str, str]] = [
    ("Chocolate", "Wonka Bar - Nutty Crunch Surprise", "Lot's O' Nuts"),
    ("Chocolate", "Wonka Bar - Fudge Mallows", "Lot's O' Nuts"),
    ("Chocolate", "Wonka Bar -Scrumdiddlyumptious", "Lot's O' Nuts"),
    ("Chocolate", "Wonka Bar - Milk Chocolate", "Wicked Choccy's"),
    ("Chocolate", "Wonka Bar - Triple Dazzle Caramel", "Wicked Choccy's"),
    ("Sugar", "Laffy Taffy", "Sugar Shack"),
    ("Sugar", "SweeTARTS", "Sugar Shack"),
    ("Sugar", "Nerds", "Sugar Shack"),
    ("Sugar", "Fun Dip", "Sugar Shack"),
    ("Other", "Fizzy Lifting Drinks", "Sugar Shack"),
    ("Sugar", "Everlasting Gobstopper", "Secret Factory"),
    ("Sugar", "Hair Toffee", "The Other Factory"),
    ("Other", "Lickable Wallpaper", "Secret Factory"),
    ("Other", "Wonka Gum", "Secret Factory"),
    ("Other", "Kazookles", "The Other Factory"),
]

# Production capability per factory, *derived* from the divisions it already
# produces in the supplied mapping (CSV division labels are used, so
# Fizzy Lifting Drinks counts as Sugar there and the reference "Other" label
# is also honoured). Moving a product to a factory outside this set triggers a
# division / equipment mismatch flag and penalty.
def _derive_capabilities() -> dict[str, set[str]]:
    caps: dict[str, set[str]] = {f: set() for f in FACTORIES}
    for division, _product, factory in PRODUCT_FACTORY_TABLE:
        caps[factory].add(division)
    caps["Sugar Shack"].add("Sugar")  # Fizzy Lifting Drinks is 'Sugar' in the CSV
    return caps


FACTORY_CAPABILITIES = _derive_capabilities()

# --------------------------------------------------------------------------- #
# Geographic reference: US state + DC + Canadian province centroids (lat, lon)
# Approximate geographic centres; used only as fallback when a postal centroid
# is not available offline.
# --------------------------------------------------------------------------- #
STATE_CENTROIDS: dict[str, tuple[float, float]] = {
    "Alabama": (32.806671, -86.791130), "Alaska": (61.370716, -152.404419),
    "Arizona": (33.729759, -111.431221), "Arkansas": (34.969704, -92.373123),
    "California": (36.116203, -119.681564), "Colorado": (39.059811, -105.311104),
    "Connecticut": (41.597782, -72.755371), "Delaware": (39.318523, -75.507141),
    "District of Columbia": (38.897438, -77.026817), "Florida": (27.766279, -81.686783),
    "Georgia": (33.040619, -83.643074), "Hawaii": (21.094318, -157.498337),
    "Idaho": (44.240459, -114.478828), "Illinois": (40.349457, -88.986137),
    "Indiana": (39.849426, -86.258278), "Iowa": (42.011539, -93.210526),
    "Kansas": (38.526600, -96.726486), "Kentucky": (37.668140, -84.670067),
    "Louisiana": (31.169546, -91.867805), "Maine": (44.693947, -69.381927),
    "Maryland": (39.063946, -76.802101), "Massachusetts": (42.230171, -71.530106),
    "Michigan": (43.326618, -84.536095), "Minnesota": (45.694454, -93.900192),
    "Mississippi": (32.741646, -89.678696), "Missouri": (38.456085, -92.288368),
    "Montana": (46.921925, -110.454353), "Nebraska": (41.125370, -98.268082),
    "Nevada": (38.313515, -117.055374), "New Hampshire": (43.452492, -71.563896),
    "New Jersey": (40.298904, -74.521011), "New Mexico": (34.840515, -106.248482),
    "New York": (42.165726, -74.948051), "North Carolina": (35.630066, -79.806419),
    "North Dakota": (47.528912, -99.784012), "Ohio": (40.388783, -82.764915),
    "Oklahoma": (35.565342, -96.928917), "Oregon": (44.572021, -122.070938),
    "Pennsylvania": (40.590752, -77.209755), "Rhode Island": (41.680893, -71.511780),
    "South Carolina": (33.856892, -80.945007), "South Dakota": (44.299782, -99.438828),
    "Tennessee": (35.747845, -86.692345), "Texas": (31.054487, -97.563461),
    "Utah": (40.150032, -111.862434), "Vermont": (44.045876, -72.710686),
    "Virginia": (37.769337, -78.169968), "Washington": (47.400902, -121.490494),
    "West Virginia": (38.491226, -80.954453), "Wisconsin": (44.268543, -89.616508),
    "Wyoming": (42.755966, -107.302490),
    # Canada (provinces & territories)
    "Alberta": (53.933271, -116.576504), "British Columbia": (53.726669, -127.647621),
    "Manitoba": (53.760861, -98.813876), "New Brunswick": (46.565316, -66.461916),
    "Newfoundland and Labrador": (53.135509, -57.660436),
    "Nova Scotia": (44.681987, -63.744311), "Ontario": (51.253775, -85.323214),
    "Prince Edward Island": (46.510712, -63.416813), "Quebec": (52.939916, -73.549136),
    "Saskatchewan": (52.939916, -106.450864), "Northwest Territories": (64.825545, -124.845733),
    "Nunavut": (70.299771, -83.107577), "Yukon": (64.282327, -135.000000),
}

STATE_ABBREV: dict[str, str] = {
    "Alabama": "AL", "Alaska": "AK", "Arizona": "AZ", "Arkansas": "AR", "California": "CA",
    "Colorado": "CO", "Connecticut": "CT", "Delaware": "DE", "District of Columbia": "DC",
    "Florida": "FL", "Georgia": "GA", "Hawaii": "HI", "Idaho": "ID", "Illinois": "IL",
    "Indiana": "IN", "Iowa": "IA", "Kansas": "KS", "Kentucky": "KY", "Louisiana": "LA",
    "Maine": "ME", "Maryland": "MD", "Massachusetts": "MA", "Michigan": "MI",
    "Minnesota": "MN", "Mississippi": "MS", "Missouri": "MO", "Montana": "MT",
    "Nebraska": "NE", "Nevada": "NV", "New Hampshire": "NH", "New Jersey": "NJ",
    "New Mexico": "NM", "New York": "NY", "North Carolina": "NC", "North Dakota": "ND",
    "Ohio": "OH", "Oklahoma": "OK", "Oregon": "OR", "Pennsylvania": "PA",
    "Rhode Island": "RI", "South Carolina": "SC", "South Dakota": "SD", "Tennessee": "TN",
    "Texas": "TX", "Utah": "UT", "Vermont": "VT", "Virginia": "VA", "Washington": "WA",
    "West Virginia": "WV", "Wisconsin": "WI", "Wyoming": "WY",
}

# Canadian Forward Sortation Areas present in the data -> city centroid.
# (No offline FSA polygon set ships with the repo; city centres of the FSA's
#  city are a far better proxy than a province centroid, which for e.g.
#  British Columbia sits ~600 km north of Vancouver.)
CANADA_FSA_CENTROIDS: dict[str, tuple[float, float]] = {
    "T1Y": (51.0447, -114.0719), "T2C": (51.0447, -114.0719),   # Calgary
    "T5A": (53.5461, -113.4938),                                # Edmonton
    "V5K": (49.2827, -123.1207), "V6B": (49.2827, -123.1207),
    "V6E": (49.2827, -123.1207), "V6G": (49.2827, -123.1207),
    "V6Z": (49.2827, -123.1207),                                # Vancouver
    "R0H": (49.8951, -97.1384), "R3R": (49.8951, -97.1384),     # Winnipeg
    "E1A": (46.0878, -64.7782),                                 # Moncton
    "A0A": (47.5615, -52.7126),                                 # St. John's
    "B3H": (44.6488, -63.5752),                                 # Halifax
    "M2N": (43.6532, -79.3832), "M3C": (43.6532, -79.3832),
    "M5H": (43.6532, -79.3832), "M7A": (43.6532, -79.3832),     # Toronto
    "C0A": (46.2382, -63.1311),                                 # Charlottetown
    "H1A": (45.5017, -73.5673), "H1B": (45.5017, -73.5673),
    "H1C": (45.5017, -73.5673),                                 # Montreal
    "G1B": (46.8139, -71.2080),                                 # Quebec City
    "S0G": (50.4452, -104.6189),                                # Regina
}

KM_PER_MILE = 1.609344
EARTH_RADIUS_KM = 6371.0088

# --------------------------------------------------------------------------- #
# Lead-time target handling
# --------------------------------------------------------------------------- #
# Raw (Ship - Order) spans 904-1642 days. data.reconstruct_lead_time strips the
# whole-year shift and the constant calendar offset. The offset itself is
# *estimated from the data* (minimum residual), not hard-coded.
DAYS_PER_YEAR = 365
LEAD_TIME_MAX_DAYS_DOMAIN = 30          # hard domain ceiling after reconstruction
OUTLIER_IQR_MULTIPLIER = 1.5

# --------------------------------------------------------------------------- #
# Modelling
# --------------------------------------------------------------------------- #
TARGET = "LeadTimeDays"
LITERAL_SPEC = {
    "categorical": ["Product Name", "Origin Factory", "Region", "Ship Mode"],
    "numeric": [],
}
COUNTERFACTUAL_SPEC = {
    "categorical": ["Origin Factory", "Region", "State/Province", "Ship Mode", "Division"],
    "numeric": ["DistanceKm", "Units", "OrderMonth"],
}
# Prefer the more interpretable model when within this relative RMSE of best.
SELECTION_RMSE_TOLERANCE = 0.01
INTERPRETABILITY_RANK = {"LinearRegression": 0, "GradientBoostingRegressor": 1,
                         "RandomForestRegressor": 2}

# --------------------------------------------------------------------------- #
# Clustering
# --------------------------------------------------------------------------- #
K_CANDIDATES = [3, 4, 5, 6]
MIN_CELL_ORDERS = 10

# --------------------------------------------------------------------------- #
# Optimisation: scenario assumptions (ALL are adjustable in the app)
# --------------------------------------------------------------------------- #
DEFAULT_ASSUMPTIONS = {
    # Variable freight cost per unit shipped per straight-line mile (USD).
    "freight_cost_per_unit_mile": 0.0004,
    # One-off transition (retooling / qualification) cost per product moved (USD),
    # applied pro-rata to each product x region slice by unit share.
    "transition_cost_per_move": 250.0,
    # Extra % of slice gross profit lost when moving to a factory without the
    # product's division capability (equipment / know-how mismatch).
    "division_mismatch_penalty_pct": 0.15,
    # A factory receiving more than this multiple of its current unit share is
    # flagged as a capacity-concentration risk.
    "capacity_growth_limit": 1.5,
    # Minimum predicted lead-time reduction (days) for a gain to count as material.
    "min_material_gain_days": 0.10,
    # Scenario confidence below this is flagged as low confidence.
    "min_confidence": 0.50,
    # Minimum orders in a slice for a recommendation to count as validated.
    "min_slice_orders": 10,
}
DEFAULT_SPEED_WEIGHT = 0.5

# --------------------------------------------------------------------------- #
# Chart palette (validated categorical order, fixed per factory)
# --------------------------------------------------------------------------- #
FACTORY_COLORS = {
    "Lot's O' Nuts": "#257de0",
    "Wicked Choccy's": "#f47230",
    "Sugar Shack": "#00b894",
    "Secret Factory": "#f2a600",
    "The Other Factory": "#6a4ce2",
}
STATUS_COLORS = {"good": "#0aac23", "warning": "#fbb315",
                 "serious": "#f18a59", "critical": "#dc3c3d"}
