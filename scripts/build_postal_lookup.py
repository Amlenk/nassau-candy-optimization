"""One-off builder for data/postal_centroids.csv (offline postal lookup).

Run once by the maintainer (needs the optional `zipcodes` package, which ships
its own offline ZIP database). The pipeline itself never calls this script and
never touches the network: it only reads the generated CSV, and falls back to
state / province centroids for any code that is missing.

    pip install zipcodes
    python scripts/build_postal_lookup.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402


def main() -> None:
    import zipcodes  # optional, maintainer-only dependency

    df = pd.read_csv(config.RAW_CSV, dtype={"Postal Code": str})
    rows = []
    us = df[df["Country/Region"] == "United States"][["Postal Code", "State/Province"]]
    for code, state in us.drop_duplicates().itertuples(index=False):
        z = str(code).zfill(5)
        match = zipcodes.matching(z)
        if match and match[0]["state"] == config.STATE_ABBREV.get(state):
            rows.append({"Country/Region": "United States", "PostalKey": z,
                         "Latitude": float(match[0]["lat"]),
                         "Longitude": float(match[0]["long"]),
                         "Source": "US ZIP centroid (zipcodes package)"})
    for fsa, (lat, lon) in config.CANADA_FSA_CENTROIDS.items():
        rows.append({"Country/Region": "Canada", "PostalKey": fsa, "Latitude": lat,
                     "Longitude": lon, "Source": "Canadian FSA -> city centre"})
    out = pd.DataFrame(rows).drop_duplicates(["Country/Region", "PostalKey"])
    out.to_csv(config.POSTAL_CENTROIDS_CSV, index=False)
    print(f"wrote {len(out)} postal centroids -> {config.POSTAL_CENTROIDS_CSV}")


if __name__ == "__main__":
    main()
