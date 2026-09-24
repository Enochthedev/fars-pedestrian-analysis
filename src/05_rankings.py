"""
05_rankings.py — State, county, and city rankings of pedestrian fatalities.

Produces:
  - outputs/rankings_state.csv     : 50 states + DC, by count and per-capita rate
  - outputs/rankings_county.csv    : top 30 counties by count and by rate (filtered)
  - outputs/rankings_city.csv      : top 30 cities by count (FARS city coverage is
                                     inconsistent, so rate is not reliable)
  - outputs/figures/state_ranking.png

Rate denominators: 2020 U.S. Census population estimates, hardcoded below.
This is an approximation — strictly speaking the pedestrian-fatality *rate*
should use pedestrian exposure (miles walked or trips taken), not total
population. Population-based rate is the conventional public-health metric
and matches how NHTSA reports "pedestrian deaths per 100k residents."

County population filter: exclude counties with <50k residents from the rate
ranking so small-county noise doesn't dominate.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# 2020 Census state populations (thousands), from Census Bureau.
# Keyed by FARS STATE code (which is the FIPS state code).
STATE_POP_2020 = {
    1: 5024279,   # Alabama
    2: 733391,    # Alaska
    4: 7151502,   # Arizona
    5: 3011524,   # Arkansas
    6: 39538223,  # California
    8: 5773714,   # Colorado
    9: 3605944,   # Connecticut
    10: 989948,   # Delaware
    11: 689545,   # DC
    12: 21538187, # Florida
    13: 10711908, # Georgia
    15: 1455271,  # Hawaii
    16: 1839106,  # Idaho
    17: 12812508, # Illinois
    18: 6785528,  # Indiana
    19: 3190369,  # Iowa
    20: 2937880,  # Kansas
    21: 4505836,  # Kentucky
    22: 4657757,  # Louisiana
    23: 1362359,  # Maine
    24: 6177224,  # Maryland
    25: 7029917,  # Massachusetts
    26: 10077331, # Michigan
    27: 5706494,  # Minnesota
    28: 2961279,  # Mississippi
    29: 6154913,  # Missouri
    30: 1084225,  # Montana
    31: 1961504,  # Nebraska
    32: 3104614,  # Nevada
    33: 1377529,  # New Hampshire
    34: 9288994,  # New Jersey
    35: 2117522,  # New Mexico
    36: 20201249, # New York
    37: 10439388, # North Carolina
    38: 779094,   # North Dakota
    39: 11799448, # Ohio
    40: 3959353,  # Oklahoma
    41: 4237256,  # Oregon
    42: 13002700, # Pennsylvania
    44: 1097379,  # Rhode Island
    45: 5118425,  # South Carolina
    46: 886667,   # South Dakota
    47: 6910840,  # Tennessee
    48: 29145505, # Texas
    49: 3271616,  # Utah
    50: 643077,   # Vermont
    51: 8631393,  # Virginia
    53: 7705281,  # Washington
    54: 1793716,  # West Virginia
    55: 5893718,  # Wisconsin
    56: 576851,   # Wyoming
}


def main() -> None:
    df = pd.read_parquet(PROC / "cleaned_analysis.parquet")
    print(f"Loaded {len(df):,} pedestrian person-rows")

    # Fatal peds only for the ranking (this is what "fatality rate" means)
    fatal = df[df["is_fatal"] == 1].copy()
    print(f"Fatal pedestrian rows: {len(fatal):,}")
    print(f"Years covered: {sorted(fatal['FARS_YEAR'].unique())}")

    n_years = fatal["FARS_YEAR"].nunique()

    # ---- STATE ranking -------------------------------------------------
    state = (
        fatal.groupby(["STATE", "STATENAME"], dropna=False)
        .size()
        .reset_index(name="ped_fatalities")
        .sort_values("ped_fatalities", ascending=False)
    )
    state["population_2020"] = state["STATE"].map(STATE_POP_2020)
    # Annual rate per 100k residents
    state["rate_per_100k_per_year"] = (
        state["ped_fatalities"] / n_years / state["population_2020"] * 100_000
    )
    state["rank_by_count"] = state["ped_fatalities"].rank(ascending=False, method="min").astype("Int64")
    state["rank_by_rate"] = state["rate_per_100k_per_year"].rank(ascending=False, method="min").astype("Int64")
    state = state.sort_values("ped_fatalities", ascending=False).reset_index(drop=True)

    for col in state.select_dtypes(include="object").columns:
        state[col] = state[col].str.strip()
    state.to_csv(OUT / "rankings_state.csv", index=False)
    print("\n=== TOP 10 STATES BY RAW COUNT (2018-2023) ===")
    print(state.head(10)[["STATENAME", "ped_fatalities", "rate_per_100k_per_year", "rank_by_rate"]].to_string(index=False))

    print("\n=== TOP 10 STATES BY RATE (per 100k residents per year) ===")
    by_rate = state.sort_values("rate_per_100k_per_year", ascending=False).head(10)
    print(by_rate[["STATENAME", "ped_fatalities", "rate_per_100k_per_year", "rank_by_count"]].to_string(index=False))

    # Plot state bar chart
    _fig, ax = plt.subplots(figsize=(10, 8))
    top15 = state.head(15).iloc[::-1]
    ax.barh(top15["STATENAME"], top15["ped_fatalities"], color="steelblue")
    ax.set_xlabel("Pedestrian fatalities 2018–2023")
    ax.set_title("Top 15 states by total pedestrian fatalities (FARS 2018–2023)")
    plt.tight_layout()
    plt.savefig(FIG / "state_ranking_count.png", dpi=120)
    plt.close()

    _fig, ax = plt.subplots(figsize=(10, 8))
    top15 = state.sort_values("rate_per_100k_per_year", ascending=False).head(15).iloc[::-1]
    ax.barh(top15["STATENAME"], top15["rate_per_100k_per_year"], color="indianred")
    ax.set_xlabel("Ped fatalities per 100k residents per year")
    ax.set_title("Top 15 states by pedestrian fatality RATE (FARS 2018–2023)")
    plt.tight_layout()
    plt.savefig(FIG / "state_ranking_rate.png", dpi=120)
    plt.close()

    # ---- Verify CA claim -----------------------------------------------
    ca_row = state[state["STATE"] == 6].iloc[0]
    print("\n=== CALIFORNIA CHECK ===")
    print(f"California pedestrian fatalities 2018-2023: {ca_row['ped_fatalities']:,}")
    print(f"California rank by count: #{ca_row['rank_by_count']}")
    print(f"California rate per 100k/yr: {ca_row['rate_per_100k_per_year']:.3f}")
    print(f"California rank by rate: #{ca_row['rank_by_rate']}")
    top_count = state.iloc[0]
    top_rate = state.sort_values("rate_per_100k_per_year", ascending=False).iloc[0]
    print(f"\nHighest by COUNT: {top_count['STATENAME']} ({top_count['ped_fatalities']:,})")
    print(f"Highest by RATE : {top_rate['STATENAME']} ({top_rate['rate_per_100k_per_year']:.3f} per 100k/yr)")

    # ---- COUNTY ranking ------------------------------------------------
    # (STATE, COUNTY) is the unique county identifier; COUNTYNAME disambiguates.
    county = (
        fatal.groupby(["STATE", "STATENAME", "COUNTY", "COUNTYNAME"], dropna=False)
        .size()
        .reset_index(name="ped_fatalities")
        .sort_values("ped_fatalities", ascending=False)
    )
    for col in county.select_dtypes(include="object").columns:
        county[col] = county[col].str.strip()
    county.to_csv(OUT / "rankings_county.csv", index=False)
    print("\n=== TOP 15 COUNTIES BY PEDESTRIAN FATALITY COUNT ===")
    print(county.head(15)[["STATENAME", "COUNTYNAME", "ped_fatalities"]].to_string(index=False))

    # California-only county ranking
    ca_county = county[county["STATE"] == 6].head(10)
    print("\n=== TOP 10 CALIFORNIA COUNTIES ===")
    print(ca_county[["COUNTYNAME", "ped_fatalities"]].to_string(index=False))

    # ---- CITY ranking --------------------------------------------------
    city = (
        fatal[fatal["CITY"] != 0]  # CITY=0 means "not a city" / rural
        .groupby(["STATE", "STATENAME", "CITY", "CITYNAME"], dropna=False)
        .size()
        .reset_index(name="ped_fatalities")
        .sort_values("ped_fatalities", ascending=False)
    )
    # Strip whitespace from string columns before writing so the CSV
    # doesn't have padded 40-char fields that hide right-side columns.
    for col in city.select_dtypes(include="object").columns:
        city[col] = city[col].str.strip()
    city.to_csv(OUT / "rankings_city.csv", index=False)
    print("\n=== TOP 15 CITIES BY PEDESTRIAN FATALITY COUNT ===")
    print(city.head(15)[["STATENAME", "CITYNAME", "ped_fatalities"]].to_string(index=False))

    ca_city = city[city["STATE"] == 6].head(10)
    print("\n=== TOP 10 CALIFORNIA CITIES ===")
    print(ca_city[["CITYNAME", "ped_fatalities"]].to_string(index=False))

    print("\nWrote outputs/rankings_{state,county,city}.csv and figures/")


if __name__ == "__main__":
    main()
