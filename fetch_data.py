"""
Real historical data collector: builds the podium-prediction training set
from actual FastF1 session data across a range of seasons.

Usage:
    python fetch_data.py --seasons 2019 2020 2021 2022 2023 --output f1_race_data.csv

For each race in each requested season (in chronological order):
  1. Loads the Qualifying session -> grid position, qualifying classification
     position, gap to pole, gap to teammate.
  2. Loads the Race session -> finishing position (used only to derive the
     target label and to update rolling form/standings for FUTURE races —
     never used as a feature for the race it comes from).
  3. Emits one row per driver with the pre-race feature snapshot (see
     features.py) and the podium label for that race.

Rolling driver/constructor points and recent-form averages are computed
incrementally as we walk through each season chronologically, so a race's
features only ever reflect information that was actually available before
lights out — no data leakage from future races or from the race itself.

Requires internet access to FastF1's data sources (this pulls real season
schedules, qualifying and race results). Results are cached locally so
re-runs are fast — see CACHE_DIR below.
"""

from __future__ import annotations

import argparse
import os
from collections import defaultdict, deque

import fastf1
import pandas as pd

from features import ALL_COLUMNS, DEFAULT_POINTS, DEFAULT_RECENT_FINISH

CACHE_DIR = "./f1_cache"
RECENT_FORM_WINDOW = 3  # races

# Approximate driver home countries for the "is_home_race" feature. Not
# exhaustive — unmapped drivers just get is_home_race=0, which is a safe
# default (most driver-race pairs aren't a home race anyway).
DRIVER_HOME_COUNTRY = {
    "VER": "Netherlands", "HAM": "United Kingdom", "RUS": "United Kingdom",
    "NOR": "United Kingdom", "PIA": "Australia", "LEC": "Monaco",
    "SAI": "Spain", "ALO": "Spain", "PER": "Mexico", "STR": "Canada",
    "GAS": "France", "OCO": "France", "TSU": "Japan", "ALB": "Thailand",
    "BOT": "Finland", "ZHO": "China", "MAG": "Denmark", "HUL": "Germany",
    "VET": "Germany", "RIC": "Australia", "RAI": "Finland", "GIO": "Italy",
    "LAT": "Canada", "MSC": "Germany", "SAR": "United Kingdom",
}

EVENT_COUNTRY_HINTS = {
    "Dutch Grand Prix": "Netherlands", "British Grand Prix": "United Kingdom",
    "Monaco Grand Prix": "Monaco", "Spanish Grand Prix": "Spain",
    "Mexico City Grand Prix": "Mexico", "Canadian Grand Prix": "Canada",
    "French Grand Prix": "France", "Japanese Grand Prix": "Japan",
    "Thailand Grand Prix": "Thailand", "Finnish Grand Prix": "Finland",
    "Chinese Grand Prix": "China", "German Grand Prix": "Germany",
    "Australian Grand Prix": "Australia", "Italian Grand Prix": "Italy",
    "Emilia Romagna Grand Prix": "Italy",
}


def _safe_float(value, default=None):
    try:
        f = float(value)
        return f if f == f else default  # filters NaN
    except (TypeError, ValueError):
        return default


class SeasonState:
    """Tracks rolling driver/constructor points and recent-form windows as
    we walk through a season chronologically."""

    def __init__(self):
        self.driver_points: dict[str, float] = defaultdict(lambda: DEFAULT_POINTS)
        self.constructor_points: dict[str, float] = defaultdict(lambda: DEFAULT_POINTS)
        self.driver_recent: dict[str, deque] = defaultdict(lambda: deque(maxlen=RECENT_FORM_WINDOW))
        self.constructor_recent: dict[str, deque] = defaultdict(lambda: deque(maxlen=RECENT_FORM_WINDOW))

    def recent_avg(self, history: deque) -> float:
        return sum(history) / len(history) if history else DEFAULT_RECENT_FINISH

    def update_after_race(self, driver: str, team: str, finish_position: float, points: float) -> None:
        self.driver_points[driver] += points
        self.constructor_points[team] += points
        self.driver_recent[driver].append(finish_position)
        self.constructor_recent[team].append(finish_position)


def fetch_race_row(driver: str, team: str, event_name: str, season: int, round_num: int,
                    quali_results: pd.DataFrame, grid_position: float, state: SeasonState) -> dict | None:
    driver_quali = quali_results[quali_results["Abbreviation"] == driver]
    if driver_quali.empty:
        return None
    driver_quali = driver_quali.iloc[0]

    pole_time = quali_results["Q3"].min() if "Q3" in quali_results else None
    driver_best_time = driver_quali.get("Q3") or driver_quali.get("Q2") or driver_quali.get("Q1")
    quali_gap_to_pole = _safe_float(
        (driver_best_time - pole_time).total_seconds() if pole_time is not None and driver_best_time is not None else None,
        default=0.0,
    )

    teammate_rows = quali_results[(quali_results["TeamName"] == team) & (quali_results["Abbreviation"] != driver)]
    quali_gap_to_teammate = 0.0
    if not teammate_rows.empty:
        teammate_time = teammate_rows.iloc[0].get("Q3") or teammate_rows.iloc[0].get("Q2") or teammate_rows.iloc[0].get("Q1")
        if teammate_time is not None and driver_best_time is not None:
            quali_gap_to_teammate = _safe_float((driver_best_time - teammate_time).total_seconds(), default=0.0)

    home_country = DRIVER_HOME_COUNTRY.get(driver)
    event_country = EVENT_COUNTRY_HINTS.get(event_name)
    is_home_race = int(home_country is not None and home_country == event_country)

    return {
        "season": season,
        "round": round_num,
        "race_name": event_name,
        "driver": driver,
        "team": team,
        "grid_position": grid_position,
        "quali_position": _safe_float(driver_quali.get("Position"), default=20.0),
        "quali_gap_to_pole_s": quali_gap_to_pole,
        "quali_gap_to_teammate_s": quali_gap_to_teammate,
        "driver_points_before_race": state.driver_points[driver],
        "constructor_points_before_race": state.constructor_points[team],
        "driver_recent_avg_finish": state.recent_avg(state.driver_recent[driver]),
        "constructor_recent_avg_finish": state.recent_avg(state.constructor_recent[team]),
        "is_home_race": is_home_race,
    }


def fetch_season(season: int) -> list[dict]:
    rows: list[dict] = []
    state = SeasonState()

    schedule = fastf1.get_event_schedule(season, include_testing=False)
    schedule = schedule.sort_values("RoundNumber")

    for _, event in schedule.iterrows():
        round_num = int(event["RoundNumber"])
        event_name = event["EventName"]
        print(f"[{season} R{round_num}] Loading {event_name}...")

        try:
            quali = fastf1.get_session(season, round_num, "Q")
            quali.load(telemetry=False, laps=False, weather=False)
            race = fastf1.get_session(season, round_num, "R")
            race.load(telemetry=False, laps=False, weather=False)
        except Exception as exc:
            print(f"  Skipping {event_name}: {exc}")
            continue

        quali_results = quali.results
        race_results = race.results
        if quali_results is None or race_results is None or race_results.empty:
            print(f"  Skipping {event_name}: no results available")
            continue

        race_rows_this_event = []
        for _, result in race_results.iterrows():
            driver = result["Abbreviation"]
            team = result["TeamName"]
            grid_position = _safe_float(result.get("GridPosition"), default=20.0)
            finish_position = _safe_float(result.get("Position"), default=20.0)
            points = _safe_float(result.get("Points"), default=0.0)

            row = fetch_race_row(driver, team, event_name, season, round_num, quali_results, grid_position, state)
            if row is None:
                continue
            row["podium"] = int(finish_position <= 3)
            race_rows_this_event.append((row, driver, team, finish_position, points))

        for row, *_ in race_rows_this_event:
            rows.append(row)

        # Update rolling state AFTER emitting this race's rows, so this
        # race's own result never leaks into its own features.
        for _, driver, team, finish_position, points in race_rows_this_event:
            state.update_after_race(driver, team, finish_position, points)

    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seasons", type=int, nargs="+", default=[2022, 2023])
    parser.add_argument("--output", type=str, default="f1_race_data.csv")
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    if not args.no_cache:
        os.makedirs(CACHE_DIR, exist_ok=True)
        fastf1.Cache.enable_cache(CACHE_DIR)

    all_rows: list[dict] = []
    for season in args.seasons:
        all_rows.extend(fetch_season(season))

    if not all_rows:
        raise SystemExit(
            "No data collected. This usually means there's no network access to "
            "FastF1's data sources right now, or the requested seasons/rounds "
            "don't have data available yet."
        )

    df = pd.DataFrame(all_rows)[ALL_COLUMNS]
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"\nWrote {len(df)} rows ({df['podium'].sum()} podium finishes) to {args.output}")


if __name__ == "__main__":
    main()
