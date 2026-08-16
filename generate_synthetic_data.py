"""
Generates a SYNTHETIC demo dataset with the same schema fetch_data.py
produces, so the modelling pipeline (train_model.py) can be run, tested,
and demoed without live access to FastF1's data sources.

IMPORTANT: This is template-generated synthetic data with a deliberately
plausible (but made-up) relationship between features and the podium
outcome — it is NOT real race data and the "results" produced by training
on it are a pipeline demonstration, not a real finding. See README.md for
how to run fetch_data.py against real FastF1 data instead.

The synthetic generator encodes the same real-world intuitions the model
is meant to discover from real data: better grid/qualifying position,
stronger championship standing, and better recent form should all increase
podium probability. That's what makes it a useful pipeline test — a model
that can't recover this signal from the synthetic set has a bug.
"""

from __future__ import annotations

import random

import numpy as np
import pandas as pd

from features import ALL_COLUMNS, DEFAULT_RECENT_FINISH

random.seed(11)
np.random.seed(11)

DRIVERS = ["VER", "HAM", "LEC", "NOR", "SAI", "RUS", "PIA", "ALO", "PER", "GAS",
           "OCO", "STR", "TSU", "ALB", "BOT", "ZHO", "MAG", "HUL", "RIC", "SAR"]
TEAMS = {
    "VER": "Red Bull", "PER": "Red Bull",
    "HAM": "Mercedes", "RUS": "Mercedes",
    "LEC": "Ferrari", "SAI": "Ferrari",
    "NOR": "McLaren", "PIA": "McLaren",
    "ALO": "Aston Martin", "STR": "Aston Martin",
    "GAS": "Alpine", "OCO": "Alpine",
    "TSU": "AlphaTauri", "RIC": "AlphaTauri",
    "ALB": "Williams", "SAR": "Williams",
    "BOT": "Alfa Romeo", "ZHO": "Alfa Romeo",
    "MAG": "Haas", "HUL": "Haas",
}
# Rough relative team pace (lower = faster), used only to generate plausible
# synthetic grid positions and points — not real performance data.
TEAM_STRENGTH = {
    "Red Bull": 0.95, "Ferrari": 0.85, "Mercedes": 0.82, "McLaren": 0.75,
    "Aston Martin": 0.6, "Alpine": 0.5, "Williams": 0.35, "AlphaTauri": 0.4,
    "Alfa Romeo": 0.38, "Haas": 0.33,
}
RACE_NAMES = [f"Synthetic Grand Prix {i}" for i in range(1, 23)]


def simulate_season(season: int) -> list[dict]:
    rows = []
    driver_points = {d: 0.0 for d in DRIVERS}
    constructor_points = {t: 0.0 for t in TEAM_STRENGTH}
    driver_recent = {d: [] for d in DRIVERS}
    constructor_recent = {t: [] for t in TEAM_STRENGTH}

    for round_num, race_name in enumerate(RACE_NAMES, start=1):
        # Simulate a qualifying + race order for this round based on team
        # strength plus noise (driver skill variance).
        noisy_strength = {
            d: TEAM_STRENGTH[TEAMS[d]] + np.random.normal(0, 0.08) for d in DRIVERS
        }
        order = sorted(DRIVERS, key=lambda d: -noisy_strength[d])
        grid_positions = {d: pos + 1 for pos, d in enumerate(order)}

        # Race order: mostly follows grid, with some shuffling (overtakes/DNFs).
        race_order = order.copy()
        for _ in range(4):
            i, j = random.randint(0, len(race_order) - 2), random.randint(0, len(race_order) - 1)
            race_order[i], race_order[j] = race_order[j], race_order[i]
        finish_positions = {d: pos + 1 for pos, d in enumerate(race_order)}

        pole_time_offset = 0.0
        for d in DRIVERS:
            team = TEAMS[d]
            grid = grid_positions[d]
            quali_pos = grid  # simplifying: quali position == grid position in the synthetic set
            quali_gap = round((quali_pos - 1) * random.uniform(0.15, 0.35) + np.random.normal(0, 0.05), 3)

            teammates = [dd for dd in DRIVERS if TEAMS[dd] == team and dd != d]
            teammate_gap = round(np.random.normal(0, 0.25), 3) if teammates else 0.0

            recent_hist = driver_recent[d][-3:]
            constructor_hist = constructor_recent[team][-3:]

            rows.append({
                "season": season,
                "round": round_num,
                "race_name": race_name,
                "driver": d,
                "team": team,
                "grid_position": float(grid),
                "quali_position": float(quali_pos),
                "quali_gap_to_pole_s": max(quali_gap, 0.0),
                "quali_gap_to_teammate_s": teammate_gap,
                "driver_points_before_race": driver_points[d],
                "constructor_points_before_race": constructor_points[team],
                "driver_recent_avg_finish": sum(recent_hist) / len(recent_hist) if recent_hist else DEFAULT_RECENT_FINISH,
                "constructor_recent_avg_finish": sum(constructor_hist) / len(constructor_hist) if constructor_hist else DEFAULT_RECENT_FINISH,
                "is_home_race": int(random.random() < 0.05),
                "podium": int(finish_positions[d] <= 3),
            })

        points_table = {1: 25, 2: 18, 3: 15, 4: 12, 5: 10, 6: 8, 7: 6, 8: 4, 9: 2, 10: 1}
        for d in DRIVERS:
            finish = finish_positions[d]
            pts = points_table.get(finish, 0)
            driver_points[d] += pts
            constructor_points[TEAMS[d]] += pts
            driver_recent[d].append(finish)
            constructor_recent[TEAMS[d]].append(finish)

    return rows


def build_dataset(seasons: list[int] = (2021, 2022, 2023)) -> pd.DataFrame:
    all_rows = []
    for season in seasons:
        all_rows.extend(simulate_season(season))
    return pd.DataFrame(all_rows)[ALL_COLUMNS]


if __name__ == "__main__":
    df = build_dataset()
    df.to_csv("f1_synthetic_race_data.csv", index=False)
    print(f"Wrote {len(df)} rows ({df['podium'].sum()} podium finishes, "
          f"{df['podium'].mean():.1%} base rate) to f1_synthetic_race_data.csv")
