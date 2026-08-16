"""
Shared feature schema for the podium-prediction pipeline. Both the real
FastF1 data collector (fetch_data.py) and the synthetic demo data generator
(generate_synthetic_data.py) produce data in exactly this shape, so
train_model.py works identically against either source.

Feature design principle: every feature here is knowable BEFORE the race
starts (grid position, qualifying result, standings and form going into the
race, home-race flag). None of them leak information from the race itself
— the whole point of the research question is "can we predict the podium
from pre-race and qualifying data", so training on anything race-outcome-
derived (fastest lap, pit stop count, etc.) would invalidate the result.
"""

FEATURE_COLUMNS = [
    "grid_position",                    # starting grid position (1 = pole)
    "quali_position",                   # qualifying classification position
    "quali_gap_to_pole_s",              # seconds behind the fastest qualifying time
    "quali_gap_to_teammate_s",          # seconds vs. teammate's best qualifying time (can be negative)
    "driver_points_before_race",        # driver championship points accumulated BEFORE this race
    "constructor_points_before_race",   # constructor championship points accumulated BEFORE this race
    "driver_recent_avg_finish",         # avg finishing position over the driver's last 3 races (higher = worse recent form)
    "constructor_recent_avg_finish",    # avg finishing position of either car from the team over the last 3 races
    "is_home_race",                     # 1 if the race is in the driver's home country, else 0
]

TARGET_COLUMN = "podium"  # 1 if the driver finished P1-P3, else 0

METADATA_COLUMNS = ["season", "round", "race_name", "driver", "team"]

ALL_COLUMNS = METADATA_COLUMNS + FEATURE_COLUMNS + [TARGET_COLUMN]

# Default values used when a driver has no prior-race history yet (e.g. their
# first race in the dataset window) — deliberately "average/neutral" rather
# than 0, so a rookie isn't scored as if they were a proven title contender
# OR treated as an outright zero, either of which would be a modelling choice
# that quietly biases predictions.
DEFAULT_RECENT_FINISH = 12.0  # roughly mid-pack of a 20-car grid
DEFAULT_POINTS = 0.0
