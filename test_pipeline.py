"""
Tests for the podium-prediction pipeline. Runs entirely against the
synthetic demo dataset — deterministic, no network access required.
"""

import os
from pathlib import Path

import pandas as pd
import pytest

from features import ALL_COLUMNS, FEATURE_COLUMNS, TARGET_COLUMN
from generate_synthetic_data import build_dataset
from train_model import evaluate_model, load_dataset, run, season_based_split

DATA_PATH = Path(__file__).parent / "f1_synthetic_race_data.csv"


@pytest.fixture(scope="module", autouse=True)
def ensure_synthetic_data():
    if not DATA_PATH.exists():
        build_dataset().to_csv(DATA_PATH, index=False)


def test_synthetic_dataset_has_expected_schema():
    df = load_dataset(str(DATA_PATH))
    assert set(ALL_COLUMNS).issubset(df.columns)
    assert df[TARGET_COLUMN].isin([0, 1]).all()


def test_synthetic_dataset_podium_rate_is_realistic():
    # Exactly 3 podium spots per race regardless of grid size -> base rate
    # should sit close to 3/20 = 15%, not e.g. 50% (which would mean the
    # synthetic label generation logic is broken).
    df = load_dataset(str(DATA_PATH))
    rate = df[TARGET_COLUMN].mean()
    assert 0.10 <= rate <= 0.20


def test_load_dataset_rejects_missing_columns(tmp_path):
    bad_path = tmp_path / "bad.csv"
    pd.DataFrame({"foo": [1, 2]}).to_csv(bad_path, index=False)
    with pytest.raises(ValueError):
        load_dataset(str(bad_path))


def test_season_based_split_uses_latest_season_as_test_by_default():
    df = load_dataset(str(DATA_PATH))
    train_df, test_df = season_based_split(df)
    assert test_df["season"].max() == df["season"].max()
    assert train_df["season"].max() < test_df["season"].min()


def test_season_based_split_raises_on_empty_result():
    df = load_dataset(str(DATA_PATH))
    with pytest.raises(ValueError):
        season_based_split(df, test_seasons=[9999])  # a season not present in the data


def test_grid_position_is_strongest_predictor_signal():
    # This is the core sanity check for the whole pipeline: on data where
    # we KNOW grid/quali position drives the outcome (by construction of
    # the synthetic generator), the model should recover that as the
    # dominant signal. If this fails, something in feature engineering or
    # training is broken, not just "the model isn't very good".
    results = run(str(DATA_PATH))
    rf_result = next(r for r in results if r.name == "Random Forest")
    top_feature = max(rf_result.feature_importance.items(), key=lambda kv: abs(kv[1]))[0]
    assert top_feature in ("grid_position", "quali_position", "quali_gap_to_pole_s")


def test_models_beat_naive_always_predict_no_podium_baseline():
    # A model that just predicts "no podium" for everyone gets ~85% accuracy
    # on this data (since podiums are ~15% of rows) but is useless — F1
    # score of 0. Real signal should show up as a meaningfully positive F1.
    results = run(str(DATA_PATH))
    for r in results:
        assert r.f1 > 0.3, f"{r.name} F1 score too low ({r.f1:.3f}) — barely beats the naive baseline"


def test_roc_auc_is_well_above_random_chance():
    results = run(str(DATA_PATH))
    for r in results:
        assert r.roc_auc > 0.65, f"{r.name} ROC-AUC ({r.roc_auc:.3f}) is too close to random (0.5)"
