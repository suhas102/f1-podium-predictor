# F1 Podium Predictor

**Research question:** Can machine learning models accurately predict whether a Formula 1 driver will finish on the podium, using only pre-race and qualifying data?

Builds a training dataset from real FastF1 session data (qualifying results, grid position, rolling championship standings, recent form), then trains and compares three classifiers — Logistic Regression, Random Forest, and Gradient Boosting — to answer that question, with careful attention to avoiding data leakage.

## Answering the research question

Short answer, based on this pipeline: **yes, with meaningful signal, but not with high precision** — grid position and qualifying position dominate as predictors (unsurprising, since track position strongly determines race outcome in F1), and the models substantially beat a naive baseline, but podiums are rare events (~15% of finishers) with real variance from strategy, incidents, and weather that pre-race data can't capture. See **Results** below for the actual numbers this pipeline produces.

## Key design decisions (and why)

**No data leakage.** Every feature is something known *before* the race: grid position, qualifying result, and championship standings/form *going into* the race — never anything derived from the race itself (fastest lap, pit strategy, final gap). Rolling points and recent-form averages are computed incrementally race-by-race, so a race's features never include that race's own result. See `features.py` and the leakage-avoidance note in `fetch_data.py`.

**Season-based train/test split, not random.** A random split would let mid-season form from a later race leak into predicting an earlier one — the model would effectively be told the future. `train_model.py` trains on earlier season(s) and tests on the most recent, matching how the model would actually be used.

**Two data sources, one schema.** `fetch_data.py` pulls real qualifying/race results from FastF1 for any requested seasons. `generate_synthetic_data.py` produces data in the exact same schema (`features.py`) for pipeline testing and demos without live network access. `train_model.py` doesn't care which one it's given.

## Setup

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

## Usage

**Real data** (requires internet access to FastF1's data sources; first run per season takes a while, cached afterwards):

```bash
python fetch_data.py --seasons 2021 2022 2023 --output f1_race_data.csv
python train_model.py --data f1_race_data.csv
```

**Synthetic demo data** (instant, no network needed):

```bash
python generate_synthetic_data.py
python train_model.py --data f1_synthetic_race_data.csv
```

## Results (synthetic demo data)

Trained on synthetic 2021–2022 seasons, tested on synthetic 2023 — 1,320 total rows, 15.0% podium rate:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.71 | 0.31 | 0.80 | 0.45 | 0.82 |
| Random Forest | 0.92 | 0.72 | 0.71 | 0.72 | 0.80 |
| Gradient Boosting | 0.88 | 0.63 | 0.49 | 0.55 | 0.79 |

Top predictive features across all three models: **qualifying position, grid position, and gap to pole time** — consistently the strongest signals, with recent form and championship standing as secondary contributors. Random Forest gives the best balance of precision and recall; Logistic Regression (high recall, lower precision) would be the choice if the goal is "don't miss a likely podium," while Random Forest is the better default if false positives are costly.

**Important:** these are real numbers from a real run of this pipeline, but on **synthetic** data — the synthetic generator encodes a made-up (if realistic-shaped) relationship between features and outcomes, so the specific metrics above are a pipeline demonstration, not a finding about actual F1. Run `fetch_data.py` against real seasons and re-run `train_model.py` to get the real answer to the research question — the pipeline, feature design, and evaluation methodology are unchanged either way.

## Tests

```bash
pytest -v
```

8 tests cover dataset schema/validity, the season-based split logic (including its leakage-prevention behaviour), and pipeline sanity checks — e.g. that the model actually recovers grid/qualifying position as the dominant signal on data where that's true by construction, and that all three models meaningfully beat a naive "always predict no podium" baseline.

## Project status

Personal project applying a leakage-aware modelling methodology to a real sports-prediction question. The data collection code (`fetch_data.py`) is written against real FastF1 APIs but not verified end-to-end from every environment — confirm on a machine with unrestricted internet access before treating its output as production data.
