"""
Centralized configuration for the Premier League Shots Prediction project.

All constants, file paths, and parameters are defined here so that
every script imports from a single source of truth.
"""

from datetime import datetime

# ==========================================================================
# 🌐 SOFASCORE API
# ==========================================================================

TOURNAMENT_ID = 17  # Premier League

SEASONS = {
    "2015-2016": 17359,
    "2016-2017": 23776,
    "2017-2018": 29415,
    "2018-2019": 37036,
    "2019-2020": 41886,
    "2020-2021": 52186,
    "2021-2022": 61627,
    "2022-2023": 76986,
    # "2023-2024": XXXXX,
    # "2024-2025": XXXXX,
}

REQUEST_DELAY = 0.5  # seconds between API calls

# ==========================================================================
# 📁 FILE PATHS
# ==========================================================================

RAW_DATA_FILE = "data/raw_matches.xlsx"
FEATURES_FILE = "data/features_dataset.xlsx"
SPLITS_FILE = "data/splits.pkl"
MODEL_FILE = "models/xgboost_model.pkl"

# ==========================================================================
# 📅 TEMPORAL SETTINGS
# ==========================================================================

# Earliest date to keep in the raw dataset
DATE_MIN = datetime(2015, 8, 1)

# Training period starts here (earlier seasons = warm-up for features)
TRAINING_START_DATE = datetime(2018, 8, 1)

# Minimum matchday to include (earlier matchdays have unstable season averages)
MIN_MATCHDAY = 8

# Seasons to exclude from training (e.g. COVID season played behind closed doors)
EXCLUDED_SEASONS = [5]  # Season 5 = 2020-2021 (full COVID, closed doors)

# ==========================================================================
# 📊 FEATURE ENGINEERING
# ==========================================================================

# Rolling window for recent form (all competitions combined)
FORM_WINDOW = 5

# ==========================================================================
# 🏋️ TRAINING
# ==========================================================================

# Chronological split definition
TRAIN_SEASONS = [3, 4, 6, 7, 8]
VAL_SEASONS = [9]
TEST_SEASONS = [10]

# Context columns (NOT given to the model)
CONTEXT_COLUMNS = ["date", "home_team", "away_team", "season", "matchday"]

# Target column
TARGET_COLUMN = "total_shots"

# Features to drop before training (identified as useless)
FEATURES_TO_DROP = [
    "h2h_strict_nb",
    "match_with_promoted",
    "match_between_promoted",
    "promoted_home",
    "promoted_away",
    "stability_home",
]

# XGBoost hyperparameters (regularized to prevent overfitting)
XGBOOST_PARAMS = {
    "max_depth": 3,
    "min_child_weight": 20,
    "learning_rate": 0.02,
    "n_estimators": 2000,
    "subsample": 0.7,
    "colsample_bytree": 0.7,
    "reg_alpha": 1.0,
    "reg_lambda": 3.0,
    "objective": "reg:squarederror",  # REGRESSION (not classification)
    "eval_metric": "mae",
    "random_state": 42,
    "n_jobs": -1,
}

EARLY_STOPPING_ROUNDS = 50
