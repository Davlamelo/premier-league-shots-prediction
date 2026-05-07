"""
prepare_data.py
===============
Loads the feature dataset and creates chronological train/val/test splits.

Why chronological splits?
  Random splits on time-series data cause temporal data leakage — the model
  sees future matches during training. Chronological splitting ensures the
  model always predicts the future from the past.

Split definition (from config/settings.py):
  Train : seasons 3, 4, 6, 7, 8  (~1465 matches)
  Val   : season 9               (~310 matches)  — for hyperparameter tuning
  Test  : season 10              (~247 matches)  — final evaluation only

Output:
  data/splits.pkl — a dict with keys 'train', 'val', 'test', each containing:
    {
      'X': pd.DataFrame of features,
      'y': pd.Series of targets (total_shots),
      'context': pd.DataFrame of (date, home_team, away_team, season, matchday),
      'seasons': list of season indices
    }
"""

import os
import sys
import pickle

import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import (
    FEATURES_FILE,
    SPLITS_FILE,
    TRAIN_SEASONS,
    VAL_SEASONS,
    TEST_SEASONS,
    CONTEXT_COLUMNS,
    TARGET_COLUMN,
    FEATURES_TO_DROP,
)


# ==========================================================================
# 📂 LOAD + INSPECT
# ==========================================================================

def load_and_inspect(path: str) -> pd.DataFrame:
    """Load the feature dataset and print a quick inspection summary."""
    print("=" * 65)
    print("📂 LOADING FEATURE DATASET")
    print("=" * 65)

    df = pd.read_excel(path)

    print(f"   File   : {path}")
    print(f"   Shape  : {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"   Period : {df['date'].min()} → {df['date'].max()}")

    # NaN check
    n_nan = df.isna().sum().sum()
    if n_nan == 0:
        print("   ✅ No NaN values")
    else:
        print(f"   ⚠️  {n_nan} NaN values detected")
        cols_with_nan = df.isna().sum()
        for col, n in cols_with_nan[cols_with_nan > 0].items():
            print(f"      {col}: {n}")

    # Distribution per season
    print(f"\n   Season distribution:")
    for s in sorted(df["season"].unique()):
        mask = df["season"] == s
        target_mean = df.loc[mask, TARGET_COLUMN].mean()
        print(f"      Season {s:2d}: {mask.sum():4d} matches | avg {TARGET_COLUMN}: {target_mean:.1f}")

    print(f"\n   Target summary ({TARGET_COLUMN}):")
    print(f"      Mean   : {df[TARGET_COLUMN].mean():.2f}")
    print(f"      Std    : {df[TARGET_COLUMN].std():.2f}")
    print(f"      Min    : {df[TARGET_COLUMN].min():.0f}")
    print(f"      Max    : {df[TARGET_COLUMN].max():.0f}")

    return df


# ==========================================================================
# ✂️ SEPARATE FEATURES / TARGET / CONTEXT
# ==========================================================================

def separate_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """
    Separate the DataFrame into:
      X       — features for the model (43 columns)
      y       — regression target (total_shots)
      context — identification columns not given to the model
    """
    print("\n" + "=" * 65)
    print("✂️  SEPARATING FEATURES / TARGET / CONTEXT")
    print("=" * 65)

    # Context columns
    context_present = [c for c in CONTEXT_COLUMNS if c in df.columns]
    context = df[context_present].copy()

    # Target
    y = df[TARGET_COLUMN].copy()

    # Features: everything except context and target
    exclude = context_present + [TARGET_COLUMN]
    X = df.drop(columns=exclude)

    # Drop features identified as useless in earlier experiments
    X = X.drop(columns=[f for f in FEATURES_TO_DROP if f in X.columns])

    print(f"   Features (X) : {X.shape[1]} columns")
    print(f"   Target (y)   : {TARGET_COLUMN} (continuous)")
    print(f"   Context      : {context_present}")
    print(f"   Dropped      : {[f for f in FEATURES_TO_DROP if f in df.columns]}")

    return X, y, context


# ==========================================================================
# 📅 CHRONOLOGICAL SPLIT
# ==========================================================================

def chronological_split(
    X: pd.DataFrame,
    y: pd.Series,
    context: pd.DataFrame,
) -> dict:
    """
    Split data into train / val / test based on season index.

    Seasons are assigned in feature_builder.py as sequential integers
    (0 = oldest season in dataset, N = most recent).
    """
    print("\n" + "=" * 65)
    print("📅 CHRONOLOGICAL SPLIT")
    print("=" * 65)

    split_defs = {
        "train": TRAIN_SEASONS,
        "val": VAL_SEASONS,
        "test": TEST_SEASONS,
    }

    # Verify no overlap between splits
    all_assigned = []
    for seasons in split_defs.values():
        all_assigned.extend(seasons)
    assert len(all_assigned) == len(set(all_assigned)), "❌ Overlap between splits!"

    splits = {}

    print()
    for split_name, seasons in split_defs.items():
        mask = context["season"].isin(seasons)
        n = mask.sum()
        pct = n / len(X) * 100
        target_mean = y[mask].mean()
        date_min = context.loc[mask, "date"].min()
        date_max = context.loc[mask, "date"].max()

        splits[split_name] = {
            "X": X[mask].reset_index(drop=True),
            "y": y[mask].reset_index(drop=True),
            "context": context[mask].reset_index(drop=True),
            "seasons": seasons,
        }

        seasons_str = ", ".join(str(s) for s in seasons)
        print(
            f"   {split_name.upper():<6} : {n:4d} matches ({pct:4.1f}%) | "
            f"avg shots: {target_mean:.1f} | "
            f"seasons [{seasons_str}] | "
            f"{date_min.date()} → {date_max.date()}"
        )

    return splits


# ==========================================================================
# 💾 SAVE
# ==========================================================================

def save_splits(splits: dict, path: str) -> None:
    """Save all splits to a single pickle file."""
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)

    with open(path, "wb") as f:
        pickle.dump(splits, f)

    print(f"\n💾 Splits saved to: {path}")
    print("   To reload:")
    print("   >>> import pickle")
    print(f"   >>> splits = pickle.load(open('{path}', 'rb'))")
    print("   >>> X_train, y_train = splits['train']['X'], splits['train']['y']")


# ==========================================================================
# 🚀 MAIN
# ==========================================================================

def main() -> None:
    df = load_and_inspect(FEATURES_FILE)
    X, y, context = separate_columns(df)
    splits = chronological_split(X, y, context)
    save_splits(splits, SPLITS_FILE)

    print("\n" + "=" * 65)
    print("✅ DONE — Splits ready for training")
    print("=" * 65)


if __name__ == "__main__":
    main()