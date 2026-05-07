"""
train_model.py
==============
Trains an XGBoost regression model to predict total shots in a PL match.

Pipeline:
  1. Load train/val splits
  2. Establish three baselines (must be beaten to validate the ML approach)
  3. Train XGBoost with regularized hyperparameters + early stopping
  4. Compare results against baselines
  5. Save the trained model

Why regression instead of classification?
  Predicting the exact shot count preserves ordinal information
  (40 shots ≠ 26 shots even if both are "over 25"). Any over/under
  threshold can be applied at inference time without retraining.

Baselines:
  1. Mean predictor    — always predict the training set mean
  2. Bookmaker rule   — threshold on odds sum
  3. Shot average rule — threshold on avg_shots_sum feature

Metrics used (regression):
  MAE  — Mean Absolute Error: average error in shots (most interpretable)
  RMSE — Root Mean Squared Error: penalizes large errors more
  R²   — Coefficient of determination: proportion of variance explained
  Corr — Pearson correlation between predicted and actual shot counts
"""

import os
import sys
import pickle

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import (
    SPLITS_FILE,
    MODEL_FILE,
    XGBOOST_PARAMS,
    EARLY_STOPPING_ROUNDS,
)


PLOTS_DIR = "plots"


# ==========================================================================
# 📂 LOAD SPLITS
# ==========================================================================

def load_splits(path: str) -> dict:
    """Load the train/val/test splits from pickle."""
    print("=" * 65)
    print("📂 LOADING SPLITS")
    print("=" * 65)

    with open(path, "rb") as f:
        splits = pickle.load(f)

    for name, split in splits.items():
        print(f"   {name.upper():<6}: {len(split['X']):4d} matches × {split['X'].shape[1]} features")

    return splits


# ==========================================================================
# 📊 REGRESSION METRICS
# ==========================================================================

def regression_metrics(y_true: pd.Series, y_pred: np.ndarray, name: str) -> dict:
    """Compute and display regression metrics."""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    corr = np.corrcoef(y_true, y_pred)[0, 1]

    print(f"\n{'─' * 65}")
    print(f"📊 {name}")
    print(f"{'─' * 65}")
    print(f"   MAE  : {mae:.3f} shots  (avg error in shot count)")
    print(f"   RMSE : {rmse:.3f} shots  (penalizes large errors)")
    print(f"   R²   : {r2:.4f}        (variance explained)")
    print(f"   Corr : {corr:.4f}        (prediction-actual correlation)")

    return {"mae": mae, "rmse": rmse, "r2": r2, "corr": corr}


# ==========================================================================
# 📏 BASELINE 1 — MEAN PREDICTOR
# ==========================================================================

def baseline_mean(splits: dict) -> dict:
    """
    Always predict the training set mean.
    This is the simplest possible model and sets the absolute minimum to beat.
    """
    print("\n" + "=" * 65)
    print("📏 BASELINE 1 — MEAN PREDICTOR")
    print("=" * 65)

    y_train = splits["train"]["y"]
    y_val = splits["val"]["y"]

    train_mean = y_train.mean()
    print(f"   Training mean: {train_mean:.2f} shots")
    print("   Strategy: always predict this value on validation")

    y_pred = np.full(len(y_val), train_mean)
    metrics = regression_metrics(y_val, y_pred, "Results on VALIDATION")

    return metrics


# ==========================================================================
# 💰 BASELINE 2 — BOOKMAKER ODDS RULE
# ==========================================================================

def baseline_odds(splits: dict) -> dict:
    """
    Simple linear rule based on bookmaker odds.

    The sum of home + away odds indicates match balance:
    low sum = unbalanced (favorite vs underdog)
    high sum = balanced (two evenly matched teams)

    We find the best linear mapping from odds_sum → predicted shots
    on the training set, then apply it to validation.
    """
    print("\n" + "=" * 65)
    print("💰 BASELINE 2 — BOOKMAKER ODDS RULE")
    print("=" * 65)

    X_train = splits["train"]["X"]
    y_train = splits["train"]["y"]
    X_val = splits["val"]["X"]
    y_val = splits["val"]["y"]

    odds_sum_train = X_train["odds_home"] + X_train["odds_away"]
    odds_sum_val = X_val["odds_home"] + X_val["odds_away"]

    # Fit a simple linear regression: total_shots = a * odds_sum + b
    from numpy.polynomial.polynomial import polyfit
    b, a = polyfit(odds_sum_train, y_train, 1)
    y_pred = a * odds_sum_val + b

    print(f"   Linear fit: total_shots = {a:.3f} × odds_sum + {b:.3f}")

    metrics = regression_metrics(y_val, y_pred, "Results on VALIDATION")

    return metrics


# ==========================================================================
# ⚽ BASELINE 3 — SHOT AVERAGE RULE
# ==========================================================================

def baseline_shot_average(splits: dict) -> dict:
    """
    Use avg_shots_sum as the prediction.

    Rationale: if both teams have historically produced many shots,
    their match will likely produce many shots. This is the most obvious
    single-feature predictor.
    """
    print("\n" + "=" * 65)
    print("⚽ BASELINE 3 — SHOT AVERAGE RULE")
    print("=" * 65)

    X_val = splits["val"]["X"]
    y_val = splits["val"]["y"]

    # avg_shots_sum = avg_shots_for_home + avg_shots_for_away
    # It estimates how many shots the match should produce based on team history
    y_pred = X_val["avg_shots_sum"].values

    print("   Strategy: directly use avg_shots_sum as the predicted shot count")
    print(f"   This feature mean on val: {y_pred.mean():.2f} shots")

    metrics = regression_metrics(y_val, y_pred, "Results on VALIDATION")

    return metrics


# ==========================================================================
# 🎯 XGBOOST TRAINING
# ==========================================================================

def train_xgboost(splits: dict) -> xgb.XGBRegressor:
    """
    Train XGBoost regression model with early stopping.

    Key regularization choices to prevent overfitting (~1500 training samples):
      max_depth=3       → shallow trees, fewer interaction effects
      min_child_weight=20 → each leaf needs 20+ samples
      learning_rate=0.02  → slow learning, more stable
      reg_alpha=1.0     → L1 (encourages sparse feature use)
      reg_lambda=3.0    → L2 (smooths weights)
    """
    print("\n" + "=" * 65)
    print("🎯 XGBOOST REGRESSION TRAINING")
    print("=" * 65)

    X_train = splits["train"]["X"]
    y_train = splits["train"]["y"]
    X_val = splits["val"]["X"]
    y_val = splits["val"]["y"]

    print("\n   Hyperparameters:")
    for key, val in XGBOOST_PARAMS.items():
        print(f"      {key:<22}: {val}")
    print(f"      {'early_stopping_rounds':<22}: {EARLY_STOPPING_ROUNDS}")

    model = xgb.XGBRegressor(
        **XGBOOST_PARAMS,
        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
    )

    print("\n   Training...")
    model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train), (X_val, y_val)],
        verbose=False,
    )

    n_trees = model.best_iteration + 1
    print(f"   ✅ Training complete")
    print(f"   🌳 Trees used: {n_trees} / {XGBOOST_PARAMS['n_estimators']}")

    if n_trees < 50:
        print("      ⚠️  Very few trees — signal may be weak")
    elif n_trees < XGBOOST_PARAMS["n_estimators"]:
        print("      ✅ Early stopping triggered — healthy training")
    else:
        print("      ⚠️  Max trees reached — consider increasing n_estimators")

    return model


# ==========================================================================
# 🌟 FEATURE IMPORTANCE
# ==========================================================================

def feature_importance(model: xgb.XGBRegressor, X_train: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
    """Display and return feature importance ranked by gain."""
    print("\n" + "=" * 65)
    print(f"🌟 FEATURE IMPORTANCE (TOP {top_n} by gain)")
    print("=" * 65)

    scores = model.get_booster().get_score(importance_type="gain")
    df_imp = pd.DataFrame(
        [(feat, score) for feat, score in scores.items()],
        columns=["feature", "importance"],
    ).sort_values("importance", ascending=False).reset_index(drop=True)

    total = df_imp["importance"].sum()
    df_imp["pct"] = df_imp["importance"] / total * 100

    print(f"\n   {'Rank':<6}{'Feature':<32}{'Gain':>10}{'%':>8}")
    print(f"   {'-' * 56}")
    for i, row in df_imp.head(top_n).iterrows():
        print(f"   {i+1:<6}{row['feature']:<32}{row['importance']:>10.2f}{row['pct']:>7.1f}%")

    unused = set(X_train.columns) - set(df_imp["feature"])
    if unused:
        print(f"\n   ⚠️  {len(unused)} features never used: {sorted(unused)}")
    else:
        print(f"\n   ✅ All features used at least once")

    return df_imp


def plot_feature_importance(df_imp: pd.DataFrame, output_path: str, top_n: int = 20) -> None:
    """Save a horizontal bar chart of feature importance."""
    os.makedirs(PLOTS_DIR, exist_ok=True)
    df_plot = df_imp.head(top_n).iloc[::-1]

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(df_plot["feature"], df_plot["pct"], color="#2C3E50")
    ax.set_xlabel("Importance (% of total gain)")
    ax.set_title(f"Top {top_n} Features — XGBoost Regression")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=100, bbox_inches="tight")
    plt.close()
    print(f"   📊 Plot saved: {output_path}")


def plot_learning_curve(model: xgb.XGBRegressor, output_path: str) -> None:
    """Save the train/val MAE learning curve."""
    os.makedirs(PLOTS_DIR, exist_ok=True)
    results = model.evals_result()
    metric = list(results["validation_0"].keys())[0]

    train_scores = results["validation_0"][metric]
    val_scores = results["validation_1"][metric]
    epochs = range(len(train_scores))

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(epochs, train_scores, label="Train", color="#2980B9")
    ax.plot(epochs, val_scores, label="Validation", color="#E67E22")
    ax.axvline(x=model.best_iteration, color="red", linestyle="--",
               alpha=0.6, label=f"Best tree ({model.best_iteration + 1})")
    ax.set_xlabel("Number of trees")
    ax.set_ylabel(metric.upper())
    ax.set_title("Learning Curve — XGBoost Regression")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=100, bbox_inches="tight")
    plt.close()
    print(f"   📈 Learning curve saved: {output_path}")


# ==========================================================================
# 📋 COMPARISON TABLE
# ==========================================================================

def compare_to_baselines(metrics_val: dict, baseline_metrics: dict) -> None:
    """Print a comparison table of XGBoost vs all baselines."""
    print("\n" + "=" * 65)
    print("📋 COMPARISON: XGBOOST VS BASELINES (on VAL)")
    print("=" * 65)

    print(f"\n   {'Model':<35} {'MAE':>8} {'RMSE':>8} {'R²':>8} {'Corr':>8}")
    print(f"   {'-' * 67}")

    for name, m in baseline_metrics.items():
        print(f"   {name:<35} {m['mae']:>7.3f}  {m['rmse']:>7.3f}  {m['r2']:>7.4f}  {m['corr']:>7.4f}")

    print(f"   {'-' * 67}")
    xgb_row = metrics_val
    print(
        f"   {'XGBoost Regression':<35} "
        f"{xgb_row['mae']:>7.3f}  "
        f"{xgb_row['rmse']:>7.3f}  "
        f"{xgb_row['r2']:>7.4f}  "
        f"{xgb_row['corr']:>7.4f}"
    )

    # Verdict based on MAE vs best baseline
    best_baseline_mae = min(m["mae"] for m in baseline_metrics.values())
    delta = best_baseline_mae - xgb_row["mae"]

    print(f"\n   💡 VERDICT (MAE, lower is better):")
    if delta > 0.5:
        print(f"   ✅ XGBoost beats the best baseline by {delta:.3f} shots MAE")
        print(f"      The model adds real predictive value beyond simple rules")
    elif delta > 0:
        print(f"   🟡 XGBoost marginally better than baselines (+{delta:.3f} shots MAE)")
        print(f"      Further feature engineering may help")
    else:
        print(f"   🔴 XGBoost worse than best baseline by {abs(delta):.3f} shots MAE")
        print(f"      Consider: more features, different model, or different target")


# ==========================================================================
# 💾 SAVE MODEL
# ==========================================================================

def save_model(model: xgb.XGBRegressor, path: str) -> None:
    """Save the trained model to disk."""
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)

    with open(path, "wb") as f:
        pickle.dump(model, f)

    print(f"\n💾 Model saved: {path}")


# ==========================================================================
# 🚀 MAIN
# ==========================================================================

def main() -> None:
    # 1. Load splits
    splits = load_splits(SPLITS_FILE)

    # 2. Baselines (evaluated on validation)
    print("\n" + "=" * 65)
    print("📏 ESTABLISHING BASELINES")
    print("=" * 65)

    baseline_metrics = {
        "Baseline 1 (mean predictor)   ": baseline_mean(splits),
        "Baseline 2 (bookmaker odds)   ": baseline_odds(splits),
        "Baseline 3 (shot average rule)": baseline_shot_average(splits),
    }

    # 3. Train XGBoost
    model = train_xgboost(splits)

    # 4. Evaluate on train + val
    print("\n" + "=" * 65)
    print("📊 EVALUATION")
    print("=" * 65)

    y_train_pred = model.predict(splits["train"]["X"])
    y_val_pred = model.predict(splits["val"]["X"])

    metrics_train = regression_metrics(
        splits["train"]["y"], y_train_pred, "TRAIN"
    )
    metrics_val = regression_metrics(
        splits["val"]["y"], y_val_pred, "VALIDATION"
    )

    # Overfitting check
    delta_mae = metrics_val["mae"] - metrics_train["mae"]
    print(f"\n   📉 Overfitting check (MAE gap):")
    print(f"      Train MAE : {metrics_train['mae']:.3f}")
    print(f"      Val   MAE : {metrics_val['mae']:.3f}")
    print(f"      Gap       : {delta_mae:+.3f} shots")
    if delta_mae < 0.5:
        print(f"      ✅ Minimal overfitting")
    elif delta_mae < 1.0:
        print(f"      ⚠️  Moderate overfitting")
    else:
        print(f"      🔴 Significant overfitting")

    # 5. Feature importance
    df_imp = feature_importance(model, splits["train"]["X"])
    plot_feature_importance(df_imp, os.path.join(PLOTS_DIR, "feature_importance.png"))
    plot_learning_curve(model, os.path.join(PLOTS_DIR, "learning_curve.png"))

    # 6. Comparison vs baselines
    compare_to_baselines(metrics_val, baseline_metrics)

    # 7. Save model
    save_model(model, MODEL_FILE)

    print("\n" + "=" * 65)
    print("✅ TRAINING COMPLETE — Run evaluate.py for full analysis")
    print("=" * 65)


if __name__ == "__main__":
    main()
