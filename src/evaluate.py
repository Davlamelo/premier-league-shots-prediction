"""
evaluate.py
===========
Comprehensive model evaluation on the test set (never seen during training).

This script:
  1. Loads the trained model and test split
  2. Evaluates regression performance (MAE, RMSE, R², correlation)
  3. Converts regression predictions to over/under probabilities
  4. Simulates a betting strategy using prediction margins as confidence
  5. Plots prediction vs actual distribution
  6. Reports honest conclusions

Why the test set is used only here:
  The test set was never touched during training or hyperparameter tuning.
  It represents the true generalization performance of the model on unseen
  data — equivalent to running the model in production on future matches.

Betting strategy:
  The model predicts total shots (e.g. 27.3).
  We can bet "over 25" if the prediction is sufficiently above 25.
  The margin (predicted - threshold) serves as a confidence signal:
    margin > 3 shots → high confidence over → bet
    margin < -3 shots → high confidence under → (extension, not shown)
"""

import os
import sys
import pickle

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import (
    SPLITS_FILE,
    MODEL_FILE,
    FEATURES_TO_DROP,
)

PLOTS_DIR = "plots"
BETTING_THRESHOLDS = [25, 23]     # Over/under thresholds to evaluate
CONFIDENCE_MARGINS = [1, 2, 3, 4, 5]  # Min prediction margin to bet
AVERAGE_ODDS = 1.85                # Assumed bookmaker odds for simulation


# ==========================================================================
# 📂 LOAD
# ==========================================================================

def load_model_and_splits(model_path: str, splits_path: str) -> tuple:
    """Load trained model and splits from disk."""
    print("=" * 65)
    print("📂 LOADING MODEL AND TEST SPLIT")
    print("=" * 65)

    with open(model_path, "rb") as f:
        model = pickle.load(f)

    with open(splits_path, "rb") as f:
        splits = pickle.load(f)

    # Apply feature drop consistently
    for split in splits.values():
        cols_to_drop = [c for c in FEATURES_TO_DROP if c in split["X"].columns]
        split["X"] = split["X"].drop(columns=cols_to_drop)

    print(f"   Model    : {model_path}")
    print(f"   Test set : {len(splits['test']['X'])} matches × {splits['test']['X'].shape[1]} features")
    print(f"   Seasons  : {splits['test']['seasons']}")

    return model, splits


# ==========================================================================
# 📊 REGRESSION EVALUATION
# ==========================================================================

def evaluate_regression(model, splits: dict) -> dict:
    """Evaluate regression metrics on train, val, and test sets."""
    print("\n" + "=" * 65)
    print("📊 REGRESSION EVALUATION")
    print("=" * 65)

    results = {}

    for split_name in ["train", "val", "test"]:
        X = splits[split_name]["X"]
        y = splits[split_name]["y"]
        y_pred = model.predict(X)

        mae = mean_absolute_error(y, y_pred)
        rmse = np.sqrt(mean_squared_error(y, y_pred))
        r2 = r2_score(y, y_pred)
        corr = np.corrcoef(y, y_pred)[0, 1]

        results[split_name] = {
            "y_true": y.values,
            "y_pred": y_pred,
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
            "corr": corr,
        }

    # Summary table
    print(f"\n   {'Split':<12} {'MAE':>8} {'RMSE':>8} {'R²':>8} {'Corr':>8} {'N':>6}")
    print(f"   {'-' * 52}")
    for name, m in results.items():
        n = len(m["y_true"])
        marker = " ← FINAL SCORE" if name == "test" else ""
        print(
            f"   {name.upper():<12} "
            f"{m['mae']:>7.3f}  "
            f"{m['rmse']:>7.3f}  "
            f"{m['r2']:>7.4f}  "
            f"{m['corr']:>7.4f}  "
            f"{n:>5}{marker}"
        )

    # Interpretation
    test_mae = results["test"]["mae"]
    print(f"\n   💡 Interpretation:")
    print(f"      On average, the model is off by {test_mae:.2f} shots per match.")
    if test_mae < 4.0:
        print(f"      ✅ Good accuracy for shot prediction")
    elif test_mae < 5.0:
        print(f"      🟡 Moderate accuracy — usable for high-confidence betting")
    else:
        print(f"      🔴 High error — predictions may not be reliable enough")

    return results


# ==========================================================================
# 🎲 BETTING STRATEGY SIMULATION
# ==========================================================================

def simulate_betting(model, splits: dict) -> None:
    """
    Simulate a betting strategy using prediction margins as confidence.

    For each threshold T (e.g. 25 shots):
      - The model predicts total_shots = P
      - Bet "over T" only if P > T + margin
      - margin = confidence buffer in shots

    Higher margin = fewer bets but higher precision.

    Results are shown on the TEST set only (never seen during training).
    """
    print("\n" + "=" * 65)
    print("🎲 BETTING STRATEGY SIMULATION (TEST SET)")
    print("=" * 65)

    X_test = splits["test"]["X"]
    y_test = splits["test"]["y"].values
    y_pred = model.predict(X_test)

    for threshold in BETTING_THRESHOLDS:
        print(f"\n   {'─' * 58}")
        print(f"   Over/Under threshold: {threshold} shots | Odds: {AVERAGE_ODDS}")
        print(f"   {'─' * 58}")

        actual_over = (y_test > threshold).astype(int)
        base_rate = actual_over.mean() * 100
        print(f"   Base rate (% over {threshold}): {base_rate:.1f}%")
        print()

        print(f"   {'Margin':>8} {'Bets':>6} {'% test':>8} {'Prec':>8} {'ROI':>10}")
        print(f"   {'-' * 44}")

        for margin in CONFIDENCE_MARGINS:
            # Bet "over" only when prediction exceeds threshold by at least margin
            bet_mask = y_pred > (threshold + margin)
            n_bets = bet_mask.sum()

            if n_bets == 0:
                print(f"   {margin:>+8d} {n_bets:>6}   {'—':>8}   {'—':>8}   {'—':>10}")
                continue

            tp = ((bet_mask) & (actual_over == 1)).sum()
            fp = ((bet_mask) & (actual_over == 0)).sum()
            precision = tp / n_bets
            pct_test = n_bets / len(y_test) * 100

            profit = tp * (AVERAGE_ODDS - 1) - fp * 1.0
            roi = profit / n_bets * 100

            roi_str = f"{roi:+.1f}%"
            marker = " ✅" if roi > 0 else " ❌"

            print(
                f"   {margin:>+8d} {n_bets:>6} {pct_test:>7.1f}% "
                f"{precision * 100:>7.1f}% "
                f"{roi_str:>10}{marker}"
            )

    print(f"\n   ℹ️  Margin = minimum shots the prediction must exceed the threshold")
    print(f"       e.g. threshold=25, margin=3: bet only when predicted shots > 28")


# ==========================================================================
# 📈 PLOTS
# ==========================================================================

def plot_predicted_vs_actual(results: dict, output_path: str) -> None:
    """Scatter plot of predicted vs actual shot counts."""
    os.makedirs(PLOTS_DIR, exist_ok=True)

    y_true = results["test"]["y_true"]
    y_pred = results["test"]["y_pred"]
    mae = results["test"]["mae"]
    corr = results["test"]["corr"]

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(y_true, y_pred, alpha=0.4, color="#2980B9", s=20, label="Matches")

    lim_min = min(y_true.min(), y_pred.min()) - 2
    lim_max = max(y_true.max(), y_pred.max()) + 2
    ax.plot([lim_min, lim_max], [lim_min, lim_max],
            color="red", linestyle="--", alpha=0.6, label="Perfect prediction")

    ax.set_xlabel("Actual total shots")
    ax.set_ylabel("Predicted total shots")
    ax.set_title(f"Predicted vs Actual — Test Set\nMAE={mae:.2f} shots | Corr={corr:.3f}")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=100, bbox_inches="tight")
    plt.close()
    print(f"   📈 Predicted vs actual saved: {output_path}")


def plot_error_distribution(results: dict, output_path: str) -> None:
    """Histogram of prediction errors on the test set."""
    os.makedirs(PLOTS_DIR, exist_ok=True)

    errors = results["test"]["y_pred"] - results["test"]["y_true"]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(errors, bins=30, color="#2980B9", edgecolor="white", alpha=0.8)
    ax.axvline(x=0, color="red", linestyle="--", alpha=0.6, label="Zero error")
    ax.axvline(x=errors.mean(), color="orange", linestyle="--",
               alpha=0.8, label=f"Mean error ({errors.mean():.2f})")
    ax.set_xlabel("Prediction error (predicted − actual shots)")
    ax.set_ylabel("Number of matches")
    ax.set_title("Error Distribution — Test Set")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=100, bbox_inches="tight")
    plt.close()
    print(f"   📊 Error distribution saved: {output_path}")


# ==========================================================================
# 📝 HONEST CONCLUSIONS
# ==========================================================================

def print_conclusions(results: dict) -> None:
    """Print honest conclusions about model performance."""
    print("\n" + "=" * 65)
    print("📝 CONCLUSIONS")
    print("=" * 65)

    test_mae = results["test"]["mae"]
    test_corr = results["test"]["corr"]

    print(f"""
   Key findings:

   1. PREDICTION ACCURACY
      The model predicts total shots with a MAE of {test_mae:.2f} shots.
      Given that PL matches average 25.4 shots (σ = 5.8), this represents
      an error of approximately {test_mae / 5.8 * 100:.0f}% of the standard deviation.

   2. CORRELATION
      Pearson correlation between predictions and actuals: {test_corr:.3f}
      {"✅ Meaningful positive correlation" if test_corr > 0.3 else "🟡 Weak correlation — shot totals are highly stochastic"}

   3. BETTING APPLICATION
      Shot totals in football are inherently noisy. Even professional
      bookmakers price over/under markets close to 50/50, indicating a
      structural ceiling on predictability (~55-60% accuracy).

      The regression approach (predict exact shots, apply threshold later)
      is more flexible than binary classification and allows selecting
      high-confidence bets where the model's prediction exceeds the
      threshold by a comfortable margin.

   4. HONEST LIMITATIONS
      - Model trained on public data only (no lineup or injury information)
      - ~2000 training matches is relatively small for ML
      - Shot counts have high variance; some of it is irreducible randomness
      - Results should be validated on a live betting paper-trade before
        any real money is used

   5. VALUE OF THIS PROJECT
      Regardless of betting performance, this project demonstrates:
      - End-to-end ML pipeline (scraping → features → model → evaluation)
      - Proper temporal validation (chronological splits, no data leakage)
      - Rigorous baseline comparison
      - Honest evaluation of model limitations
    """)


# ==========================================================================
# 🚀 MAIN
# ==========================================================================

def main() -> None:
    # 1. Load
    model, splits = load_model_and_splits(MODEL_FILE, SPLITS_FILE)

    # 2. Regression evaluation
    results = evaluate_regression(model, splits)

    # 3. Betting strategy simulation
    simulate_betting(model, splits)

    # 4. Plots
    print("\n" + "=" * 65)
    print("📈 GENERATING PLOTS")
    print("=" * 65)

    plot_predicted_vs_actual(results, os.path.join(PLOTS_DIR, "predicted_vs_actual.png"))
    plot_error_distribution(results, os.path.join(PLOTS_DIR, "error_distribution.png"))

    # 5. Conclusions
    print_conclusions(results)

    print("=" * 65)
    print("✅ EVALUATION COMPLETE")
    print("=" * 65)


if __name__ == "__main__":
    main()
