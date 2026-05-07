"""
feature_builder.py
==================
Engineers all features from the raw match dataset produced by scraper.py.

No internet connection required — all computations are purely mathematical
operations on the raw Excel file.

Features engineered (43 total):
  - Season-scoped cumulative averages (shots, possession) — reset each season
  - Cross-season rolling form (last 5 matches)
  - Dynamic league standings (points + rank before each match)
  - Rest days across all competitions
  - Head-to-head statistics (generalized + strict home/away)
  - Promoted team flags
  - Bookmaker odds and derived ratios
  - Derived features (differences, ratios, trends)

Target:
  total_shots (regression) — the total number of shots in the match.
  This replaces the binary classification target used in earlier iterations.
  Regression preserves ordinal information and allows flexible threshold
  application at inference time.

Pipeline order (critical for correctness):
  1. Load raw data (all competitions)
  2. Compute rest days   ← uses all competitions
  3. Filter Premier League only
  4. Detect seasons + matchdays
  5. Cumulative shot averages (season-scoped)
  6. Cumulative possession averages (season-scoped)
  7. Recent form (cross-season rolling window)
  8. Dynamic standings (points + rank)
  9. Promoted team detection
  10. Head-to-head statistics
  11. Derived features + target
  12. Final cleanup (remove data leakage, NaN handling)
  13. Warm-up + matchday filter
  14. Export
"""

import os
import sys
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import PatternFill, Font, Alignment, Border, Side

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import (
    RAW_DATA_FILE,
    FEATURES_FILE,
    TRAINING_START_DATE,
    MIN_MATCHDAY,
    EXCLUDED_SEASONS,
    FORM_WINDOW,
)


# ==========================================================================
# 📂 LOAD
# ==========================================================================

def load_raw_data(path: str) -> pd.DataFrame:
    """Load and sort the raw match dataset."""
    print(f"📂 Loading raw data from {path}...")

    df = pd.read_excel(path)
    df = df.sort_values("date").reset_index(drop=True)

    pl_count = (df["competition"] == "Premier League").sum()
    print(f"   {len(df)} total matches loaded ({pl_count} Premier League)")
    print(f"   Period: {df['date'].min().date()} → {df['date'].max().date()}")

    return df


# ==========================================================================
# 😴 REST DAYS (computed on all competitions)
# ==========================================================================

def add_rest_days(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute days of rest for each team before each match.

    Uses ALL competitions — a Champions League match on Wednesday
    counts as a rest day reduction for Saturday's PL match.

    Returns the dataframe with three new columns:
      rest_days_home, rest_days_away, rest_diff
    """
    print("😴 Computing rest days (all competitions)...")

    # Long format: each match appears twice (once per team)
    df_home = df[["match_id", "date", "home_team_id"]].rename(
        columns={"home_team_id": "team_id"}
    )
    df_away = df[["match_id", "date", "away_team_id"]].rename(
        columns={"away_team_id": "team_id"}
    )
    df_long = pd.concat([df_home, df_away]).sort_values(["team_id", "date"])

    # Days since previous match for each team
    df_long["rest_days"] = df_long.groupby("team_id")["date"].diff().dt.days

    # Merge back
    df = df.merge(
        df_long[["match_id", "team_id", "rest_days"]].rename(
            columns={"team_id": "home_team_id", "rest_days": "rest_days_home"}
        ),
        on=["match_id", "home_team_id"],
        how="left",
    )

    df = df.merge(
        df_long[["match_id", "team_id", "rest_days"]].rename(
            columns={"team_id": "away_team_id", "rest_days": "rest_days_away"}
        ),
        on=["match_id", "away_team_id"],
        how="left",
    )

    df["rest_diff"] = df["rest_days_home"] - df["rest_days_away"]

    return df


# ==========================================================================
# 🎯 FILTER PREMIER LEAGUE
# ==========================================================================

def filter_premier_league(df: pd.DataFrame) -> pd.DataFrame:
    """
    Keep only Premier League matches.

    Called AFTER rest day computation so that non-PL matches contribute
    to the rest day calculation.
    """
    print("🎯 Filtering Premier League matches...")

    before = len(df)
    df = df[df["competition"] == "Premier League"].reset_index(drop=True)
    df = df.drop(columns=["competition"])

    print(f"   {before} → {len(df)} matches ({before - len(df)} non-PL removed)")

    return df


# ==========================================================================
# 📅 SEASON + MATCHDAY DETECTION
# ==========================================================================

def add_season_matchday(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detect the football season for each match and compute matchday numbers.

    Season logic:
      month >= 8 (August–December) → season year = calendar year
      month <  8 (January–July)    → season year = calendar year - 1

    Using month >= 8 (not 7) correctly handles the 2019-2020 COVID season,
    which was postponed and resumed in June–July 2020. Matches played in
    July 2020 belong to the 2019-2020 season (year 2019), not 2020-2021.

    Matchday: total matches played by a team so far this season (home + away).
    """
    print("📅 Computing seasons and matchdays...")

    # Defensive sort (merges in previous steps may have reordered rows)
    df = df.sort_values("date").reset_index(drop=True)

    # Season year → sequential index (0, 1, 2, ...)
    df["season_year"] = df["date"].apply(lambda d: d.year if d.month >= 8 else d.year - 1)
    years = sorted(df["season_year"].unique())
    df["season"] = df["season_year"].map({y: i for i, y in enumerate(years)})
    df = df.drop(columns=["season_year"])

    # Matchday via long format
    df_home = df[["match_id", "date", "season", "home_team"]].rename(
        columns={"home_team": "team"}
    )
    df_away = df[["match_id", "date", "season", "away_team"]].rename(
        columns={"away_team": "team"}
    )
    df_long = pd.concat([df_home, df_away]).sort_values(["season", "team", "date"])
    df_long["matchday"] = df_long.groupby(["season", "team"]).cumcount() + 1

    df = df.merge(
        df_long[["match_id", "team", "matchday"]].rename(
            columns={"team": "home_team", "matchday": "matchday_home"}
        ),
        on=["match_id", "home_team"],
        how="left",
    )

    df = df.merge(
        df_long[["match_id", "team", "matchday"]].rename(
            columns={"team": "away_team", "matchday": "matchday_away"}
        ),
        on=["match_id", "away_team"],
        how="left",
    )

    df["matchday"] = ((df["matchday_home"] + df["matchday_away"]) / 2).round().astype(int)

    n_seasons = df["season"].nunique()
    print(f"   {n_seasons} seasons detected | Max matchday: {df['matchday'].max()} (expected: 38)")

    return df


# ==========================================================================
# 📊 CUMULATIVE SHOT AVERAGES (season-scoped)
# ==========================================================================

def add_shot_averages(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cumulative shot averages BEFORE each match, reset each season.

    Using (season, team) as key instead of (team,) ensures automatic
    season reset — the averages start fresh from zero each August.

    Four features:
      avg_shots_for_home    — shots scored by home team at home this season
      avg_shots_against_home — shots conceded by home team at home this season
      avg_shots_for_away    — shots scored by away team in away matches this season
      avg_shots_against_away — shots conceded by away team in away matches this season
    """
    print("📊 Computing cumulative shot averages (season-scoped)...")

    df = df.sort_values("date").reset_index(drop=True)

    for col in ["avg_shots_for_home", "avg_shots_against_home",
                "avg_shots_for_away", "avg_shots_against_away"]:
        df[col] = None

    home_stats: dict = {}  # (season, team) → {count, for, against}
    away_stats: dict = {}

    for i in df.index:
        try:
            shots_h = int(df.at[i, "shots_home"])
            shots_a = int(df.at[i, "shots_away"])
        except (ValueError, TypeError):
            continue

        s = df.at[i, "season"]
        home = df.at[i, "home_team"]
        away = df.at[i, "away_team"]

        h = home_stats.get((s, home), {"count": 0, "for": 0, "against": 0})
        a = away_stats.get((s, away), {"count": 0, "for": 0, "against": 0})

        # Write averages BEFORE this match
        if h["count"] > 0:
            df.at[i, "avg_shots_for_home"] = round(h["for"] / h["count"], 2)
            df.at[i, "avg_shots_against_home"] = round(h["against"] / h["count"], 2)

        if a["count"] > 0:
            df.at[i, "avg_shots_for_away"] = round(a["for"] / a["count"], 2)
            df.at[i, "avg_shots_against_away"] = round(a["against"] / a["count"], 2)

        # Update AFTER
        h["count"] += 1; h["for"] += shots_h; h["against"] += shots_a
        a["count"] += 1; a["for"] += shots_a; a["against"] += shots_h
        home_stats[(s, home)] = h
        away_stats[(s, away)] = a

    return df


# ==========================================================================
# ⚽ CUMULATIVE POSSESSION AVERAGES (season-scoped)
# ==========================================================================

def add_possession_averages(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cumulative possession averages BEFORE each match, reset each season.

    Four features:
      avg_poss_home, avg_poss_conceded_home,
      avg_poss_away, avg_poss_conceded_away
    """
    print("⚽ Computing cumulative possession averages (season-scoped)...")

    df = df.sort_values("date").reset_index(drop=True)

    for col in ["avg_poss_home", "avg_poss_conceded_home",
                "avg_poss_away", "avg_poss_conceded_away"]:
        df[col] = None

    home_stats: dict = {}
    away_stats: dict = {}

    for i in df.index:
        try:
            poss_h = int(df.at[i, "possession_home"])
            poss_a = int(df.at[i, "possession_away"])
        except (ValueError, TypeError):
            continue

        s = df.at[i, "season"]
        home = df.at[i, "home_team"]
        away = df.at[i, "away_team"]

        h = home_stats.get((s, home), {"count": 0, "for": 0, "against": 0})
        a = away_stats.get((s, away), {"count": 0, "for": 0, "against": 0})

        if h["count"] > 0:
            df.at[i, "avg_poss_home"] = round(h["for"] / h["count"], 2)
            df.at[i, "avg_poss_conceded_home"] = round(h["against"] / h["count"], 2)

        if a["count"] > 0:
            df.at[i, "avg_poss_away"] = round(a["for"] / a["count"], 2)
            df.at[i, "avg_poss_conceded_away"] = round(a["against"] / a["count"], 2)

        h["count"] += 1; h["for"] += poss_h; h["against"] += poss_a
        a["count"] += 1; a["for"] += poss_a; a["against"] += poss_h
        home_stats[(s, home)] = h
        away_stats[(s, away)] = a

    return df


# ==========================================================================
# 🔥 RECENT FORM (cross-season rolling window)
# ==========================================================================

def add_recent_form(df: pd.DataFrame) -> pd.DataFrame:
    """
    Rolling shot statistics over the last FORM_WINDOW matches (cross-season).

    Cross-season by design: at the start of a new season, recent form
    includes late matches from the previous season. This provides a warm
    starting point rather than empty features on matchday 1.

    Six features per team:
      form_avg_shots_home / form_avg_shots_away
      form_std_shots_home / form_std_shots_away
      form_med_shots_home / form_med_shots_away
    """
    print(f"🔥 Computing recent form ({FORM_WINDOW} last matches, cross-season)...")

    df = df.sort_values("date").reset_index(drop=True)

    for col in ["form_avg_shots_home", "form_std_shots_home", "form_med_shots_home",
                "form_avg_shots_away", "form_std_shots_away", "form_med_shots_away"]:
        df[col] = np.nan

    teams = pd.unique(df[["home_team", "away_team"]].values.ravel())

    for team in teams:
        mask = (df["home_team"] == team) | (df["away_team"] == team)
        team_indices = df[mask].index.tolist()
        history = []

        for idx in team_indices:
            is_home = df.loc[idx, "home_team"] == team
            col_suffix = "home" if is_home else "away"
            shots_col = "shots_home" if is_home else "shots_away"

            try:
                shots = float(str(df.loc[idx, shots_col]).replace(",", "."))
                if np.isnan(shots):
                    continue
            except (ValueError, TypeError):
                continue

            # Compute BEFORE adding current match
            if len(history) >= FORM_WINDOW:
                last_n = history[-FORM_WINDOW:]
                df.loc[idx, f"form_avg_shots_{col_suffix}"] = round(np.mean(last_n), 2)
                df.loc[idx, f"form_std_shots_{col_suffix}"] = round(np.std(last_n), 2)
                df.loc[idx, f"form_med_shots_{col_suffix}"] = round(np.median(last_n), 2)

            history.append(shots)

    return df


# ==========================================================================
# 🏆 DYNAMIC STANDINGS (points + rank)
# ==========================================================================

def add_standings(df: pd.DataFrame) -> pd.DataFrame:
    """
    Dynamic league table computed BEFORE each match, per season.

    Features:
      points_home, points_away — accumulated points
      rank_home, rank_away     — position in the table (1 = leader)
      points_gap               — absolute points difference
      rank_gap                 — absolute rank difference
    """
    print("🏆 Computing dynamic standings...")

    df = df.sort_values("date").reset_index(drop=True)

    standings: dict = {}
    pts_home, pts_away, rank_home, rank_away = [], [], [], []

    for i, row in df.iterrows():
        s = row["season"]

        if s not in standings:
            standings[s] = {}

        home = row["home_team"]
        away = row["away_team"]

        standings[s].setdefault(home, 0)
        standings[s].setdefault(away, 0)

        # Points BEFORE the match
        pts_home.append(standings[s][home])
        pts_away.append(standings[s][away])

        # Rank BEFORE the match
        sorted_teams = sorted(standings[s].items(), key=lambda x: x[1], reverse=True)
        ranks = {team: idx + 1 for idx, (team, _) in enumerate(sorted_teams)}
        rank_home.append(ranks.get(home, len(sorted_teams) + 1))
        rank_away.append(ranks.get(away, len(sorted_teams) + 1))

        # Update points AFTER
        if row["home_score"] > row["away_score"]:
            standings[s][home] += 3
        elif row["home_score"] < row["away_score"]:
            standings[s][away] += 3
        else:
            standings[s][home] += 1
            standings[s][away] += 1

    df["points_home"] = pts_home
    df["points_away"] = pts_away
    df["rank_home"] = rank_home
    df["rank_away"] = rank_away
    df["points_gap"] = abs(df["points_home"] - df["points_away"])
    df["rank_gap"] = abs(df["rank_home"] - df["rank_away"])

    return df


# ==========================================================================
# 🆕 PROMOTED TEAM DETECTION
# ==========================================================================

def add_promoted_teams(df: pd.DataFrame) -> pd.DataFrame:
    """
    Flag teams that are newly promoted this season (not present last season).

    Two binary features:
      promoted_home — 1 if home team is promoted this season
      promoted_away — 1 if away team is promoted this season

    Note: for the very first season in the dataset, no detection is possible
    (no prior season to compare against). This is handled by the warm-up period
    — we start collecting from 2015 but only train from 2018.
    """
    print("🆕 Detecting promoted teams...")

    df = df.sort_values("date").reset_index(drop=True)

    # Teams per season
    teams_by_season: dict = {}
    for s in sorted(df["season"].unique()):
        mask = df["season"] == s
        teams_by_season[s] = (
            set(df[mask]["home_team"].unique()) | set(df[mask]["away_team"].unique())
        )

    # Promoted = present in season N but absent in season N-1
    promoted_by_season: dict = {}
    sorted_seasons = sorted(teams_by_season.keys())
    for idx, s in enumerate(sorted_seasons):
        if idx == 0:
            promoted_by_season[s] = set()
        else:
            prev_s = sorted_seasons[idx - 1]
            promoted_by_season[s] = teams_by_season[s] - teams_by_season[prev_s]

    for s in sorted_seasons:
        n = len(promoted_by_season[s])
        if n > 0:
            print(f"   Season {s}: {n} promoted → {sorted(promoted_by_season[s])}")

    df["promoted_home"] = df.apply(
        lambda r: int(r["home_team"] in promoted_by_season[r["season"]]), axis=1
    )
    df["promoted_away"] = df.apply(
        lambda r: int(r["away_team"] in promoted_by_season[r["season"]]), axis=1
    )
    df["match_with_promoted"] = ((df["promoted_home"] == 1) | (df["promoted_away"] == 1)).astype(int)
    df["match_between_promoted"] = ((df["promoted_home"] == 1) & (df["promoted_away"] == 1)).astype(int)

    return df


# ==========================================================================
# 🤝 HEAD-TO-HEAD
# ==========================================================================

def add_h2h(df: pd.DataFrame) -> pd.DataFrame:
    """
    Head-to-head shot statistics from the last 3 encounters.

    Two variants:
      - Generalized H2H: all past encounters regardless of home/away config
      - Strict H2H: only encounters with the same home/away configuration

    Both are provided so the model can use generalized H2H when strict
    data is sparse (e.g. early in the dataset or for newly promoted teams).

    NaN values (no history) are filled with the global mean AFTER
    the warm-up filter removes early-season matches.
    """
    print("🤝 Computing H2H statistics...")

    df = df.sort_values("date").reset_index(drop=True)

    # Keys
    df["_h2h_general_key"] = df.apply(
        lambda r: "_".join(sorted([r["home_team"], r["away_team"]])), axis=1
    )
    df["_h2h_strict_key"] = df.apply(
        lambda r: f"{r['home_team']}_vs_{r['away_team']}", axis=1
    )

    gen_avg, gen_rate, gen_nb = [], [], []
    strict_avg, strict_rate, strict_nb = [], [], []

    for i, row in df.iterrows():

        def compute_h2h(key_col: str) -> tuple:
            history = df[
                (df[key_col] == row[key_col]) & (df.index < i)
            ].tail(3)

            if len(history) == 0:
                return np.nan, np.nan, 0

            totals = (
                history["shots_home"].astype(float) + history["shots_away"].astype(float)
            ).dropna()

            if len(totals) == 0:
                return np.nan, np.nan, 0

            # Over rate: proportion of past matches with total > 25
            over_rate = round((totals > 25).mean(), 2)
            return round(totals.mean(), 2), over_rate, len(totals)

        ga, gr, gn = compute_h2h("_h2h_general_key")
        sa, sr, sn = compute_h2h("_h2h_strict_key")

        gen_avg.append(ga); gen_rate.append(gr); gen_nb.append(gn)
        strict_avg.append(sa); strict_rate.append(sr); strict_nb.append(sn)

    df["h2h_general_avg_shots"] = gen_avg
    df["h2h_general_over_rate"] = gen_rate
    df["h2h_general_nb"] = gen_nb
    df["h2h_strict_avg_shots"] = strict_avg
    df["h2h_strict_over_rate"] = strict_rate
    df["h2h_strict_nb"] = strict_nb

    df = df.drop(columns=["_h2h_general_key", "_h2h_strict_key"])

    return df


# ==========================================================================
# 🧠 DERIVED FEATURES + TARGET
# ==========================================================================

def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute derived features from the averages and add the regression target.

    Target:
      total_shots — total shots in the match (home + away).
      This is a regression target. Classification thresholds (e.g. over 25)
      can be applied at inference time without retraining.
    """
    print("🧠 Computing derived features and regression target...")

    # --- Regression target ---
    df["total_shots"] = df["shots_home"].astype(float) + df["shots_away"].astype(float)

    # --- Odds ---
    df["odds_ratio"] = df["odds_home"] / df["odds_away"]

    # --- Shot differences ---
    df["shot_diff"] = df["avg_shots_for_home"] - df["avg_shots_for_away"]
    df["conceded_diff"] = df["avg_shots_against_home"] - df["avg_shots_against_away"]
    df["avg_shots_sum"] = df["avg_shots_for_home"] + df["avg_shots_for_away"]

    # --- Possession ---
    df["poss_diff"] = df["avg_poss_home"] - df["avg_poss_away"]
    df["efficiency_home"] = df["avg_shots_for_home"] / df["avg_poss_home"]
    df["efficiency_away"] = df["avg_shots_for_away"] / df["avg_poss_away"]

    # --- Force ratios (attack / defense) ---
    df["force_ratio_home"] = df["avg_shots_for_home"] / df["avg_shots_against_home"]
    df["force_ratio_away"] = df["avg_shots_for_away"] / df["avg_shots_against_away"]

    # --- Form trends (season avg vs recent form) ---
    df["trend_home"] = df["avg_shots_for_home"] - df["form_avg_shots_home"]
    df["trend_away"] = df["avg_shots_for_away"] - df["form_avg_shots_away"]
    df["form_diff"] = df["form_avg_shots_home"] - df["form_avg_shots_away"]

    # --- Stability ---
    df["stability_home"] = df["form_std_shots_home"]
    df["stability_away"] = df["form_std_shots_away"]

    return df


# ==========================================================================
# 🧹 CLEANUP
# ==========================================================================

def cleanup(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove data leakage columns, handle NaN H2H values, and drop invalid rows.

    Data leakage columns (contain information from the match itself):
      shots_home, shots_away, possession_home, possession_away,
      home_score, away_score, total_shots (except as target)
    """
    print("🧹 Cleaning dataset...")

    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Fill H2H NaN with global mean (matches without history are kept)
    h2h_cols = [
        "h2h_general_avg_shots", "h2h_general_over_rate",
        "h2h_strict_avg_shots", "h2h_strict_over_rate",
    ]
    for col in h2h_cols:
        df[col] = df[col].fillna(df[col].mean())

    # Fill H2H count NaN with 0
    for col in ["h2h_general_nb", "h2h_strict_nb"]:
        df[col] = df[col].fillna(0).astype(int)

    # Drop data leakage columns
    leakage_cols = [
        "shots_home", "shots_away",
        "possession_home", "possession_away",
        "home_score", "away_score",
        "home_team_id", "away_team_id",
        "match_id", "timestamp",
        "matchday_home", "matchday_away",
    ]
    df = df.drop(columns=[c for c in leakage_cols if c in df.columns])

    df = df.dropna()
    print(f"   {len(df)} rows remaining after cleanup")

    return df


# ==========================================================================
# 🎓 WARM-UP + MATCHDAY FILTER
# ==========================================================================

def apply_training_filters(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply three filters to produce the final training-ready dataset:
      1. Date >= TRAINING_START_DATE (warm-up period removed)
      2. Matchday >= MIN_MATCHDAY (early-season instability removed)
      3. Season not in EXCLUDED_SEASONS (COVID season removed)

    ⚠️ Must be called LAST — earlier seasons feed H2H and averages
    even though they are excluded from training.
    """
    print(
        f"🎓 Applying training filters "
        f"(date >= {TRAINING_START_DATE.date()}, "
        f"matchday >= {MIN_MATCHDAY}, "
        f"excluded seasons: {EXCLUDED_SEASONS})..."
    )

    n0 = len(df)
    df = df[df["date"] >= TRAINING_START_DATE]
    n1 = len(df)

    df = df[df["matchday"] >= MIN_MATCHDAY]
    n2 = len(df)

    df = df[~df["season"].isin(EXCLUDED_SEASONS)].reset_index(drop=True)
    n3 = len(df)

    print(f"   {n0} → {n1} (warm-up removed: -{n0 - n1})")
    print(f"        → {n2} (early matchdays removed: -{n1 - n2})")
    print(f"        → {n3} (excluded seasons removed: -{n2 - n3})")

    return df


# ==========================================================================
# 💾 EXPORT
# ==========================================================================

def export_excel(df: pd.DataFrame, output_path: str) -> None:
    """Export the feature dataset to a formatted Excel file."""
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    df.to_excel(output_path, index=False)

    wb = load_workbook(output_path)
    ws = wb.active

    header_fill = PatternFill(start_color="2C3E50", fill_type="solid")
    header_font = Font(bold=True, color="FFFFFF")
    alignment = Alignment(horizontal="center")
    border = Border(
        left=Side(style="thin"), right=Side(style="thin"),
        top=Side(style="thin"), bottom=Side(style="thin"),
    )

    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = alignment
        cell.border = border

    for col in ws.columns:
        max_len = max(len(str(c.value)) if c.value else 0 for c in col) + 4
        ws.column_dimensions[col[0].column_letter].width = max_len

    wb.save(output_path)


# ==========================================================================
# 🚀 MAIN PIPELINE
# ==========================================================================

def build_features() -> None:
    print("=" * 65)
    print("🚀 FEATURE BUILDER — START")
    print("=" * 65)

    df = load_raw_data(RAW_DATA_FILE)           # 1. Load
    df = add_rest_days(df)                      # 2. Rest days (all competitions)
    df = filter_premier_league(df)              # 3. Filter PL only
    df = add_season_matchday(df)                # 4. Season + matchday
    df = add_shot_averages(df)                  # 5. Shot averages (season-scoped)
    df = add_possession_averages(df)            # 6. Possession averages (season-scoped)
    df = add_recent_form(df)                    # 7. Recent form (cross-season)
    df = add_standings(df)                      # 8. Standings
    df = add_promoted_teams(df)                 # 9. Promoted teams
    df = add_h2h(df)                            # 10. H2H
    df = add_derived_features(df)               # 11. Derived features + target
    df = cleanup(df)                            # 12. Cleanup
    df = apply_training_filters(df)             # 13. Warm-up + matchday filter

    export_excel(df, FEATURES_FILE)             # 14. Export

    print(f"\n{'=' * 65}")
    print(f"✅ DONE — {len(df)} rows × {len(df.columns)} columns → {FEATURES_FILE}")
    print(f"   Target: total_shots (regression)")
    print(f"   Mean: {df['total_shots'].mean():.2f} | Std: {df['total_shots'].std():.2f}")
    print(f"   Min: {df['total_shots'].min():.0f} | Max: {df['total_shots'].max():.0f}")
    print(f"{'=' * 65}")

    print(f"\n📋 Columns ({len(df.columns)}):")
    for i, col in enumerate(df.columns, 1):
        print(f"   {i:2d}. {col}")


if __name__ == "__main__":
    build_features()