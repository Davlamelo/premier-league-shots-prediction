# Methodology

This document details the technical decisions made throughout the project, with explanations for **why** each choice was made.

## 1. Data Collection Strategy

### Two-Script Architecture

The data pipeline is split into two independent scripts:

- **`scraper.py`** — Handles all network requests (SofaScore API). Collects raw match data including scores, shots, possession, and odds. Outputs a single Excel file with one row per match.
- **`feature_builder.py`** — Takes the raw Excel file and computes all features purely through mathematical operations. No internet connection required.

**Why separate?** The scraper takes hours to run (API rate limiting). Feature engineering requires rapid iteration (testing new features, adjusting parameters). By separating them, you only re-scrape when you need fresh data, and you can iterate on features hundreds of times without waiting.

### All Competitions for Rest Days

The scraper collects matches from **all competitions** (Premier League, Champions League, FA Cup, EFL Cup, etc.) but only retrieves detailed statistics (shots, possession, odds) for Premier League matches.

Non-PL matches serve a single purpose: **accurate rest day calculation**. If Manchester City plays a Champions League match on Wednesday, their rest before Saturday's PL game is 3 days, not 7. Using only PL matches would systematically overestimate rest days for teams in European competition.

### Handling API Protections

SofaScore blocks direct HTTP requests with 403 errors. The scraper uses Selenium to navigate to sofascore.com first, then executes `fetch()` calls via JavaScript inside the browser context. This approach bypasses the protection because the requests appear to come from a legitimate browser session.

## 2. Feature Engineering

### Season-Scoped vs Cross-Season Features

Features fall into two categories:

| Type | Examples | Reset each season? |
|---|---|---|
| **Season-scoped** | Shot averages, possession averages, league standings | ✅ Yes |
| **Cross-season** | Recent form (5 matches), H2H records, rest days | ❌ No |

**Why reset shot averages each season?** Because teams change significantly between seasons (new players, new coaches, new tactics). Arsenal's 2019 average is irrelevant for predicting their 2024 matches. Season-scoped averages ensure the model sees the **current** version of each team.

**Why keep form cross-season?** The 5-match rolling form naturally handles the season transition. At the start of a new season, form includes late-season matches from the previous year, providing a smooth transition instead of empty features.

### Warm-Up Period

Seasons 2015-2018 are used exclusively to **seed historical features**:
- H2H records need 3+ past encounters to be meaningful
- Promoted team detection needs the previous season's team list
- Cumulative averages need several matches to stabilize

By having 3 warm-up seasons, features are **mature and stable** from the first training match (August 2018) onward.

### COVID Season Handling

The 2020-2021 season was played entirely behind closed doors. Statistical analysis shows it has a significantly different shot distribution compared to normal seasons. Including it would teach the model patterns that won't recur (assuming no future pandemic lockdowns).

The season is **not deleted from the pipeline** — it still feeds rest day calculations, H2H records, and promoted team detection for subsequent seasons. It is only excluded from the **training set**.

### Minimum Matchday Filter

Matches from matchdays 1-7 are excluded because season-scoped averages are calculated on too few games:
- Matchday 1: No average at all (first match of the season)
- Matchday 3: Average based on 2 matches (highly unreliable)
- Matchday 8: Average based on 7 matches (reasonable stability)

**Critical rule**: This same filter must be applied in production. The model should never predict matches before matchday 8.

## 3. Head-to-Head (H2H) Features

Two types of H2H are computed from the last 3 encounters:

### Generalized H2H
Considers all encounters between two teams regardless of who was home/away. Arsenal vs Chelsea at Emirates and Chelsea vs Arsenal at Stamford Bridge both count.

- **Advantage**: More data points available
- **Disadvantage**: Ignores home/away effects

### Strict H2H
Only considers encounters with the **same home/away configuration**. For Arsenal (home) vs Chelsea (away), only past matches where Arsenal hosted Chelsea count.

- **Advantage**: Captures venue-specific dynamics
- **Disadvantage**: Half the data points (1 match per season instead of 2)

Both are provided to the model. Tree-based models (XGBoost) can learn to rely on generalized H2H when strict H2H data is sparse, and vice versa.

## 4. Evaluation Methodology

### Chronological Split

```
|------ Warm-up ------|-------- Train --------|-- Val --|-- Test --|
   2015-2018              2018-2024             2024-25   2025-26
                           (excl. 2020-21)
```

**Why not random split?** In time-series prediction, random splits create temporal data leakage. A randomly selected match from 2019 in the test set would have its features (averages, standings, etc.) computed using matches from the same period that also appear in the training set. The model would "see the future" during training.

### Multiple Baselines

Three baselines of increasing difficulty were established before training any ML model:

1. **Majority class**: Always predict the most common outcome. Sets the absolute minimum.
2. **Bookmaker odds rule**: Simple threshold on odds sum. Tests whether odds alone contain predictive signal.
3. **Single-feature rule**: Threshold on shot averages sum. Tests whether one obvious feature captures most of the signal.

Any ML model that fails to beat **all three baselines** is considered to add no value.

### Regression vs Classification

The project initially used binary classification (over/under 25 shots) but pivoted to regression (predict exact shot count) because:

1. Classification discards ordinal information (26 shots ≠ 40 shots, but both are "over")
2. Regression allows post-hoc application of any threshold
3. Regression provides richer evaluation metrics (MAE, correlation)
4. The training signal is stronger (continuous target vs binary)

## 5. Overfitting Management

With only ~1,500 training matches and 43 features, overfitting is the primary risk. Multiple safeguards are in place:

| Safeguard | Implementation |
|---|---|
| Shallow trees | `max_depth=3` (only 8 leaf nodes per tree) |
| Large leaves | `min_child_weight=20` (each leaf needs 20+ samples) |
| Slow learning | `learning_rate=0.02` |
| Random sampling | `subsample=0.7`, `colsample_bytree=0.7` |
| L1 regularization | `reg_alpha=1.0` (feature selection pressure) |
| L2 regularization | `reg_lambda=3.0` (weight smoothing) |
| Early stopping | Stop if validation doesn't improve for 50 rounds |
| Feature pruning | 6 unused features removed after first training round |
