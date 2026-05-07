# ⚽ Premier League Shots Prediction

**An end-to-end machine learning pipeline that predicts the total number of shots in Premier League matches**, from web scraping to model evaluation and betting strategy analysis.

> Built as a real-world ML project — not a tutorial. This project documents both the successes and the honest limitations of predicting sports outcomes with public data.

---

## 🎯 Project Overview

| | |
|---|---|
| **Goal** | Predict the total number of shots in a Premier League match |
| **Approach** | XGBoost regression on 43 engineered features |
| **Data Source** | SofaScore API (scraped via Selenium) |
| **Training Period** | 2018–2024 (with 2015–2018 as warm-up for historical features) |
| **Evaluation** | Chronological train/val/test split — no random splits, no data leakage |

### Why Shots?

Shots are more frequent and less random than goals, making them a better target for statistical modeling. A typical Premier League match produces 20–30 total shots (mean ≈ 25.4, std ≈ 5.8), giving the model a richer signal to learn from.

### Why Regression Instead of Classification?

This project initially used binary classification (over/under a threshold), but pivoted to **regression** for three key reasons:

1. **Preserves information** — A match with 40 shots and one with 26 are very different; classification treats them identically
2. **Flexible thresholds** — A regression prediction of 28.5 lets you evaluate over 23, over 25, or over 27 without retraining
3. **Better learning signal** — The model learns that 30 > 25 > 20, using the full ordinal structure of the data

---

## 🏗️ Architecture

```mermaid
flowchart LR
    A[SofaScore API] -->|Selenium| B[scraper.py]
    B -->|raw_matches.xlsx| C[feature_builder.py]
    C -->|features_dataset.xlsx| D[prepare_data.py]
    D -->|splits.pkl| E[train_model.py]
    E -->|xgboost_model.pkl| F[evaluate.py]

    style A fill:#e1f5fe
    style B fill:#fff3e0
    style C fill:#fff3e0
    style D fill:#fff3e0
    style E fill:#fff3e0
    style F fill:#e8f5e9
```

| Script | Role | Input | Output |
|---|---|---|---|
| `scraper.py` | Collects match data from SofaScore API | API endpoints | `raw_matches.xlsx` |
| `feature_builder.py` | Engineers 43 features from raw data | Raw matches | `features_dataset.xlsx` |
| `prepare_data.py` | Chronological train/val/test split | Features dataset | `splits.pkl` |
| `train_model.py` | Trains XGBoost regression with baselines | Splits | `xgboost_model.pkl` |
| `evaluate.py` | Evaluates model + betting strategy analysis | Model + splits | Plots + metrics |

---

## 📊 Features Engineered (43 total)

| Category | Features | Description |
|---|---|---|
| **Shot Averages** | `avg_shots_for_home`, `avg_shots_against_home`, etc. | Cumulative season averages (reset each season) |
| **Possession** | `avg_poss_home`, `avg_poss_away`, etc. | Cumulative possession stats per season |
| **Recent Form** | `form_avg_shots_home`, `form_std_home`, `form_med_home` | Rolling 5-match window (cross-season) |
| **Standings** | `points_home`, `rank_home`, `rank_gap` | Dynamic league table before each match |
| **Odds** | `odds_home`, `odds_away`, `odds_ratio` | Closing bookmaker odds |
| **Rest Days** | `rest_days_home`, `rest_days_away`, `rest_diff` | Computed across ALL competitions (incl. European cups) |
| **H2H** | `h2h_general_avg`, `h2h_strict_avg`, `h2h_over_rate` | Last 3 encounters (generalized + strict home/away) |
| **Promoted** | `promoted_home`, `promoted_away` | Newly promoted teams flag |
| **Derived** | `shot_diff`, `efficiency`, `force_ratio`, `trend` | Ratios, differences, and interactions |

---

## 🔬 Key Methodological Decisions

These decisions are what separate this project from a typical tutorial:

### 1. Warm-Up Period (2015–2018)

The first 3 seasons are used **exclusively to seed historical features** (H2H records, cumulative averages, promoted team detection) but are **excluded from training**. This ensures features are mature and stable from the first training match onward.

### 2. Rest Days Across All Competitions

Rest days are calculated using **all competitions** (Premier League + Champions League + FA Cup + etc.), not just PL matches. A team playing Champions League on Wednesday has 3 days rest before Saturday's PL match, not 7.

### 3. Season-Scoped Averages

Cumulative averages (shots, possession) are **reset each season**. Arsenal in 2024 is a different team than Arsenal in 2019 — mixing their stats would dilute the signal.

### 4. COVID Season Exclusion

The 2020-2021 season (played entirely behind closed doors) is excluded from training. Its statistical distribution is significantly different from normal seasons and would introduce noise.

### 5. Minimum Matchday Filter

Only matches from **matchday 8 onward** are included in training. Earlier matchdays have unstable averages (calculated on too few games). The same rule must be applied in production.

### 6. Chronological Split (No Random Splits)

```
Train : Seasons 2018-2024  (5 seasons, ~1465 matches)
Val   : Season 2024-2025   (1 season, ~310 matches)
Test  : Season 2025-2026   (1 season, ~247 matches)
```

Random splits on time-series data create **temporal data leakage** — the model sees future matches during training. This project strictly respects chronological ordering.

### 7. Multiple Baselines Before ML

Before training XGBoost, three baselines were established:
- **Majority class** (always predict the most common outcome)
- **Bookmaker odds** (simple rule based on odds)
- **Single-feature rule** (threshold on average shots sum)

Any ML model must beat ALL baselines to be considered useful.

---

## 📈 Results

### Regression Performance

| Metric | Train | Validation | Test |
|---|---|---|---|
| MAE (Mean Absolute Error) | — | — | — |
| RMSE | — | — | — |
| R² | — | — | — |
| Correlation | — | — | — |

*Results to be filled after running the regression pipeline.*

### Betting Strategy Simulation

| Strategy | Matches Bet | Win Rate | ROI (@ 1.85 odds) |
|---|---|---|---|
| Bet all overs | — | — | — |
| High confidence only | — | — | — |

### Key Insight: The Task Is Intrinsically Difficult

Shot totals in football have high variance (σ ≈ 5.8 on a mean of 25.4). Even professional bookmakers price over/under markets close to 50/50, indicating that prediction accuracy has a **structural ceiling** around 55-60% regardless of model sophistication.

This is not a failure — it's an important finding that validates the rigorous evaluation methodology used in this project.

---

## 🚀 Quick Start

### Prerequisites

```bash
python >= 3.10
Google Chrome (for Selenium scraping)
```

### Installation

```bash
git clone https://github.com/Davlamelo/premier-league-shots-prediction.git
cd premier-league-shots-prediction
pip install -r requirements.txt
```

### Run the Pipeline

```bash
# Step 1: Scrape match data from SofaScore
python src/scraper.py

# Step 2: Engineer features
python src/feature_builder.py

# Step 3: Prepare train/val/test splits
python src/prepare_data.py

# Step 4: Train model + evaluate
python src/train_model.py

# Step 5: Detailed evaluation + betting analysis
python src/evaluate.py
```

> ⚠️ **Note**: Step 1 (scraping) takes several hours due to API rate limiting. Steps 2-5 run in seconds.

---

## 📚 What I Learned

This project taught me more than any course or tutorial:

- **Data leakage is subtle** — temporal leakage, target leakage through correlated features, and information from the future can hide in many places
- **Baselines are essential** — without them, a 55% accuracy looks good; with them, you realize a simple rule already achieves 54%
- **More features ≠ better model** — redundant features dilute importance and increase overfitting risk
- **Signal has a ceiling** — some phenomena are inherently noisy, and no amount of ML can overcome physical randomness
- **The pipeline is the product** — even when the model underperforms, the engineering work (scraping, feature engineering, evaluation framework) has standalone value

---

## 🛠️ Tech Stack

| Tool | Usage |
|---|---|
| Python 3.10+ | Core language |
| Selenium | Web scraping with JavaScript execution |
| Pandas / NumPy | Data manipulation and feature engineering |
| XGBoost | Gradient boosting regression |
| scikit-learn | Evaluation metrics and utilities |
| Matplotlib | Visualization |
| openpyxl | Excel I/O |

---

## 📁 Project Structure

```
premier-league-shots-prediction/
├── README.md                  # You are here
├── requirements.txt           # Python dependencies
├── .gitignore
├── config/
│   └── settings.py            # All constants and parameters
├── src/
│   ├── scraper.py             # SofaScore data collection
│   ├── feature_builder.py     # Feature engineering pipeline
│   ├── prepare_data.py        # Chronological data splitting
│   ├── train_model.py         # Model training + baselines
│   └── evaluate.py            # Evaluation + betting analysis
├── docs/
│   └── methodology.md         # Detailed methodology writeup
├── plots/                     # Generated visualizations
├── models/                    # Saved model files (gitignored)
└── data/                      # Datasets (gitignored)
```

---

## ⚠️ Limitations & Future Work

### Current Limitations
- **Public data only** — No access to proprietary tracking data (GPS, expected goals models)
- **No lineup information** — Team composition significantly affects shot volume
- **Small dataset** — ~2000 matches after filtering; larger datasets might improve generalization
- **Single league** — Model trained only on Premier League; cross-league transfer unknown

### Possible Improvements
- [ ] Add lineup-based features (key player availability)
- [ ] Include weather data
- [ ] Test LightGBM / CatBoost / ensemble methods
- [ ] Cross-league training (add La Liga, Bundesliga, Serie A)
- [ ] Predict shots on target instead of total shots (potentially less noisy)
- [ ] Implement proper backtesting framework for betting strategy

---

## 👤 Author

**David** — Data Science & AI student at ISMAGI (Rabat, Morocco)

- GitHub: [@Davlamelo](https://github.com/Davlamelo)
- Looking for a Data Science / AI internship (June 2026, 1-2 months)

---

## 📄 License

This project is for educational and portfolio purposes. The scraping targets public APIs and respects rate limiting. No real money was wagered based on model predictions.
