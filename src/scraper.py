"""
scraper.py
==========
Collects Premier League match data from the SofaScore API.

Strategy:
  1. For each configured season, retrieve all team IDs
  2. For each team, retrieve all their past matches (all competitions)
  3. Deduplicate matches (each match appears twice — once per team)
  4. For PL matches only: fetch shots, possession, and odds
  5. Export a single raw Excel file

Why all competitions?
  Non-PL matches (Champions League, FA Cup, etc.) are kept to ensure
  accurate rest day calculations in the feature builder. A team playing
  Champions League on Wednesday has 3 days rest before Saturday's PL
  match, not 7.

Note:
  SofaScore returns 403 on direct HTTP requests.
  We bypass this by executing fetch() calls inside the browser via
  Selenium's execute_script(), which appears as a legitimate browser request.

Runtime: several hours due to API rate limiting.
"""

import time
import json
import sys
import os
from datetime import datetime

import pandas as pd
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager
from openpyxl import load_workbook
from openpyxl.styles import PatternFill, Font, Alignment, Border, Side

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import (
    TOURNAMENT_ID,
    SEASONS,
    DATE_MIN,
    REQUEST_DELAY,
    RAW_DATA_FILE,
)


# ==========================================================================
# 🌐 SELENIUM DRIVER
# ==========================================================================

def get_driver() -> webdriver.Chrome:
    """Create a headless Chrome browser instance."""
    options = Options()
    options.add_argument("--headless")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--window-size=1920,1080")

    return webdriver.Chrome(
        service=Service(ChromeDriverManager().install()),
        options=options,
    )


def fetch_api(driver: webdriver.Chrome, url: str, delay: float = REQUEST_DELAY):
    """
    Execute a fetch() call inside the browser to bypass SofaScore's 403 protection.

    Returns parsed JSON data or None on failure.
    """
    # Navigate to SofaScore on first call so the browser session is valid
    if "sofascore.com" not in driver.current_url:
        driver.get("https://www.sofascore.com")
        time.sleep(2)

    try:
        data = driver.execute_script(f"""
            return fetch("{url}")
                .then(r => r.json())
                .then(d => d)
                .catch(e => null);
        """)
        time.sleep(delay)
        return data
    except Exception as e:
        print(f"   ❌ Fetch error: {e}")
        return None


# ==========================================================================
# 📋 TEAM RETRIEVAL
# ==========================================================================

def get_team_ids(driver: webdriver.Chrome, season_id: int) -> list[int]:
    """
    Retrieve all team IDs that participated in a given season.

    SofaScore groups team events by round, so we iterate over all
    available blocks to collect every unique team ID.
    """
    url = (
        f"https://www.sofascore.com/api/v1/unique-tournament/{TOURNAMENT_ID}"
        f"/season/{season_id}/team-events/total"
    )
    data = fetch_api(driver, url)

    if not data:
        return []

    team_ids = set()
    for bloc in data.get("tournamentTeamEvents", {}).values():
        for team_id in bloc.keys():
            team_ids.add(int(team_id))

    return list(team_ids)


# ==========================================================================
# 📋 MATCH RETRIEVAL
# ==========================================================================

def get_team_matches(driver: webdriver.Chrome, team_id: int, max_pages: int = 15) -> list[dict]:
    """
    Retrieve all past matches for a team across all competitions (paginated).

    SofaScore paginates results in reverse chronological order (most recent first).
    We stop early if a page returns no events.
    """
    matches = []

    for page in range(max_pages):
        url = f"https://www.sofascore.com/api/v1/team/{team_id}/events/last/{page}"
        data = fetch_api(driver, url, delay=0.3)

        if not data or not data.get("events"):
            break

        matches.extend(data["events"])

    return matches


def parse_match(match: dict) -> dict | None:
    """
    Extract basic info from a raw SofaScore match object.

    Returns None if the match is a friendly or if required fields are missing.
    """
    competition = match.get("tournament", {}).get("name", "")

    # Exclude friendlies (they distort rest day calculations)
    if "friendly" in competition.lower():
        return None

    try:
        return {
            "match_id": match["id"],
            "date": datetime.fromtimestamp(match["startTimestamp"]),
            "timestamp": match["startTimestamp"],
            "competition": competition,
            "home_team": match["homeTeam"]["name"],
            "away_team": match["awayTeam"]["name"],
            "home_team_id": match["homeTeam"]["id"],
            "away_team_id": match["awayTeam"]["id"],
            "home_score": match["homeScore"]["current"],
            "away_score": match["awayScore"]["current"],
        }
    except (KeyError, TypeError):
        return None


# ==========================================================================
# 📊 MATCH STATISTICS
# ==========================================================================

def get_match_stats(driver: webdriver.Chrome, match_id: int) -> dict:
    """
    Retrieve shots and possession stats for a given match.

    Returns a dict with shots_home, shots_away, possession_home, possession_away.
    All values default to None if the stat is not available.
    """
    url = f"https://www.sofascore.com/api/v1/event/{match_id}/statistics"
    data = fetch_api(driver, url)

    stats = {
        "shots_home": None,
        "shots_away": None,
        "possession_home": None,
        "possession_away": None,
    }

    if not data:
        return stats

    try:
        groups = data.get("statistics", [{}])[0].get("groups", [])
        for group in groups:
            for item in group.get("statisticsItems", []):
                name = item.get("name", "").lower()

                if name in ["total shots", "shots"]:
                    stats["shots_home"] = item.get("home")
                    stats["shots_away"] = item.get("away")

                if name == "ball possession":
                    stats["possession_home"] = item.get("homeValue")
                    stats["possession_away"] = item.get("awayValue")
    except Exception:
        pass

    return stats


# ==========================================================================
# 💰 ODDS RETRIEVAL
# ==========================================================================

def fraction_to_decimal(fraction: str) -> float | None:
    """Convert a fractional odd (e.g. '3/1') to decimal (e.g. 4.0)."""
    try:
        numerator, denominator = fraction.split("/")
        return round(1 + int(numerator) / int(denominator), 2)
    except (ValueError, ZeroDivisionError, AttributeError):
        return None


def get_match_odds(driver: webdriver.Chrome, match_id: int) -> dict:
    """
    Retrieve 1X2 closing odds for a given match.

    Returns a dict with odds_home and odds_away.
    Closing odds (fractionalValue) are preferred over opening odds
    (initialFractionalValue) because they incorporate all information
    available before kick-off (lineups, injuries, market movements).
    """
    url = f"https://www.sofascore.com/api/v1/event/{match_id}/odds/1/all"
    data = fetch_api(driver, url)

    odds = {"odds_home": None, "odds_away": None}

    if not data:
        return odds

    try:
        for market in data.get("markets", []):
            if market.get("marketName", "").lower() == "full time":
                for choice in market.get("choices", []):
                    if choice["name"] == "1":
                        odds["odds_home"] = fraction_to_decimal(
                            choice.get("fractionalValue", "")
                        )
                    if choice["name"] == "2":
                        odds["odds_away"] = fraction_to_decimal(
                            choice.get("fractionalValue", "")
                        )
    except Exception:
        pass

    return odds


# ==========================================================================
# 💾 EXCEL EXPORT
# ==========================================================================

def export_excel(df: pd.DataFrame, output_path: str) -> None:
    """Export DataFrame to a formatted Excel file."""
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    df.to_excel(output_path, index=False)

    wb = load_workbook(output_path)
    ws = wb.active

    header_fill = PatternFill(start_color="2C3E50", fill_type="solid")
    header_font = Font(bold=True, color="FFFFFF")
    alignment = Alignment(horizontal="center")
    border = Border(
        left=Side(style="thin"),
        right=Side(style="thin"),
        top=Side(style="thin"),
        bottom=Side(style="thin"),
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

def scrape() -> None:
    """
    Full scraping pipeline:
      1. Collect all matches (all competitions) across all configured seasons
      2. Deduplicate (each match appears once per team in raw data)
      3. Enrich PL matches with shots, possession, and odds
      4. Export to Excel
    """
    print("=" * 65)
    print("🚀 SOFASCORE SCRAPER — START")
    print("=" * 65)

    driver = get_driver()

    # ------------------------------------------------------------------
    # STEP 1: Collect all matches across seasons
    # ------------------------------------------------------------------
    print("\n📋 STEP 1: Collecting matches by season and team...")

    all_matches: dict[int, dict] = {}  # match_id → match dict (deduplication)

    for season_name, season_id in SEASONS.items():
        print(f"\n   Season {season_name} (ID: {season_id})")

        team_ids = get_team_ids(driver, season_id)
        print(f"   {len(team_ids)} teams found")

        for idx, team_id in enumerate(team_ids):
            raw_matches = get_team_matches(driver, team_id)

            for raw_match in raw_matches:
                if raw_match["id"] in all_matches:
                    continue  # already seen from the other team's perspective

                parsed = parse_match(raw_match)
                if parsed and parsed["date"] >= DATE_MIN:
                    all_matches[parsed["match_id"]] = parsed

            if (idx + 1) % 5 == 0 or idx == len(team_ids) - 1:
                print(f"   Team {idx+1}/{len(team_ids)} — {len(all_matches)} unique matches total")

    print(f"\n   ✅ {len(all_matches)} unique matches collected")

    # ------------------------------------------------------------------
    # STEP 2: Enrich PL matches with stats and odds
    # (Non-PL matches are kept for rest day calculations but not enriched)
    # ------------------------------------------------------------------
    print("\n📊 STEP 2: Enriching PL matches with shots, possession, odds...")

    matches_list = sorted(all_matches.values(), key=lambda x: x["timestamp"])
    pl_matches = [m for m in matches_list if m["competition"] == "Premier League"]

    print(f"   {len(pl_matches)} PL matches to enrich (out of {len(matches_list)} total)")

    # Initialize stats/odds columns for all matches
    for match in matches_list:
        match.update({
            "shots_home": None,
            "shots_away": None,
            "possession_home": None,
            "possession_away": None,
            "odds_home": None,
            "odds_away": None,
        })

    # Enrich PL matches only
    for idx, match in enumerate(pl_matches):
        stats = get_match_stats(driver, match["match_id"])
        match.update(stats)

        odds = get_match_odds(driver, match["match_id"])
        match.update(odds)

        if (idx + 1) % 50 == 0 or idx == len(pl_matches) - 1:
            print(f"   {idx+1}/{len(pl_matches)} PL matches enriched")

    driver.quit()

    # ------------------------------------------------------------------
    # STEP 3: Build DataFrame and export
    # ------------------------------------------------------------------
    print("\n💾 STEP 3: Exporting to Excel...")

    df = pd.DataFrame(matches_list).sort_values("date").reset_index(drop=True)

    columns = [
        "match_id", "date", "timestamp", "competition",
        "home_team", "away_team", "home_team_id", "away_team_id",
        "home_score", "away_score",
        "shots_home", "shots_away",
        "possession_home", "possession_away",
        "odds_home", "odds_away",
    ]
    columns = [c for c in columns if c in df.columns]
    df = df[columns]

    export_excel(df, RAW_DATA_FILE)

    pl_count = (df["competition"] == "Premier League").sum()
    print(f"\n{'=' * 65}")
    print(f"✅ DONE — {len(df)} total matches exported → {RAW_DATA_FILE}")
    print(f"   Of which: {pl_count} Premier League | {len(df) - pl_count} other competitions")
    print(f"   Period: {df['date'].min().date()} → {df['date'].max().date()}")
    print(f"{'=' * 65}")


if __name__ == "__main__":
    scrape()