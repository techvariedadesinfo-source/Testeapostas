"""Fetch enriched Football CSVs with REAL closing Pinnacle/Avg odds (1X2 & O/U 2.5)
plus real NHL games (goals, scores) from ESPN public API.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path
import io

import pandas as pd
import requests

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; SportsEVLab/3.0)"}


def fetch_football_with_odds():
    print("=== Fetching Football CSVs with REAL closing odds ===")
    seasons = ["2223", "2324", "2425", "2526", "2627"]
    leagues = {"E0": "Premier League", "SP1": "La Liga", "I1": "Serie A", "D1": "Bundesliga"}
    frames = []
    for season in seasons:
        for code, name in leagues.items():
            url = f"https://www.football-data.co.uk/mmz4281/{season}/{code}.csv"
            try:
                r = requests.get(url, headers=HEADERS, timeout=15, allow_redirects=True)
                if r.status_code != 200 or len(r.text) < 200:
                    continue
                df = pd.read_csv(io.StringIO(r.text), on_bad_lines="skip")
                if not all(c in df.columns for c in ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]):
                    continue
                extra = {
                    "Season": season, "League": code, "LeagueName": name,
                }
                df = pd.concat([df, pd.DataFrame(extra, index=df.index)], axis=1)
                wanted = [
                    "Season", "League", "LeagueName", "Date", "HomeTeam", "AwayTeam",
                    "FTHG", "FTAG", "HS", "AS", "HST", "AST", "HC", "AC", "HF", "AF", "HY", "AY",
                    # Real closing & opening odds
                    "B365H", "B365D", "B365A", "AvgH", "AvgD", "AvgA", "PSH", "PSD", "PSA", "PSCH", "PSCD", "PSCA",
                    "B365>2.5", "B365<2.5", "Avg>2.5", "Avg<2.5", "P>2.5", "P<2.5", "PC>2.5", "PC<2.5",
                ]
                keep = [c for c in wanted if c in df.columns]
                frames.append(df[keep].copy())
                print(f"  [ok] {season} {code}: {len(df)} matches (cols={len(keep)})")
            except Exception as e:
                print(f"  [err] {season} {code}: {e}")

    full = pd.concat(frames, ignore_index=True)
    full["Date_dt"] = pd.to_datetime(full["Date"], dayfirst=True, errors="coerce")
    full = full.dropna(subset=["Date_dt", "FTHG", "FTAG"]).copy()
    for c in ["FTHG", "FTAG", "HS", "AS", "HST", "AST", "AvgH", "AvgD", "AvgA", "Avg>2.5", "Avg<2.5", "P>2.5", "P<2.5", "PC>2.5", "PC<2.5", "PSCH", "PSCD", "PSCA", "B365>2.5", "B365<2.5"]:
        if c in full.columns:
            full[c] = pd.to_numeric(full[c], errors="coerce")
    full["TotalGoals"] = full["FTHG"] + full["FTAG"]
    full = full.sort_values("Date_dt").reset_index(drop=True)
    out = DATA_DIR / "football_odds_full.csv"
    full.to_csv(out, index=False)
    has_ou = full["Avg>2.5"].notna().sum() if "Avg>2.5" in full.columns else 0
    has_pin = full["PC>2.5"].notna().sum() if "PC>2.5" in full.columns else 0
    print(f"Saved {len(full)} football matches ({full['Date_dt'].min().date()}..{full['Date_dt'].max().date()}) | Avg>2.5: {has_ou} | PinClose>2.5: {has_pin}")


def _fetch_nhl_date(d_str: str):
    url = f"https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/scoreboard?dates={d_str}"
    try:
        r = requests.get(url, headers=HEADERS, timeout=8)
        if r.status_code != 200:
            return []
        rows = []
        for ev in r.json().get("events", []):
            comp = (ev.get("competitions") or [{}])[0]
            if not comp.get("status", {}).get("type", {}).get("completed"):
                continue
            if ev.get("season", {}).get("type") != 2:
                continue
            comps = comp.get("competitors", [])
            if len(comps) != 2:
                continue
            home = next((c for c in comps if c.get("homeAway") == "home"), comps[0])
            away = next((c for c in comps if c.get("homeAway") == "away"), comps[1])
            try:
                hs = int(home.get("score", 0))
                aws = int(away.get("score", 0))
            except ValueError:
                continue
            rows.append({
                "event_id": str(ev.get("id", "")),
                "date": ev.get("date", "")[:10],
                "home": home.get("team", {}).get("abbreviation", ""),
                "away": away.get("team", {}).get("abbreviation", ""),
                "home_goals": hs,
                "away_goals": aws,
                "total_goals": hs + aws,
                "home_win": 1 if hs > aws else 0,
            })
        return rows
    except Exception:
        return []


def fetch_nhl_scores():
    print("\n=== Fetching NHL regular-season scores from ESPN API ===")
    dates = []
    # Two windows: 2025-26 full chunk + 2026-27 to date
    for start, end in [(date(2025, 10, 10), date(2026, 4, 15)), (date(2026, 10, 7), date(2026, 12, 19))]:
        d = start
        while d <= end:
            dates.append(d.strftime("%Y%m%d"))
            d += timedelta(days=1)

    rows = []
    with ThreadPoolExecutor(max_workers=14) as ex:
        futs = [ex.submit(_fetch_nhl_date, ds) for ds in dates]
        for fut in as_completed(futs):
            rows.extend(fut.result())

    df = pd.DataFrame(rows).drop_duplicates(subset=["event_id"]).sort_values(["date", "event_id"]).reset_index(drop=True)
    out = DATA_DIR / "nhl_games.csv"
    df.to_csv(out, index=False)
    print(f"Saved {len(df)} NHL games ({df['date'].min()}..{df['date'].max()}) to {out}")


if __name__ == "__main__":
    fetch_football_with_odds()
    fetch_nhl_scores()
