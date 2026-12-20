"""Fetch real historical Football (fouls, cards) and NBA (player/team rebounds) data."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path
import io
import json
import sys

import pandas as pd
import requests

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; SportsEVLab/1.0)"}


def fetch_football():
    print("=== Fetching Football CSVs from football-data.co.uk ===")
    seasons = ["2425", "2526", "2627"]
    leagues = {
        "E0": "Premier League",
        "SP1": "La Liga",
        "I1": "Serie A",
        "D1": "Bundesliga",
    }
    frames = []
    for season in seasons:
        for code, name in leagues.items():
            url = f"https://www.football-data.co.uk/mmz4281/{season}/{code}.csv"
            try:
                resp = requests.get(url, headers=HEADERS, timeout=15, allow_redirects=True)
                if resp.status_code != 200 or len(resp.text) < 200:
                    print(f"  [skip] {season} {code} -> HTTP {resp.status_code}")
                    continue
                df = pd.read_csv(io.StringIO(resp.text), on_bad_lines="skip")
                needed = ["Date", "HomeTeam", "AwayTeam", "HF", "AF", "HY", "AY", "HR", "AR"]
                if not all(c in df.columns for c in needed):
                    print(f"  [skip] {season} {code} missing required columns")
                    continue
                df["Season"] = season
                df["League"] = code
                df["LeagueName"] = name
                if "Referee" not in df.columns:
                    df["Referee"] = "Unknown"
                keep = [
                    "Season", "League", "LeagueName", "Date", "HomeTeam", "AwayTeam",
                    "Referee", "FTHG", "FTAG", "HF", "AF", "HY", "AY", "HR", "AR",
                    "HC", "AC", "HS", "AS", "HST", "AST",
                ]
                keep = [c for c in keep if c in df.columns]
                frames.append(df[keep].copy())
                print(f"  [ok]   {season} {code} ({name}): {len(df)} matches")
            except Exception as e:
                print(f"  [err]  {season} {code}: {e}")

    if not frames:
        raise RuntimeError("No football CSVs could be downloaded.")

    full = pd.concat(frames, ignore_index=True)
    full["Date_dt"] = pd.to_datetime(full["Date"], dayfirst=True, errors="coerce")
    full = full.dropna(subset=["Date_dt", "HF", "AF", "HY", "AY", "HR", "AR"]).copy()
    for col in ["HF", "AF", "HY", "AY", "HR", "AR"]:
        full[col] = pd.to_numeric(full[col], errors="coerce")
    full = full.dropna(subset=["HF", "AF", "HY", "AY", "HR", "AR"]).copy()
    full["TotalFouls"] = full["HF"] + full["AF"]
    full["TotalYellows"] = full["HY"] + full["AY"]
    full["TotalReds"] = full["HR"] + full["AR"]
    # Standard booking-card count: yellow + red (each card counted once)
    full["TotalCards"] = full["TotalYellows"] + full["TotalReds"]
    full = full.sort_values("Date_dt").reset_index(drop=True)
    out = DATA_DIR / "football_matches.csv"
    full.to_csv(out, index=False)
    print(f"Saved {len(full)} football matches to {out}")
    print(f"  Date range: {full['Date_dt'].min().date()} to {full['Date_dt'].max().date()}")
    print(f"  Leagues: {full['LeagueName'].value_counts().to_dict()}")


def _fetch_scoreboard_date(d_str: str):
    url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={d_str}"
    try:
        r = requests.get(url, headers=HEADERS, timeout=10)
        if r.status_code != 200:
            return []
        data = r.json()
        event_ids = []
        for ev in data.get("events", []):
            comp = (ev.get("competitions") or [{}])[0]
            status = comp.get("status", {}).get("type", {})
            if status.get("completed") and ev.get("id"):
                # Regular season only (type id 2)
                season_type = ev.get("season", {}).get("type")
                if season_type == 2:
                    event_ids.append((ev["id"], ev.get("date", "")[:10]))
        return event_ids
    except Exception:
        return []


def _fetch_nba_summary(item):
    event_id, game_date = item
    url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event={event_id}"
    try:
        r = requests.get(url, headers=HEADERS, timeout=12)
        if r.status_code != 200:
            return None
        data = r.json()
        box = data.get("boxscore", {})
        teams_box = box.get("teams", [])
        players_box = box.get("players", [])
        if len(teams_box) != 2:
            return None

        team_rows = []
        team_info = {}
        for idx, t in enumerate(teams_box):
            info = t.get("team", {})
            tid = str(info.get("id", ""))
            abbr = info.get("abbreviation", "")
            home_away = t.get("homeAway", "home" if idx == 1 else "away")
            stats_map = {}
            for s in t.get("statistics", []):
                stats_map[s.get("name", "")] = s.get("displayValue", "")
            try:
                reb = float(stats_map.get("totalRebounds", "nan"))
            except ValueError:
                reb = float("nan")
            team_info[tid] = {"abbr": abbr, "home_away": home_away, "team_reb": reb}

        player_rows = []
        for pteam in players_box:
            t = pteam.get("team", {})
            tid = str(t.get("id", ""))
            if tid not in team_info:
                continue
            opp_id = [k for k in team_info if k != tid]
            opp_abbr = team_info[opp_id[0]]["abbr"] if opp_id else ""
            stats_groups = pteam.get("statistics", [])
            if not stats_groups:
                continue
            sg = stats_groups[0]
            labels = sg.get("labels", [])
            if "REB" not in labels or "MIN" not in labels:
                continue
            reb_idx = labels.index("REB")
            min_idx = labels.index("MIN")
            pts_idx = labels.index("PTS") if "PTS" in labels else None
            for ath in sg.get("athletes", []):
                if ath.get("didNotPlay"):
                    continue
                vals = ath.get("stats", [])
                if len(vals) <= max(reb_idx, min_idx):
                    continue
                raw_min = str(vals[min_idx])
                try:
                    mins = float(raw_min.split(":")[0]) + (
                        float(raw_min.split(":")[1]) / 60.0 if ":" in raw_min else 0.0
                    )
                    rebs = float(vals[reb_idx])
                    pts = float(vals[pts_idx]) if pts_idx is not None and len(vals) > pts_idx else 0.0
                except ValueError:
                    continue
                if mins <= 0:
                    continue
                athlete = ath.get("athlete", {})
                player_rows.append({
                    "event_id": str(event_id),
                    "date": game_date,
                    "player_id": str(athlete.get("id", "")),
                    "player_name": athlete.get("displayName", ""),
                    "position": athlete.get("position", {}).get("abbreviation", ""),
                    "team": team_info[tid]["abbr"],
                    "opponent": opp_abbr,
                    "is_home": 1 if team_info[tid]["home_away"] == "home" else 0,
                    "starter": 1 if ath.get("starter") else 0,
                    "minutes": round(mins, 2),
                    "rebounds": int(rebs),
                    "points": int(pts),
                })

        # Team totals
        t_ids = list(team_info.keys())
        if len(t_ids) == 2:
            t0, t1 = team_info[t_ids[0]], team_info[t_ids[1]]
            home = t0 if t0["home_away"] == "home" else t1
            away = t1 if t0["home_away"] == "home" else t0
            team_rows.append({
                "event_id": str(event_id),
                "date": game_date,
                "home_team": home["abbr"],
                "away_team": away["abbr"],
                "home_reb": home["team_reb"],
                "away_reb": away["team_reb"],
                "total_reb": home["team_reb"] + away["team_reb"],
            })
        return {"players": player_rows, "game": team_rows}
    except Exception:
        return None


def fetch_nba(num_days: int = 80):
    print(f"=== Fetching NBA games from ESPN API (last {num_days} days + 2025-26 slice) ===")
    # Collect dates from two windows: recent 2026-27 regular season + late 2025-26 regular season
    date_list = []
    # Current 2026-27 regular season (Oct 21, 2026 -> Dec 19, 2026)
    d = date(2026, 10, 21)
    end1 = date(2026, 12, 19)
    while d <= end1:
        date_list.append(d.strftime("%Y%m%d"))
        d += timedelta(days=1)

    # Plus a window from 2025-26 regular season (Jan 15, 2026 -> Mar 15, 2026) for larger sample
    d = date(2026, 1, 15)
    end2 = date(2026, 3, 15)
    while d <= end2:
        date_list.append(d.strftime("%Y%m%d"))
        d += timedelta(days=1)

    event_items = {}
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(_fetch_scoreboard_date, ds) for ds in date_list]
        for fut in as_completed(futs):
            for eid, gdate in fut.result():
                event_items[eid] = gdate

    items = sorted(event_items.items(), key=lambda x: x[1])
    print(f"  Found {len(items)} completed regular-season NBA games. Fetching boxscores...")

    all_players = []
    all_games = []
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(_fetch_nba_summary, it) for it in items]
        done = 0
        for fut in as_completed(futs):
            done += 1
            res = fut.result()
            if res:
                all_players.extend(res["players"])
                all_games.extend(res["game"])
            if done % 100 == 0 or done == len(items):
                print(f"    {done}/{len(items)} summaries fetched...")

    if not all_players:
        raise RuntimeError("No NBA player boxscores could be downloaded.")

    df_p = pd.DataFrame(all_players).sort_values(["date", "event_id", "team", "player_name"]).reset_index(drop=True)
    df_g = pd.DataFrame(all_games).sort_values(["date", "event_id"]).reset_index(drop=True)

    p_out = DATA_DIR / "nba_player_rebounds.csv"
    g_out = DATA_DIR / "nba_game_rebounds.csv"
    df_p.to_csv(p_out, index=False)
    df_g.to_csv(g_out, index=False)
    print(f"Saved {len(df_p)} player-game rows to {p_out}")
    print(f"Saved {len(df_g)} team-game rows to {g_out}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "football":
        fetch_football()
    elif len(sys.argv) > 1 and sys.argv[1] == "nba":
        fetch_nba()
    else:
        fetch_football()
        fetch_nba()
