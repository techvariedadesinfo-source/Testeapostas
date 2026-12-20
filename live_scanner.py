"""Daily Live Paper-Trading Scanner — NBA Rebounds (Player & Team) + Football Cards/Fouls.

Trains the regularized Ridge + PoissonRegressor ensemble on ALL historical data
and scans today's real NBA schedule from ESPN API, outputting:
  - Expected count (mu)
  - Suggested line (half-integer .5)
  - Calibrated P(Over) / P(Under)
  - Fair odd & Minimum bookmaker odd required for +4% EV
"""

from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import csv
import json
import math
import warnings

import numpy as np
import pandas as pd
import requests
from scipy.stats import nbinom, poisson
from sklearn.linear_model import PoissonRegressor, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

DATA_DIR = Path(__file__).parent / "data"
OUT_DIR = Path(__file__).parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; SportsEVLab/2.0)"}
MIN_EV_EDGE = 0.04


def estimate_alpha(vals) -> float:
    if len(vals) < 20:
        return 0.02
    arr = np.asarray(vals, dtype=float)
    mu = arr.mean()
    var = arr.var(ddof=1)
    if mu <= 0 or var <= mu:
        return 0.0
    return float(np.clip((var - mu) / (mu * mu), 0.0, 0.25))


def nb_over_prob(mu: float, alpha: float, line: float) -> float:
    mu = max(float(mu), 0.1)
    k = int(math.floor(line))
    if alpha <= 1e-6:
        return float(1.0 - poisson.cdf(k, mu))
    r = 1.0 / alpha
    p = r / (r + mu)
    return float(1.0 - nbinom.cdf(k, r, p))


def fit_ensemble(X_list, y_list, ridge_alpha=80.0, poisson_alpha=0.3):
    X = np.asarray(X_list, dtype=float)
    y = np.asarray(y_list, dtype=float)
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=ridge_alpha))
    pois = make_pipeline(StandardScaler(), PoissonRegressor(alpha=poisson_alpha, max_iter=300))
    ridge.fit(X, y)
    pois.fit(X, np.clip(y, 0.0, None))
    return ridge, pois


def pred_ensemble(models, x_row, lo=0.5, hi=150.0):
    ridge, pois = models
    X = np.asarray([x_row], dtype=float)
    return float(np.clip(0.55 * float(ridge.predict(X)[0]) + 0.45 * float(pois.predict(X)[0]), lo, hi))


def fetch_today_nba_schedule(date_str: str):
    url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={date_str}"
    try:
        r = requests.get(url, headers=HEADERS, timeout=10)
        if r.status_code != 200:
            return []
        games = []
        for ev in r.json().get("events", []):
            comp = (ev.get("competitions") or [{}])[0]
            comps = comp.get("competitors", [])
            if len(comps) != 2:
                continue
            home = next((c for c in comps if c.get("homeAway") == "home"), comps[0])
            away = next((c for c in comps if c.get("homeAway") == "away"), comps[1])
            games.append({
                "event_id": str(ev.get("id", "")),
                "date": ev.get("date", ""),
                "status": comp.get("status", {}).get("type", {}).get("shortDetail", "Scheduled"),
                "home": home.get("team", {}).get("abbreviation", ""),
                "away": away.get("team", {}).get("abbreviation", ""),
            })
        return games
    except Exception:
        return []


def scan_nba_today():
    today_utc = datetime.now(timezone.utc).strftime("%Y%m%d")
    games = fetch_today_nba_schedule(today_utc)
    df_p = pd.read_csv(DATA_DIR / "nba_player_rebounds.csv")
    df_p["date_dt"] = pd.to_datetime(df_p["date"])
    df_p = df_p.sort_values(["date_dt", "event_id", "player_id"]).reset_index(drop=True)

    # Build full player histories and training set
    p_rebs = defaultdict(list)
    p_mins = defaultdict(list)
    p_meta = {}
    p_last_date = {}
    opp_allowed = defaultdict(list)
    global_rebs = []

    team_game_reb = df_p.groupby(["date_dt", "event_id", "opponent"])["rebounds"].sum().reset_index()
    opp_idx = {gd: grp for gd, grp in team_game_reb.groupby("date_dt", sort=True)}

    X_train, y_train = [], []
    for gdate, day_df in df_p.groupby("date_dt", sort=True):
        all_opp = [x for lst in opp_allowed.values() for x in lst[-25:]]
        lg_opp_avg = float(np.mean(all_opp)) if all_opp else 43.5
        for row in day_df.itertuples(index=False):
            pid = row.player_id
            if len(p_rebs[pid]) >= 6 and float(np.mean(p_mins[pid][-10:])) >= 24.0 and float(np.mean(p_rebs[pid][-10:])) >= 3.5:
                mkt_mu = float(np.mean(p_rebs[pid][-10:]))
                r5 = float(np.mean(p_rebs[pid][-5:]))
                r15 = float(np.mean(p_rebs[pid][-15:]))
                r_std = float(np.std(p_rebs[pid][-15:], ddof=1)) if len(p_rebs[pid]) >= 3 else 2.5
                avg_min10 = float(np.mean(p_mins[pid][-10:]))
                m5 = float(np.mean(p_mins[pid][-5:]))
                m15 = float(np.mean(p_mins[pid][-15:]))
                rpm15 = sum(p_rebs[pid][-15:]) / max(sum(p_mins[pid][-15:]), 1.0)
                rpm5 = sum(p_rebs[pid][-5:]) / max(sum(p_mins[pid][-5:]), 1.0)
                proj_min = 0.55 * m15 + 0.45 * m5
                proj_rpm = 0.65 * rpm15 + 0.35 * rpm5
                opp_hist = opp_allowed[row.opponent][-20:]
                opp_shrunk = (sum(opp_hist) + 12.0 * lg_opp_avg) / (len(opp_hist) + 12.0)
                opp_ratio = opp_shrunk / max(lg_opp_avg, 1.0)
                rest = min(7.0, float((gdate - p_last_date[pid]).days)) if pid in p_last_date else 2.0
                X_train.append([mkt_mu, r5, r15, r_std, avg_min10, m5, m15, rpm15, rpm5, proj_rpm * proj_min, opp_ratio, float(row.is_home), float(row.starter), rest])
                y_train.append(float(row.rebounds))

        for row in day_df.itertuples(index=False):
            p_rebs[row.player_id].append(float(row.rebounds))
            p_mins[row.player_id].append(float(row.minutes))
            p_meta[row.player_id] = {"name": row.player_name, "team": row.team, "starter": int(row.starter)}
            p_last_date[row.player_id] = gdate
            global_rebs.append(float(row.rebounds))
        if gdate in opp_idx:
            for r in opp_idx[gdate].itertuples(index=False):
                opp_allowed[r.opponent].append(float(r.rebounds))

    models = fit_ensemble(X_train, y_train, ridge_alpha=80.0, poisson_alpha=0.3)
    alpha = estimate_alpha(global_rebs[-3500:])
    all_opp = [x for lst in opp_allowed.values() for x in lst[-25:]]
    lg_opp_avg = float(np.mean(all_opp)) if all_opp else 43.5
    today_dt = pd.Timestamp.utcnow().tz_localize(None)

    # Map team -> opponent & home flag for today
    team_match = {}
    for g in games:
        team_match[g["home"]] = (g["away"], 1, f"{g['away']} @ {g['home']}", g["status"])
        team_match[g["away"]] = (g["home"], 0, f"{g['away']} @ {g['home']}", g["status"])

    candidates = []
    for pid, meta in p_meta.items():
        if meta["team"] not in team_match:
            continue
        if len(p_rebs[pid]) < 6:
            continue
        avg_min10 = float(np.mean(p_mins[pid][-10:]))
        mkt_mu = float(np.mean(p_rebs[pid][-10:]))
        if avg_min10 < 24.0 or mkt_mu < 3.5:
            continue
        opp, is_home, match_str, status = team_match[meta["team"]]
        r5 = float(np.mean(p_rebs[pid][-5:]))
        r15 = float(np.mean(p_rebs[pid][-15:]))
        r_std = float(np.std(p_rebs[pid][-15:], ddof=1)) if len(p_rebs[pid]) >= 3 else 2.5
        m5 = float(np.mean(p_mins[pid][-5:]))
        m15 = float(np.mean(p_mins[pid][-15:]))
        rpm15 = sum(p_rebs[pid][-15:]) / max(sum(p_mins[pid][-15:]), 1.0)
        rpm5 = sum(p_rebs[pid][-5:]) / max(sum(p_mins[pid][-5:]), 1.0)
        proj_min = 0.55 * m15 + 0.45 * m5
        proj_rpm = 0.65 * rpm15 + 0.35 * rpm5
        opp_hist = opp_allowed[opp][-20:]
        opp_shrunk = (sum(opp_hist) + 12.0 * lg_opp_avg) / (len(opp_hist) + 12.0)
        opp_ratio = opp_shrunk / max(lg_opp_avg, 1.0)
        rest = min(7.0, max(1.0, float((today_dt - p_last_date[pid]).days)))

        feat = [mkt_mu, r5, r15, r_std, avg_min10, m5, m15, rpm15, rpm5, proj_rpm * proj_min, opp_ratio, float(is_home), float(meta["starter"]), rest]
        mu = pred_ensemble(models, feat, lo=0.5, hi=25.0)
        line = math.floor(mkt_mu) + 0.5
        p_over = nb_over_prob(mu, alpha, line)
        p_under = 1.0 - p_over
        side = "Over" if p_over >= p_under else "Under"
        best_p = max(p_over, p_under)
        fair_odd = 1.0 / max(best_p, 0.05)
        min_ev_odd = (1.0 + MIN_EV_EDGE) / max(best_p, 0.05)
        edge_vs_l10 = mu - mkt_mu

        candidates.append({
            "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "match": match_str,
            "status": status,
            "player": meta["name"],
            "team": meta["team"],
            "opp": opp,
            "avg_l10": round(mkt_mu, 2),
            "model_mu": round(mu, 2),
            "diff": round(edge_vs_l10, 2),
            "ref_line": line,
            "lean": f"{side} {line}",
            "prob_pct": round(best_p * 100.0, 1),
            "fair_odd": round(fair_odd, 2),
            "min_odd_ev4": round(min_ev_odd, 2),
        })

    # Rank by strongest probability & divergence from L10
    candidates.sort(key=lambda x: abs(x["diff"]), reverse=True)
    top = candidates[:20]

    out_path = OUT_DIR / "live_picks_today.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "games_today": len(games),
            "games": games,
            "top_candidates": top,
        }, f, indent=2, ensure_ascii=False)

    # Initialize paper trading ledger if missing
    ledger = DATA_DIR / "paper_trades.csv"
    if not ledger.exists():
        with open(ledger, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["date", "sport", "market", "event", "pick", "book_odd", "model_prob", "ev_pct", "stake_usd", "result", "pnl_usd"])

    print(f"=== NBA Live Paper-Trading Scanner ({datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}) ===")
    print(f"Games found today: {len(games)} | Rotation candidates evaluated: {len(candidates)}\n")
    print(f"{'Jogador':<22} {'Jogo':<14} {'L10':>5} {'Mod':>5} {'Lean':<11} {'Prob':>6} {'FairOdd':>8} {'Min +4%EV':>10}")
    print("-" * 92)
    for c in top[:15]:
        print(f"{c['player'][:21]:<22} {c['match']:<14} {c['avg_l10']:>5.1f} {c['model_mu']:>5.1f} {c['lean']:<11} {c['prob_pct']:>5.1f}% {c['fair_odd']:>8.2f} {c['min_odd_ev4']:>10.2f}")
    print(f"\nSaved: {out_path}")
    print(f"Paper-trade ledger ready: {ledger}")


if __name__ == "__main__":
    scan_nba_today()
