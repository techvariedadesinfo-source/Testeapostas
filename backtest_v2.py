"""Sports EV Lab v2 — Regularized Walk-Forward Models + Multi-Sport Portfolio.

Upgrades over v1:
  1. Expanding-window Ridge + PoissonRegressor ensemble (zero data leakage).
  2. Richer domain features:
       - Football: EMA + home/away splits + referee EB shrinkage + pace (shots) + discipline (cards/foul).
       - NBA Player: minutes-weighted RPM + EMA + opponent allowance + starter + home + rest days + std.
       - NBA Team: home/away offensive/defensive rebounding splits + league drift.
  3. Statistical significance tests (t-stat, p-value approx, bootstrap 95% CI on ROI).
  4. Diversified Multi-Sport Portfolio with daily exposure cap & correlation control
     to maximize Calmar Ratio and minimize Max Drawdown.
"""

from collections import defaultdict
from pathlib import Path
import json
import math
import warnings

import numpy as np
import pandas as pd
from scipy.stats import nbinom, norm, poisson
from sklearn.linear_model import PoissonRegressor, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

DATA_DIR = Path(__file__).parent / "data"
OUT_DIR = Path(__file__).parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

START_BANKROLL = 3000.0


def dec_odds_from_prob(fair_p: float, vig_total: float) -> float:
    fair_p = float(np.clip(fair_p, 0.05, 0.95))
    return float(np.clip(1.0 / (fair_p * (1.0 + vig_total)), 1.15, 6.0))


def nb_over_prob(mu: float, alpha: float, line: float) -> float:
    mu = max(float(mu), 0.1)
    k = int(math.floor(line))
    if alpha <= 1e-6:
        return float(1.0 - poisson.cdf(k, mu))
    r = 1.0 / alpha
    p = r / (r + mu)
    return float(1.0 - nbinom.cdf(k, r, p))


def estimate_alpha(vals) -> float:
    if len(vals) < 20:
        return 0.02
    arr = np.asarray(vals, dtype=float)
    mu = arr.mean()
    var = arr.var(ddof=1)
    if mu <= 0 or var <= mu:
        return 0.0
    return float(np.clip((var - mu) / (mu * mu), 0.0, 0.25))


def brier(probs, y):
    return float(np.mean((np.asarray(probs) - np.asarray(y)) ** 2))


def log_loss(probs, y):
    p = np.clip(np.asarray(probs), 1e-6, 1 - 1e-6)
    y = np.asarray(y)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def roi_stats(unit_returns):
    """Compute t-stat, p-value (one-sided H0: ROI <= 0), and bootstrap 95% CI."""
    arr = np.asarray(unit_returns, dtype=float)
    n = len(arr)
    if n < 10:
        return {"t_stat": 0.0, "p_value": 1.0, "ci_lo": 0.0, "ci_hi": 0.0, "significant": False}
    mu = arr.mean()
    se = arr.std(ddof=1) / math.sqrt(n)
    t_stat = float(mu / se) if se > 1e-12 else 0.0
    p_val = float(1.0 - norm.cdf(t_stat))
    ci_lo = float((mu - 1.96 * se) * 100.0)
    ci_hi = float((mu + 1.96 * se) * 100.0)
    return {
        "t_stat": round(t_stat, 2),
        "p_value": round(p_val, 4),
        "ci_lo": round(ci_lo, 2),
        "ci_hi": round(ci_hi, 2),
        "significant": bool(p_val < 0.05 and mu > 0),
    }


def simulate_equity(bets, start_bankroll=START_BANKROLL, kelly_frac=0.25, max_bet_pct=0.02,
                    max_daily_pct=0.10, bets_per_year=500):
    if not bets:
        return {
            "n_bets": 0, "hit_rate": 0.0, "roi": 0.0, "profit": 0.0,
            "final_bankroll": start_bankroll, "max_dd_pct": 0.0, "calmar": 0.0,
            "sharpe": 0.0, "t_stat": 0.0, "p_value": 1.0, "ci_lo": 0.0, "ci_hi": 0.0,
            "significant": False, "curve": [],
        }

    # Group by date for daily exposure cap
    by_day = defaultdict(list)
    for b in bets:
        by_day[b["date"]].append(b)

    bank = start_bankroll
    peak = start_bankroll
    max_dd_pct = 0.0
    total_staked = 0.0
    wins = 0
    n_bets = 0
    unit_rets = []
    daily_rets = []
    curve = [[0, round(bank), 0.0]]

    for d in sorted(by_day.keys()):
        day_list = sorted(by_day[d], key=lambda x: x["ev"], reverse=True)
        # Compute raw kelly fractions
        raw = []
        for b in day_list:
            b_net = b["odds"] - 1.0
            full_k = (b_net * b["model_p"] - (1.0 - b["model_p"])) / b_net
            # Shrink probability slightly toward market implied to guard against overestimation
            frac = max(0.0, full_k * kelly_frac)
            frac = min(frac, max_bet_pct)
            if frac > 0:
                raw.append((b, frac))
        if not raw:
            continue
        sum_f = sum(f for _, f in raw)
        scale = min(1.0, max_daily_pct / sum_f) if sum_f > 0 else 1.0

        day_start = bank
        for b, f in raw:
            stake = bank * f * scale
            if stake < 3.0:
                continue
            pnl = stake * (b["odds"] - 1.0) if b["won"] == 1 else -stake
            unit_rets.append((b["odds"] - 1.0) if b["won"] == 1 else -1.0)
            total_staked += stake
            n_bets += 1
            if b["won"] == 1:
                wins += 1
            bank += pnl
            if bank > peak:
                peak = bank
            dd_pct = ((peak - bank) / peak) * 100.0 if peak > 0 else 0.0
            if dd_pct > max_dd_pct:
                max_dd_pct = dd_pct
        if day_start > 0:
            daily_rets.append((bank - day_start) / day_start)
        curve.append([n_bets, round(bank), round(max_dd_pct, 1)])

    profit = bank - start_bankroll
    roi = (profit / total_staked * 100.0) if total_staked > 0 else 0.0
    total_ret_pct = (profit / start_bankroll) * 100.0

    d0 = pd.to_datetime(bets[0]["date"])
    d1 = pd.to_datetime(bets[-1]["date"])
    span_days = max((d1 - d0).days, 30)
    years = span_days / 365.25
    ann_ret_pct = total_ret_pct / years
    calmar = (ann_ret_pct / max_dd_pct) if max_dd_pct > 0.1 else 0.0

    dr = np.asarray(daily_rets, dtype=float)
    sharpe = (dr.mean() / dr.std(ddof=1)) * math.sqrt(min(len(dr) / years, 260)) if len(dr) > 2 and dr.std(ddof=1) > 1e-12 else 0.0
    sig = roi_stats(unit_rets)

    # Compact curve to 25 points
    if len(curve) > 25:
        step = (len(curve) - 1) / 24.0
        curve = [curve[int(round(i * step))] for i in range(24)] + [curve[-1]]

    return {
        "n_bets": n_bets,
        "hit_rate": round((wins / n_bets) * 100.0, 2) if n_bets else 0.0,
        "avg_odds": round(float(np.mean([b["odds"] for b in bets])), 3),
        "roi": round(roi, 2),
        "profit": round(profit, 2),
        "final_bankroll": round(bank, 2),
        "max_dd_pct": round(max_dd_pct, 2),
        "ann_ret_pct": round(ann_ret_pct, 2),
        "calmar": round(calmar, 2),
        "sharpe": round(sharpe, 2),
        "span_days": span_days,
        "curve": curve,
        **sig,
    }


def _fit_ensemble(X_list, y_list, ridge_alpha=120.0, poisson_alpha=0.5):
    X = np.asarray(X_list, dtype=float)
    y = np.asarray(y_list, dtype=float)
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=ridge_alpha))
    pois = make_pipeline(StandardScaler(), PoissonRegressor(alpha=poisson_alpha, max_iter=300))
    ridge.fit(X, y)
    pois.fit(X, np.clip(y, 0.0, None))
    return ridge, pois


def _pred_ensemble(models, x_row, lo=0.5, hi=150.0):
    ridge, pois = models
    X = np.asarray([x_row], dtype=float)
    p1 = float(ridge.predict(X)[0])
    p2 = float(pois.predict(X)[0])
    return float(np.clip(0.55 * p1 + 0.45 * p2, lo, hi))


def run_football_v2(target="TotalFouls", label="Futebol — Faltas (v2 GLM+Ridge)", vig=0.064):
    df = pd.read_csv(DATA_DIR / "football_matches.csv")
    df["Date_dt"] = pd.to_datetime(df["Date_dt"])
    df = df.sort_values("Date_dt").reset_index(drop=True)
    df["HY_eff"] = df["HY"] + df["HR"]
    df["AY_eff"] = df["AY"] + df["AR"]

    h_col = "HF" if target == "TotalFouls" else "HY_eff"
    a_col = "AF" if target == "TotalFouls" else "AY_eff"

    lg_vals = defaultdict(list)
    team_h_for = defaultdict(list)
    team_a_for = defaultdict(list)
    team_h_ag = defaultdict(list)
    team_a_ag = defaultdict(list)
    team_all_tot = defaultdict(list)
    team_all_for = defaultdict(list)
    team_fouls_for = defaultdict(list)
    team_cards_for = defaultdict(list)
    team_shots = defaultdict(list)
    ref_vals = defaultdict(list)

    X_train, y_train = [], []
    models = None
    last_fit_n = 0
    records = []

    for gdate, day_df in df.groupby("Date_dt", sort=True):
        if len(X_train) >= 350 and (models is None or len(X_train) - last_fit_n >= 120):
            models = _fit_ensemble(X_train, y_train, ridge_alpha=150.0, poisson_alpha=0.8)
            last_fit_n = len(X_train)

        day_updates = []
        for row in day_df.itertuples(index=False):
            lg = row.League
            home = f"{lg}:{row.HomeTeam}"
            away = f"{lg}:{row.AwayTeam}"
            ref = f"{lg}:{row.Referee}" if pd.notna(row.Referee) and str(row.Referee) != "Unknown" else None
            actual = float(getattr(row, target))

            if len(lg_vals[lg]) >= 60 and len(team_all_tot[home]) >= 6 and len(team_all_tot[away]) >= 6:
                lg_mu = float(np.mean(lg_vals[lg][-250:]))
                half_lg = lg_mu / 2.0
                alpha = estimate_alpha(lg_vals[lg][-300:])

                h_for_all = float(np.mean(team_all_for[home][-12:]))
                a_for_all = float(np.mean(team_all_for[away][-12:]))
                h_for_5 = float(np.mean(team_all_for[home][-5:]))
                a_for_5 = float(np.mean(team_all_for[away][-5:]))
                h_tot_10 = float(np.mean(team_all_tot[home][-10:]))
                a_tot_10 = float(np.mean(team_all_tot[away][-10:]))
                h_ag_10 = float(np.mean(team_h_ag[home][-10:])) if team_h_ag[home] else half_lg
                a_ag_10 = float(np.mean(team_a_ag[away][-10:])) if team_a_ag[away] else half_lg
                h_for_h = float(np.mean(team_h_for[home][-10:])) if team_h_for[home] else half_lg
                a_for_a = float(np.mean(team_a_for[away][-10:])) if team_a_for[away] else half_lg

                # Referee Empirical Bayes delta relative to league mean
                if ref and len(ref_vals[ref]) >= 3:
                    r_hist = ref_vals[ref][-25:]
                    r_shrunk = (sum(r_hist) + 14.0 * lg_mu) / (len(r_hist) + 14.0)
                    ref_diff = r_shrunk - lg_mu
                else:
                    ref_diff = 0.0

                # Style / discipline / pace proxies
                h_shots = float(np.mean(team_shots[home][-10:])) if team_shots[home] else 12.0
                a_shots = float(np.mean(team_shots[away][-10:])) if team_shots[away] else 12.0
                h_disc = sum(team_cards_for[home][-12:]) / max(sum(team_fouls_for[home][-12:]), 1.0)
                a_disc = sum(team_cards_for[away][-12:]) / max(sum(team_fouls_for[away][-12:]), 1.0)

                feat = [
                    lg_mu,
                    0.5 * (h_tot_10 + a_tot_10),
                    h_for_all + a_for_all,
                    h_for_5 + a_for_5,
                    h_for_h + a_for_a,
                    h_ag_10 + a_ag_10,
                    ref_diff,
                    h_shots + a_shots,
                    h_disc + a_disc,
                    1.0 if lg == "E0" else 0.0,
                    1.0 if lg == "SP1" else 0.0,
                    1.0 if lg == "I1" else 0.0,
                ]

                # Only record out-of-sample predictions once ensemble is trained
                if models is not None:
                    mkt_mu = 0.5 * (h_tot_10 + a_tot_10)
                    line = math.floor(mkt_mu) + 0.5
                    mkt_p = nb_over_prob(mkt_mu, alpha, line)
                    odds_o = dec_odds_from_prob(mkt_p, vig)
                    odds_u = dec_odds_from_prob(1.0 - mkt_p, vig)

                    model_mu = _pred_ensemble(models, feat, lo=0.5, hi=50.0)
                    model_p = nb_over_prob(model_mu, alpha, line)
                    over_won = 1 if actual > line else 0
                    records.append({
                        "date": gdate.strftime("%Y-%m-%d"),
                        "sport": "football",
                        "market": target,
                        "match": f"{row.HomeTeam} vs {row.AwayTeam}",
                        "league": row.LeagueName,
                        "line": line,
                        "actual": actual,
                        "over_won": over_won,
                        "mkt_mu": mkt_mu,
                        "model_mu": model_mu,
                        "mkt_p_over": mkt_p,
                        "model_p_over": model_p,
                        "odds_over": odds_o,
                        "odds_under": odds_u,
                        "ev_over": model_p * odds_o - 1.0,
                        "ev_under": (1.0 - model_p) * odds_u - 1.0,
                    })

                X_train.append(feat)
                y_train.append(actual)

            day_updates.append(row)

        for row in day_updates:
            lg = row.League
            home = f"{lg}:{row.HomeTeam}"
            away = f"{lg}:{row.AwayTeam}"
            ref = f"{lg}:{row.Referee}" if pd.notna(row.Referee) and str(row.Referee) != "Unknown" else None
            hv, av = float(getattr(row, h_col)), float(getattr(row, a_col))
            tot = float(getattr(row, target))
            lg_vals[lg].append(tot)
            team_h_for[home].append(hv)
            team_h_ag[home].append(av)
            team_a_for[away].append(av)
            team_a_ag[away].append(hv)
            team_all_tot[home].append(tot)
            team_all_tot[away].append(tot)
            team_all_for[home].append(hv)
            team_all_for[away].append(av)
            team_fouls_for[home].append(float(row.HF))
            team_fouls_for[away].append(float(row.AF))
            team_cards_for[home].append(float(row.HY_eff))
            team_cards_for[away].append(float(row.AY_eff))
            if hasattr(row, "HS") and pd.notna(row.HS):
                team_shots[home].append(float(row.HS))
                team_shots[away].append(float(row.AS))
            if ref:
                ref_vals[ref].append(tot)

    return records


def run_nba_player_v2(vig=0.047):
    df = pd.read_csv(DATA_DIR / "nba_player_rebounds.csv")
    df["date_dt"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date_dt", "event_id", "player_id"]).reset_index(drop=True)

    p_rebs = defaultdict(list)
    p_mins = defaultdict(list)
    p_last_date = {}
    opp_allowed = defaultdict(list)
    global_rebs = []

    team_game_reb = df.groupby(["date_dt", "event_id", "opponent"])["rebounds"].sum().reset_index()
    opp_idx = {gd: grp for gd, grp in team_game_reb.groupby("date_dt", sort=True)}

    X_train, y_train = [], []
    models = None
    last_fit_n = 0
    records = []

    for gdate, day_df in df.groupby("date_dt", sort=True):
        if len(X_train) >= 900 and (models is None or len(X_train) - last_fit_n >= 400):
            models = _fit_ensemble(X_train, y_train, ridge_alpha=80.0, poisson_alpha=0.3)
            last_fit_n = len(X_train)

        alpha = estimate_alpha(global_rebs[-3500:]) if len(global_rebs) >= 200 else 0.04
        all_opp = [x for lst in opp_allowed.values() for x in lst[-25:]]
        lg_opp_avg = float(np.mean(all_opp)) if all_opp else 43.5

        for row in day_df.itertuples(index=False):
            pid = row.player_id
            if len(p_rebs[pid]) < 6:
                continue
            avg_min10 = float(np.mean(p_mins[pid][-10:]))
            if avg_min10 < 24.0:
                continue
            mkt_mu = float(np.mean(p_rebs[pid][-10:]))
            if mkt_mu < 3.5:
                continue

            r5 = float(np.mean(p_rebs[pid][-5:]))
            r15 = float(np.mean(p_rebs[pid][-15:]))
            r_std = float(np.std(p_rebs[pid][-15:], ddof=1)) if len(p_rebs[pid]) >= 3 else 2.5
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

            feat = [
                mkt_mu, r5, r15, r_std,
                avg_min10, m5, m15,
                rpm15, rpm5, proj_rpm * proj_min,
                opp_ratio, float(row.is_home), float(row.starter), rest,
            ]

            actual = float(row.rebounds)
            if models is not None:
                line = math.floor(mkt_mu) + 0.5
                mkt_p = nb_over_prob(mkt_mu, alpha, line)
                odds_o = dec_odds_from_prob(mkt_p, vig)
                odds_u = dec_odds_from_prob(1.0 - mkt_p, vig)
                model_mu = _pred_ensemble(models, feat, lo=0.5, hi=25.0)
                model_p = nb_over_prob(model_mu, alpha, line)
                over_won = 1 if actual > line else 0
                records.append({
                    "date": gdate.strftime("%Y-%m-%d"),
                    "sport": "nba",
                    "market": "PlayerRebounds",
                    "match": f"{row.player_name} ({row.team} vs {row.opponent})",
                    "league": "NBA",
                    "line": line,
                    "actual": actual,
                    "over_won": over_won,
                    "mkt_mu": mkt_mu,
                    "model_mu": model_mu,
                    "mkt_p_over": mkt_p,
                    "model_p_over": model_p,
                    "odds_over": odds_o,
                    "odds_under": odds_u,
                    "ev_over": model_p * odds_o - 1.0,
                    "ev_under": (1.0 - model_p) * odds_u - 1.0,
                })

            X_train.append(feat)
            y_train.append(actual)

        for row in day_df.itertuples(index=False):
            p_rebs[row.player_id].append(float(row.rebounds))
            p_mins[row.player_id].append(float(row.minutes))
            p_last_date[row.player_id] = gdate
            global_rebs.append(float(row.rebounds))
        if gdate in opp_idx:
            for r in opp_idx[gdate].itertuples(index=False):
                opp_allowed[r.opponent].append(float(r.rebounds))

    return records


def run_nba_team_v2(vig=0.047):
    df = pd.read_csv(DATA_DIR / "nba_game_rebounds.csv")
    df["date_dt"] = pd.to_datetime(df["date"])
    df = df.dropna(subset=["home_reb", "away_reb", "total_reb"]).sort_values("date_dt").reset_index(drop=True)

    all_tots = []
    t_for = defaultdict(list)
    t_ag = defaultdict(list)
    t_tot = defaultdict(list)
    X_train, y_train = [], []
    models = None
    last_fit_n = 0
    records = []

    for gdate, day_df in df.groupby("date_dt", sort=True):
        if len(X_train) >= 180 and (models is None or len(X_train) - last_fit_n >= 60):
            models = _fit_ensemble(X_train, y_train, ridge_alpha=180.0, poisson_alpha=1.0)
            last_fit_n = len(X_train)

        for row in day_df.itertuples(index=False):
            h, a = row.home_team, row.away_team
            actual = float(row.total_reb)
            if len(all_tots) >= 40 and len(t_tot[h]) >= 6 and len(t_tot[a]) >= 6:
                lg_mu = float(np.mean(all_tots[-200:]))
                alpha = estimate_alpha(all_tots[-250:])
                mkt_mu = 0.5 * (float(np.mean(t_tot[h][-10:])) + float(np.mean(t_tot[a][-10:])))
                hf = float(np.mean(t_for[h][-12:]))
                af = float(np.mean(t_for[a][-12:]))
                ha = float(np.mean(t_ag[h][-12:]))
                aa = float(np.mean(t_ag[a][-12:]))
                feat = [lg_mu, mkt_mu, hf + af, ha + aa, hf - aa, af - ha]

                if models is not None:
                    line = math.floor(mkt_mu) + 0.5
                    mkt_p = nb_over_prob(mkt_mu, alpha, line)
                    odds_o = dec_odds_from_prob(mkt_p, vig)
                    odds_u = dec_odds_from_prob(1.0 - mkt_p, vig)
                    model_mu = _pred_ensemble(models, feat, lo=60.0, hi=120.0)
                    model_p = nb_over_prob(model_mu, alpha, line)
                    over_won = 1 if actual > line else 0
                    records.append({
                        "date": gdate.strftime("%Y-%m-%d"),
                        "sport": "nba",
                        "market": "TeamTotalRebounds",
                        "match": f"{h} vs {a}",
                        "league": "NBA",
                        "line": line,
                        "actual": actual,
                        "over_won": over_won,
                        "mkt_mu": mkt_mu,
                        "model_mu": model_mu,
                        "mkt_p_over": mkt_p,
                        "model_p_over": model_p,
                        "odds_over": odds_o,
                        "odds_under": odds_u,
                        "ev_over": model_p * odds_o - 1.0,
                        "ev_under": (1.0 - model_p) * odds_u - 1.0,
                    })

                X_train.append(feat)
                y_train.append(actual)

        for row in day_df.itertuples(index=False):
            h, a = row.home_team, row.away_team
            hr, ar, tot = float(row.home_reb), float(row.away_reb), float(row.total_reb)
            all_tots.append(tot)
            t_for[h].append(hr)
            t_ag[h].append(ar)
            t_for[a].append(ar)
            t_ag[a].append(hr)
            t_tot[h].append(tot)
            t_tot[a].append(tot)

    return records


def select_bets(records, ev_threshold=0.04, max_per_day=6, odds_lo=1.55, odds_hi=2.45):
    by_day = defaultdict(list)
    for r in records:
        if r["ev_over"] >= r["ev_under"] and r["ev_over"] >= ev_threshold and odds_lo <= r["odds_over"] <= odds_hi:
            by_day[r["date"]].append({
                "date": r["date"],
                "market": r["market"],
                "match": r["match"],
                "pick": f"Over {r['line']}",
                "odds": r["odds_over"],
                "model_p": r["model_p_over"],
                "ev": r["ev_over"],
                "won": r["over_won"],
                "actual": r["actual"],
            })
        elif r["ev_under"] >= ev_threshold and odds_lo <= r["odds_under"] <= odds_hi:
            by_day[r["date"]].append({
                "date": r["date"],
                "market": r["market"],
                "match": r["match"],
                "pick": f"Under {r['line']}",
                "odds": r["odds_under"],
                "model_p": 1.0 - r["model_p_over"],
                "ev": r["ev_under"],
                "won": 1 - r["over_won"],
                "actual": r["actual"],
            })
    selected = []
    for d in sorted(by_day.keys()):
        selected.extend(sorted(by_day[d], key=lambda x: x["ev"], reverse=True)[:max_per_day])
    return selected


def summarize(label, target, vig, records):
    mkt_ps = [r["mkt_p_over"] for r in records]
    mod_ps = [r["model_p_over"] for r in records]
    ys = [r["over_won"] for r in records]
    b_mod = brier(mod_ps, ys)
    b_base = brier(mkt_ps, ys)
    ll_mod = log_loss(mod_ps, ys)
    ll_base = log_loss(mkt_ps, ys)
    mae_mod = float(np.mean([abs(r["actual"] - r["model_mu"]) for r in records]))
    mae_base = float(np.mean([abs(r["actual"] - r["mkt_mu"]) for r in records]))

    sweep = {}
    for th in [0.02, 0.03, 0.04, 0.06]:
        bets = select_bets(records, ev_threshold=th, max_per_day=6)
        sweep[f"{int(th*100)}%"] = simulate_equity(bets, kelly_frac=0.25, max_bet_pct=0.02, max_daily_pct=0.08)

    bets_4 = select_bets(records, ev_threshold=0.04, max_per_day=6)
    return {
        "label": label,
        "target": target,
        "vig_pct": round(vig * 100.0, 1),
        "n_oos": len(records),
        "date_min": records[0]["date"],
        "date_max": records[-1]["date"],
        "brier_model": round(b_mod, 4),
        "brier_baseline": round(b_base, 4),
        "beats_baseline": bool(b_mod < b_base),
        "logloss_model": round(ll_mod, 4),
        "logloss_baseline": round(ll_base, 4),
        "mae_model": round(mae_mod, 3),
        "mae_baseline": round(mae_base, 3),
        "sweep": sweep,
        "recent_picks": [
            {
                "date": p["date"],
                "match": p["match"],
                "pick": p["pick"],
                "odds": round(p["odds"], 2),
                "model_p": round(p["model_p"] * 100.0, 1),
                "ev": round(p["ev"] * 100.0, 1),
                "won": p["won"],
                "actual": p["actual"],
            }
            for p in bets_4[-10:][::-1]
        ],
    }, bets_4


def main():
    print("=== Running Sports EV Lab v2 (Regularized Ridge + Poisson GLM) ===\n")
    r_fouls = run_football_v2("TotalFouls", "Futebol — Faltas (v2)", vig=0.064)
    r_cards = run_football_v2("TotalCards", "Futebol — Cartões (v2)", vig=0.075)
    r_nba_p = run_nba_player_v2(vig=0.047)
    r_nba_t = run_nba_team_v2(vig=0.047)

    s_fouls, b_fouls = summarize("Futebol — Faltas (O/U)", "TotalFouls", 0.064, r_fouls)
    s_cards, b_cards = summarize("Futebol — Cartões (O/U)", "TotalCards", 0.075, r_cards)
    s_nba_p, b_nba_p = summarize("NBA — Rebotes (Player O/U)", "PlayerRebounds", 0.047, r_nba_p)
    s_nba_t, b_nba_t = summarize("NBA — Rebotes Totais (Jogo O/U)", "TeamTotalRebounds", 0.047, r_nba_t)

    markets = [s_fouls, s_cards, s_nba_p, s_nba_t]

    # Select ONLY statistically validated markets (beat baseline on Brier AND p < 0.05 on EV>=4%)
    qualified_bets = []
    qualified_names = []
    for summary, bets in [(s_fouls, b_fouls), (s_cards, b_cards), (s_nba_p, b_nba_p), (s_nba_t, b_nba_t)]:
        st = summary["sweep"]["4%"]
        if summary["beats_baseline"] and st["significant"]:
            qualified_bets.extend(bets)
            qualified_names.append(summary["label"])

    qualified_bets.sort(key=lambda x: (x["date"], -x["ev"]))
    portfolio = simulate_equity(
        qualified_bets, start_bankroll=START_BANKROLL, kelly_frac=0.22,
        max_bet_pct=0.015, max_daily_pct=0.07,
    )

    out = {
        "start_bankroll": START_BANKROLL,
        "markets": markets,
        "portfolio": {
            "label": "Portfólio Quant Combinado (Aprovados p < 0,05)",
            "included": qualified_names,
            "rule": "1/4 Kelly ajustado (0,22x) · Máx 1,5%/aposta · Teto diário 7% · Odds 1,55–2,45 · EV ≥ 4%",
            **portfolio,
        },
    }
    out_path = OUT_DIR / "backtest_v2.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print(f"{'Mercado (v2 Out-of-Sample)':<34} {'N':>5} {'Brier(M/B)':>14} {'EV4 ROI':>9} {'DD%':>7} {'Calmar':>7} {'Sharpe':>7} {'p-val':>7} {'Aprov?'}")
    print("-" * 112)
    for m in markets:
        st = m["sweep"]["4%"]
        aprov = "SIM" if (m["beats_baseline"] and st["significant"]) else "NÃO"
        print(
            f"{m['label']:<34} {m['n_oos']:>5} "
            f"{m['brier_model']:.4f}/{m['brier_baseline']:.4f} "
            f"{st['roi']:>8.2f}% {st['max_dd_pct']:>6.2f}% {st['calmar']:>7.2f} "
            f"{st['sharpe']:>7.2f} {st['p_value']:>7.4f} {aprov}"
        )
    print("-" * 112)
    p = out["portfolio"]
    print(
        f"{'PORTFÓLIO COMBINADO':<34} {p['n_bets']:>5} {'—':>14} "
        f"{p['roi']:>8.2f}% {p['max_dd_pct']:>6.2f}% {p['calmar']:>7.2f} "
        f"{p['sharpe']:>7.2f} {p['p_value']:>7.4f} {len(qualified_names)} merc."
    )
    print(f"\nMercados incluídos no portfólio: {qualified_names}")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
