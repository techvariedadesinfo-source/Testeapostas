"""Walk-forward backtest comparing Football (Fouls, Cards) and NBA (Rebounds).

Zero data leakage: every prediction only uses observations strictly before game date.
Benchmarks each richer statistical model against a naive rolling-average "market"
priced with realistic two-way sportsbook vig:
  - Football Fouls O/U: ~6.4% hold (1.88 / 1.88 fair 50/50 line)
  - Football Cards O/U: ~7.5% hold (1.86 / 1.86 fair 50/50 line)
  - NBA Player Rebounds O/U: ~4.7% hold (1.91 / 1.91 fair 50/50 line)
  - NBA Team Total Rebounds O/U: ~4.7% hold (1.91 / 1.91 fair 50/50 line)
"""

from collections import defaultdict
from pathlib import Path
import json
import math

import numpy as np
import pandas as pd
from scipy.stats import nbinom, poisson

DATA_DIR = Path(__file__).parent / "data"
OUT_DIR = Path(__file__).parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

START_BANKROLL = 3000.0
FLAT_STAKE = 100.0


def dec_odds_from_prob(fair_p: float, vig_total: float) -> float:
    """Convert fair probability to decimal odds with symmetric overround."""
    fair_p = float(np.clip(fair_p, 0.05, 0.95))
    implied = fair_p * (1.0 + vig_total)
    return float(np.clip(1.0 / implied, 1.15, 6.0))


def nb_over_prob(mu: float, alpha: float, line: float) -> float:
    """P(X > line) for Negative Binomial with mean mu and var = mu + alpha*mu^2.
    Falls back to Poisson when alpha <= 1e-6.
    """
    mu = max(mu, 0.1)
    k = int(math.floor(line))
    if alpha <= 1e-6:
        return float(1.0 - poisson.cdf(k, mu))
    r = 1.0 / alpha
    p = r / (r + mu)
    return float(1.0 - nbinom.cdf(k, r, p))


def estimate_alpha(vals) -> float:
    """Method-of-moments overdispersion parameter alpha in Var = mu + alpha*mu^2."""
    if len(vals) < 15:
        return 0.0
    arr = np.asarray(vals, dtype=float)
    mu = arr.mean()
    var = arr.var(ddof=1)
    if mu <= 0 or var <= mu:
        return 0.0
    return float(np.clip((var - mu) / (mu * mu), 0.0, 0.25))


def brier(probs, outcomes):
    p = np.asarray(probs, dtype=float)
    y = np.asarray(outcomes, dtype=float)
    return float(np.mean((p - y) ** 2))


def log_loss(probs, outcomes):
    p = np.clip(np.asarray(probs, dtype=float), 1e-6, 1 - 1e-6)
    y = np.asarray(outcomes, dtype=float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def run_staking(bets: list[dict], start_bankroll: float = START_BANKROLL, mode: str = "flat",
                kelly_frac: float = 0.25, max_pct: float = 0.02, bets_per_year: int = 365):
    if not bets:
        return {
            "n_bets": 0, "hit_rate": 0.0, "avg_odds": 0.0, "avg_ev": 0.0,
            "roi": 0.0, "profit": 0.0, "final_bankroll": start_bankroll,
            "max_dd_usd": 0.0, "max_dd_pct": 0.0, "calmar": 0.0, "sharpe": 0.0,
            "curve": [],
        }

    bank = start_bankroll
    peak = start_bankroll
    max_dd_usd = 0.0
    max_dd_pct = 0.0
    returns_pct = []
    wins = 0
    total_staked = 0.0
    curve = [{"i": 0, "date": bets[0]["date"], "bankroll": round(bank, 2), "dd_pct": 0.0}]

    for idx, b in enumerate(bets, 1):
        p = b["model_p"]
        odds = b["odds"]
        if mode == "flat":
            stake = min(FLAT_STAKE, bank)
        else:
            b_net = odds - 1.0
            full_k = (b_net * p - (1.0 - p)) / b_net
            frac = max(0.0, full_k * kelly_frac)
            frac = min(frac, max_pct)
            stake = bank * frac
            if stake < 5.0:
                stake = 0.0

        if stake <= 0:
            continue

        pnl = stake * (odds - 1.0) if b["won"] == 1 else -stake
        total_staked += stake
        if b["won"] == 1:
            wins += 1
        ret = pnl / max(bank, 1.0)
        returns_pct.append(ret)
        bank += pnl
        if bank > peak:
            peak = bank
        dd_usd = peak - bank
        dd_pct = (dd_usd / peak) * 100.0 if peak > 0 else 0.0
        if dd_usd > max_dd_usd:
            max_dd_usd = dd_usd
        if dd_pct > max_dd_pct:
            max_dd_pct = dd_pct
        curve.append({
            "i": idx,
            "date": b["date"],
            "bankroll": round(bank, 2),
            "dd_pct": round(dd_pct, 2),
        })

    n = len(returns_pct)
    profit = bank - start_bankroll
    roi = (profit / total_staked * 100.0) if total_staked > 0 else 0.0
    total_ret_pct = (profit / start_bankroll) * 100.0

    # Date span for annualized Calmar
    d0 = pd.to_datetime(bets[0]["date"])
    d1 = pd.to_datetime(bets[-1]["date"])
    span_days = max((d1 - d0).days, 30)
    years = span_days / 365.25
    ann_ret_pct = total_ret_pct / years
    calmar = (ann_ret_pct / max_dd_pct) if max_dd_pct > 0.1 else 0.0

    arr = np.asarray(returns_pct, dtype=float)
    std = arr.std(ddof=1) if n > 1 else 0.0
    sharpe = (arr.mean() / std) * math.sqrt(min(n / years, bets_per_year * 3)) if std > 1e-12 else 0.0

    # Downsample curve to max ~120 points for fast dashboard rendering
    if len(curve) > 120:
        step = len(curve) / 119.0
        sampled = [curve[int(round(i * step))] for i in range(119)] + [curve[-1]]
        curve = sampled

    return {
        "n_bets": n,
        "hit_rate": round((wins / n) * 100.0, 2) if n else 0.0,
        "avg_odds": round(float(np.mean([b["odds"] for b in bets])), 3),
        "avg_ev": round(float(np.mean([b["ev"] for b in bets])) * 100.0, 2),
        "roi": round(roi, 2),
        "profit": round(profit, 2),
        "final_bankroll": round(bank, 2),
        "total_staked": round(total_staked, 2),
        "max_dd_usd": round(max_dd_usd, 2),
        "max_dd_pct": round(max_dd_pct, 2),
        "ann_ret_pct": round(ann_ret_pct, 2),
        "calmar": round(calmar, 2),
        "sharpe": round(sharpe, 2),
        "span_days": span_days,
        "curve": curve,
    }


def backtest_football(target: str = "TotalFouls", label: str = "Futebol — Faltas (O/U)",
                      vig: float = 0.064, min_games_warmup: int = 8):
    df = pd.read_csv(DATA_DIR / "football_matches.csv")
    df["Date_dt"] = pd.to_datetime(df["Date_dt"])
    df = df.sort_values("Date_dt").reset_index(drop=True)

    # Track strictly past stats per league, team (home/away), and referee
    league_vals = defaultdict(list)
    team_home_for = defaultdict(list)
    team_away_for = defaultdict(list)
    team_home_ag = defaultdict(list)
    team_away_ag = defaultdict(list)
    team_all_tot = defaultdict(list)
    ref_vals = defaultdict(list)

    h_col = "HF" if target == "TotalFouls" else "HY"
    a_col = "AF" if target == "TotalFouls" else "AY"
    if target == "TotalCards":
        df["HY_eff"] = df["HY"] + df["HR"]
        df["AY_eff"] = df["AY"] + df["AR"]
        h_col, a_col = "HY_eff", "AY_eff"

    records = []
    # Process chronologically by matchday date to guarantee zero same-day leakage
    for gdate, day_df in df.groupby("Date_dt", sort=True):
        day_preds = []
        for row in day_df.itertuples(index=False):
            lg = row.League
            home = f"{lg}:{row.HomeTeam}"
            away = f"{lg}:{row.AwayTeam}"
            ref = f"{lg}:{row.Referee}" if pd.notna(row.Referee) and str(row.Referee) != "Unknown" else None

            lg_hist = league_vals[lg]
            if len(lg_hist) >= 60 and len(team_all_tot[home]) >= min_games_warmup and len(team_all_tot[away]) >= min_games_warmup:
                lg_mu = float(np.mean(lg_hist[-200:]))
                alpha = estimate_alpha(lg_hist[-250:])

                # Naive "market" benchmark: simple blend of both teams' last-10 total average
                h_recent = team_all_tot[home][-10:]
                a_recent = team_all_tot[away][-10:]
                mkt_mu = 0.5 * (float(np.mean(h_recent)) + float(np.mean(a_recent)))
                # Market rounds to nearest half-integer line (.5)
                line = math.floor(mkt_mu) + 0.5
                mkt_p_over_fair = nb_over_prob(mkt_mu, alpha, line)
                odds_over = dec_odds_from_prob(mkt_p_over_fair, vig)
                odds_under = dec_odds_from_prob(1.0 - mkt_p_over_fair, vig)

                # Richer model: Empirical Bayes shrinkage + split home/away attack/defense + referee factor
                k_team = 10.0
                k_ref = 12.0
                h_for_list = team_home_for[home][-15:]
                a_for_list = team_away_for[away][-15:]
                h_ag_list = team_home_ag[home][-15:]
                a_ag_list = team_away_ag[away][-15:]

                half_lg = lg_mu / 2.0
                h_att = (sum(h_for_list) + k_team * half_lg) / (len(h_for_list) + k_team)
                a_def = (sum(a_ag_list) + k_team * half_lg) / (len(a_ag_list) + k_team)
                a_att = (sum(a_for_list) + k_team * half_lg) / (len(a_for_list) + k_team)
                h_def = (sum(h_ag_list) + k_team * half_lg) / (len(h_ag_list) + k_team)

                model_mu = (h_att * a_def / half_lg) + (a_att * h_def / half_lg)

                # Referee adjustment (when available, especially Premier League)
                if ref and len(ref_vals[ref]) >= 5:
                    r_hist = ref_vals[ref][-25:]
                    r_shrunk = (sum(r_hist) + k_ref * lg_mu) / (len(r_hist) + k_ref)
                    ref_mult = np.clip(r_shrunk / lg_mu, 0.78, 1.25)
                    model_mu *= ref_mult

                # Mild recency damping toward league mean to curb overfitting
                model_mu = 0.85 * model_mu + 0.15 * lg_mu
                model_p_over = nb_over_prob(model_mu, alpha, line)

                actual = float(getattr(row, target))
                over_won = 1 if actual > line else 0

                day_preds.append({
                    "date": gdate.strftime("%Y-%m-%d"),
                    "match": f"{row.HomeTeam} vs {row.AwayTeam}",
                    "league": row.LeagueName,
                    "referee": str(row.Referee),
                    "line": line,
                    "actual": actual,
                    "over_won": over_won,
                    "mkt_mu": mkt_mu,
                    "model_mu": model_mu,
                    "mkt_p_over": mkt_p_over_fair,
                    "model_p_over": model_p_over,
                    "odds_over": odds_over,
                    "odds_under": odds_under,
                    "ev_over": model_p_over * odds_over - 1.0,
                    "ev_under": (1.0 - model_p_over) * odds_under - 1.0,
                })

        # Update histories AFTER predicting the full matchday
        for row in day_df.itertuples(index=False):
            lg = row.League
            home = f"{lg}:{row.HomeTeam}"
            away = f"{lg}:{row.AwayTeam}"
            ref = f"{lg}:{row.Referee}" if pd.notna(row.Referee) and str(row.Referee) != "Unknown" else None
            hv = float(getattr(row, h_col))
            av = float(getattr(row, a_col))
            tot = float(getattr(row, target))

            league_vals[lg].append(tot)
            team_home_for[home].append(hv)
            team_home_ag[home].append(av)
            team_away_for[away].append(av)
            team_away_ag[away].append(hv)
            team_all_tot[home].append(tot)
            team_all_tot[away].append(tot)
            if ref:
                ref_vals[ref].append(tot)

        records.extend(day_preds)

    return _summarize_market(label, "football", target, vig, records, bets_per_year=600)


def backtest_nba_player_rebounds(vig: float = 0.047, min_games_warmup: int = 8):
    df = pd.read_csv(DATA_DIR / "nba_player_rebounds.csv")
    df["date_dt"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date_dt", "event_id", "player_id"]).reset_index(drop=True)

    # Track strictly past player & opponent stats
    player_rebs = defaultdict(list)
    player_mins = defaultdict(list)
    player_rpm = defaultdict(list)  # rebounds per minute
    opp_allowed = defaultdict(list)  # avg rebounds allowed per team-game
    global_rebs = []

    # Precompute team rebounds allowed per game
    team_game_reb = df.groupby(["date_dt", "event_id", "opponent"])["rebounds"].sum().reset_index()
    team_game_reb = team_game_reb.sort_values("date_dt")
    opp_game_idx = {}
    for gdate, grp in team_game_reb.groupby("date_dt", sort=True):
        opp_game_idx[gdate] = grp

    records = []
    for gdate, day_df in df.groupby("date_dt", sort=True):
        # Compute league avg alpha for player rebounds (moderate overdispersion)
        alpha = estimate_alpha(global_rebs[-3000:]) if len(global_rebs) >= 200 else 0.04
        lg_opp_avg = float(np.mean([x for lst in opp_allowed.values() for x in lst[-30:]])) if opp_allowed else 44.0

        day_preds = []
        for row in day_df.itertuples(index=False):
            pid = row.player_id
            # Only evaluate rotation players (~24+ min average) to mirror real sportsbook prop listings
            if len(player_rebs[pid]) < min_games_warmup:
                continue
            avg_min_recent = float(np.mean(player_mins[pid][-10:]))
            if avg_min_recent < 24.0:
                continue
            reb_hist = player_rebs[pid][-10:]
            mkt_mu = float(np.mean(reb_hist))
            if mkt_mu < 3.5:
                continue

            line = math.floor(mkt_mu) + 0.5
            mkt_p_over_fair = nb_over_prob(mkt_mu, alpha, line)
            odds_over = dec_odds_from_prob(mkt_p_over_fair, vig)
            odds_under = dec_odds_from_prob(1.0 - mkt_p_over_fair, vig)

            # Richer model: minutes-weighted rebound rate (EMA-ish blend) * opponent rebound factor + home/starter
            min_hist_all = player_mins[pid][-18:]
            reb_hist_all = player_rebs[pid][-18:]
            tot_m = sum(min_hist_all)
            season_rpm = sum(reb_hist_all) / tot_m if tot_m > 0 else mkt_mu / avg_min_recent
            recent_rpm = sum(player_rebs[pid][-6:]) / max(sum(player_mins[pid][-6:]), 1.0)
            proj_rpm = 0.65 * season_rpm + 0.35 * recent_rpm
            proj_min = 0.6 * float(np.mean(player_mins[pid][-15:])) + 0.4 * avg_min_recent
            if row.starter == 1:
                proj_min *= 1.02

            # Opponent rebound allowance multiplier with shrinkage
            opp_hist = opp_allowed[row.opponent][-20:]
            k_opp = 12.0
            opp_shrunk = (sum(opp_hist) + k_opp * lg_opp_avg) / (len(opp_hist) + k_opp)
            opp_mult = float(np.clip(opp_shrunk / max(lg_opp_avg, 1.0), 0.90, 1.12))

            home_mult = 1.015 if row.is_home == 1 else 0.985
            model_mu = proj_rpm * proj_min * opp_mult * home_mult

            model_p_over = nb_over_prob(model_mu, alpha, line)
            actual = float(row.rebounds)
            over_won = 1 if actual > line else 0

            day_preds.append({
                "date": gdate.strftime("%Y-%m-%d"),
                "match": f"{row.player_name} ({row.team} vs {row.opponent})",
                "league": "NBA",
                "referee": "",
                "line": line,
                "actual": actual,
                "over_won": over_won,
                "mkt_mu": mkt_mu,
                "model_mu": model_mu,
                "mkt_p_over": mkt_p_over_fair,
                "model_p_over": model_p_over,
                "odds_over": odds_over,
                "odds_under": odds_under,
                "ev_over": model_p_over * odds_over - 1.0,
                "ev_under": (1.0 - model_p_over) * odds_under - 1.0,
            })

        # Update histories AFTER the entire game date
        for row in day_df.itertuples(index=False):
            player_rebs[row.player_id].append(float(row.rebounds))
            player_mins[row.player_id].append(float(row.minutes))
            if row.minutes > 0:
                player_rpm[row.player_id].append(float(row.rebounds) / float(row.minutes))
            global_rebs.append(float(row.rebounds))

        if gdate in opp_game_idx:
            for r in opp_game_idx[gdate].itertuples(index=False):
                opp_allowed[r.opponent].append(float(r.rebounds))

        records.extend(day_preds)

    # Cap to avoid ultra-noisy tiny-sample players; already filtered >=24 min & >=3.5 reb
    return _summarize_market("NBA — Rebotes (Player O/U)", "nba", "PlayerRebounds", vig, records, bets_per_year=1200)


def backtest_nba_team_rebounds(vig: float = 0.047, min_games_warmup: int = 8):
    df = pd.read_csv(DATA_DIR / "nba_game_rebounds.csv")
    df["date_dt"] = pd.to_datetime(df["date"])
    df = df.dropna(subset=["home_reb", "away_reb", "total_reb"]).sort_values("date_dt").reset_index(drop=True)

    all_totals = []
    team_for = defaultdict(list)
    team_ag = defaultdict(list)
    team_tot = defaultdict(list)
    records = []

    for gdate, day_df in df.groupby("date_dt", sort=True):
        day_preds = []
        for row in day_df.itertuples(index=False):
            h, a = row.home_team, row.away_team
            if len(all_totals) >= 40 and len(team_tot[h]) >= min_games_warmup and len(team_tot[a]) >= min_games_warmup:
                lg_mu = float(np.mean(all_totals[-200:]))
                alpha = estimate_alpha(all_totals[-250:])

                mkt_mu = 0.5 * (float(np.mean(team_tot[h][-10:])) + float(np.mean(team_tot[a][-10:])))
                line = math.floor(mkt_mu) + 0.5
                mkt_p_over_fair = nb_over_prob(mkt_mu, alpha, line)
                odds_over = dec_odds_from_prob(mkt_p_over_fair, vig)
                odds_under = dec_odds_from_prob(1.0 - mkt_p_over_fair, vig)

                k = 10.0
                half_lg = lg_mu / 2.0
                hf = (sum(team_for[h][-15:]) + k * half_lg) / (len(team_for[h][-15:]) + k)
                aa = (sum(team_ag[a][-15:]) + k * half_lg) / (len(team_ag[a][-15:]) + k)
                af = (sum(team_for[a][-15:]) + k * half_lg) / (len(team_for[a][-15:]) + k)
                ha = (sum(team_ag[h][-15:]) + k * half_lg) / (len(team_ag[h][-15:]) + k)
                model_mu = 0.85 * ((hf * aa / half_lg) + (af * ha / half_lg)) + 0.15 * lg_mu
                model_p_over = nb_over_prob(model_mu, alpha, line)

                actual = float(row.total_reb)
                over_won = 1 if actual > line else 0
                day_preds.append({
                    "date": gdate.strftime("%Y-%m-%d"),
                    "match": f"{h} vs {a}",
                    "league": "NBA",
                    "referee": "",
                    "line": line,
                    "actual": actual,
                    "over_won": over_won,
                    "mkt_mu": mkt_mu,
                    "model_mu": model_mu,
                    "mkt_p_over": mkt_p_over_fair,
                    "model_p_over": model_p_over,
                    "odds_over": odds_over,
                    "odds_under": odds_under,
                    "ev_over": model_p_over * odds_over - 1.0,
                    "ev_under": (1.0 - model_p_over) * odds_under - 1.0,
                })

        for row in day_df.itertuples(index=False):
            h, a = row.home_team, row.away_team
            hr, ar, tot = float(row.home_reb), float(row.away_reb), float(row.total_reb)
            all_totals.append(tot)
            team_for[h].append(hr)
            team_ag[h].append(ar)
            team_for[a].append(ar)
            team_ag[a].append(hr)
            team_tot[h].append(tot)
            team_tot[a].append(tot)

        records.extend(day_preds)

    return _summarize_market("NBA — Rebotes Totais (Jogo O/U)", "nba", "TeamTotalRebounds", vig, records, bets_per_year=600)


def _select_bets(records, ev_threshold: float, max_bets_per_day: int = 8):
    by_day = defaultdict(list)
    for r in records:
        if r["ev_over"] >= r["ev_under"] and r["ev_over"] >= ev_threshold:
            by_day[r["date"]].append({
                "date": r["date"],
                "match": r["match"],
                "pick": f"Over {r['line']}",
                "odds": r["odds_over"],
                "model_p": r["model_p_over"],
                "ev": r["ev_over"],
                "won": r["over_won"],
                "actual": r["actual"],
            })
        elif r["ev_under"] >= ev_threshold:
            by_day[r["date"]].append({
                "date": r["date"],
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
        day_list = sorted(by_day[d], key=lambda x: x["ev"], reverse=True)[:max_bets_per_day]
        selected.extend(day_list)
    return selected


def _summarize_market(label, sport, target, vig, records, bets_per_year):
    mkt_ps = [r["mkt_p_over"] for r in records]
    mod_ps = [r["model_p_over"] for r in records]
    ys = [r["over_won"] for r in records]
    mae_mkt = float(np.mean([abs(r["actual"] - r["mkt_mu"]) for r in records]))
    mae_mod = float(np.mean([abs(r["actual"] - r["model_mu"]) for r in records]))
    mean_actual = float(np.mean([r["actual"] for r in records]))
    std_actual = float(np.std([r["actual"] for r in records], ddof=1))
    cv = std_actual / mean_actual if mean_actual > 0 else 0.0

    # Calibration bins (5 bins)
    bins = np.linspace(0.15, 0.85, 8)
    cal = []
    for i in range(len(bins) - 1):
        lo, hi = bins[i], bins[i + 1]
        sub = [r for r in records if lo <= r["model_p_over"] < hi]
        if len(sub) >= 15:
            cal.append({
                "bin": f"{int(lo*100)}–{int(hi*100)}%",
                "pred": round(float(np.mean([r["model_p_over"] for r in sub])) * 100.0, 1),
                "actual": round(float(np.mean([r["over_won"] for r in sub])) * 100.0, 1),
                "n": len(sub),
            })

    # EV threshold sweep (with 1/4 Kelly and Flat $100)
    sweep = {}
    for th in [0.0, 0.02, 0.03, 0.04, 0.06, 0.08]:
        bets = _select_bets(records, ev_threshold=th, max_bets_per_day=8)
        key = f"{int(th*100)}%"
        sweep[key] = {
            "flat": run_staking(bets, mode="flat", bets_per_year=bets_per_year),
            "kelly_q": run_staking(bets, mode="kelly", kelly_frac=0.25, max_pct=0.02, bets_per_year=bets_per_year),
        }

    # Recent sample picks for table preview
    bets_3 = _select_bets(records, ev_threshold=0.03, max_bets_per_day=8)
    recent_picks = bets_3[-12:][::-1]

    return {
        "label": label,
        "sport": sport,
        "target": target,
        "vig_pct": round(vig * 100.0, 1),
        "n_evaluated": len(records),
        "date_min": records[0]["date"],
        "date_max": records[-1]["date"],
        "mean_actual": round(mean_actual, 2),
        "std_actual": round(std_actual, 2),
        "cv": round(cv, 3),  # coefficient of variation (lower = smoother market)
        "brier_model": round(brier(mod_ps, ys), 4),
        "brier_baseline": round(brier(mkt_ps, ys), 4),
        "logloss_model": round(log_loss(mod_ps, ys), 4),
        "logloss_baseline": round(log_loss(mkt_ps, ys), 4),
        "mae_model": round(mae_mod, 3),
        "mae_baseline": round(mae_mkt, 3),
        "calibration": cal,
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
            for p in recent_picks
        ],
    }


def main():
    results = {
        "start_bankroll": START_BANKROLL,
        "flat_stake": FLAT_STAKE,
        "markets": [
            backtest_football("TotalFouls", "Futebol — Faltas (O/U)", vig=0.064),
            backtest_football("TotalCards", "Futebol — Cartões (O/U)", vig=0.075),
            backtest_nba_player_rebounds(vig=0.047),
            backtest_nba_team_rebounds(vig=0.047),
        ],
    }
    out = OUT_DIR / "backtest_results.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Saved backtest results to {out}\n")

    print(f"{'Mercado':<32} {'N':>6} {'CV':>6} {'Brier(M/B)':>14} {'MAE(M/B)':>12} {'EV>=3% ROI':>11} {'MaxDD%':>8} {'Calmar':>8}")
    print("-" * 105)
    for m in results["markets"]:
        k3 = m["sweep"]["3%"]["kelly_q"]
        print(
            f"{m['label']:<32} {m['n_evaluated']:>6} {m['cv']:>6.3f} "
            f"{m['brier_model']:.4f}/{m['brier_baseline']:.4f} "
            f"{m['mae_model']:.2f}/{m['mae_baseline']:.2f} "
            f"{k3['roi']:>10.2f}% {k3['max_dd_pct']:>7.2f}% {k3['calmar']:>8.2f}"
        )


if __name__ == "__main__":
    main()
