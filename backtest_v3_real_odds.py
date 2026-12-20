"""Sports EV Lab v3 — REAL Closing Odds Backtest (Football 1X2 & O/U 2.5 + NHL).

Gold-standard test: evaluates out-of-sample Poisson + Shot-Quality (SOT) model
directly against REAL Pinnacle / Market Average closing odds from football-data.co.uk,
AND simulates Polymarket execution (1c spread + exact sports taker fee vs maker 0%).
"""

from collections import defaultdict
from pathlib import Path
import json
import math
import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm, poisson

warnings.filterwarnings("ignore")

DATA_DIR = Path(__file__).parent / "data"
OUT_DIR = Path(__file__).parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

START_BANKROLL = 100.0  # Aligned with user's $100 starting bankroll
SPORTS_TAKER_COEFF = 0.05


def brier(probs, y):
    return float(np.mean((np.asarray(probs) - np.asarray(y)) ** 2))


def log_loss(probs, y):
    p = np.clip(np.asarray(probs), 1e-6, 1 - 1e-6)
    y = np.asarray(y)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def devig_2way(o1: float, o2: float):
    if not (o1 > 1.01 and o2 > 1.01):
        return None
    p1, p2 = 1.0 / o1, 1.0 / o2
    s = p1 + p2
    return p1 / s, p2 / s


def devig_3way(oh: float, od: float, oa: float):
    if not (oh > 1.01 and od > 1.01 and oa > 1.01):
        return None
    ph, pd_, pa = 1.0 / oh, 1.0 / od, 1.0 / oa
    s = ph + pd_ + pa
    return ph / s, pd_ / s, pa / s


def poly_taker_eff_odd(fair_p: float, half_spread: float = 0.005) -> float:
    ask = float(np.clip(fair_p + half_spread, 0.05, 0.95))
    # For 1 share: cost = ask + fee; payout = 1
    fee = SPORTS_TAKER_COEFF * ask * (1.0 - ask)
    return float(1.0 / (ask + fee))


def poly_maker_eff_odd(fair_p: float, improve: float = 0.0) -> float:
    bid = float(np.clip(fair_p - improve, 0.05, 0.95))
    return float(1.0 / bid)


def roi_sig(unit_rets):
    arr = np.asarray(unit_rets, dtype=float)
    n = len(arr)
    if n < 15:
        return {"t_stat": 0.0, "p_value": 1.0, "ci_lo": 0.0, "ci_hi": 0.0, "significant": False}
    mu = float(arr.mean())
    se = float(arr.std(ddof=1) / math.sqrt(n))
    t = mu / se if se > 1e-12 else 0.0
    p = float(1.0 - norm.cdf(t))
    return {
        "t_stat": round(t, 2),
        "p_value": round(p, 4),
        "ci_lo": round((mu - 1.96 * se) * 100.0, 2),
        "ci_hi": round((mu + 1.96 * se) * 100.0, 2),
        "significant": bool(p < 0.05 and mu > 0),
    }


def simulate(bets, start_bank=START_BANKROLL, kelly_frac=0.22, max_bet_pct=0.02, max_daily_pct=0.07):
    if not bets:
        return {"n_bets": 0, "hit_rate": 0.0, "roi": 0.0, "profit": 0.0, "final_bankroll": start_bank, "max_dd_pct": 0.0, "calmar": 0.0, "sharpe": 0.0, "t_stat": 0.0, "p_value": 1.0, "ci_lo": 0.0, "ci_hi": 0.0, "significant": False, "curve": []}
    by_day = defaultdict(list)
    for b in bets:
        by_day[b["date"]].append(b)

    bank = start_bank
    peak = start_bank
    max_dd_pct = 0.0
    total_staked = 0.0
    wins = 0
    n_bets = 0
    unit_rets = []
    daily_rets = []
    curve = [[0, round(bank, 2), 0.0]]

    for d in sorted(by_day.keys()):
        raw = []
        for b in sorted(by_day[d], key=lambda x: x["ev"], reverse=True):
            bn = b["odds"] - 1.0
            if bn <= 0:
                continue
            fk = (bn * b["model_p"] - (1.0 - b["model_p"])) / bn
            f = min(max(0.0, fk * kelly_frac), max_bet_pct)
            if f > 0:
                raw.append((b, f))
        if not raw:
            continue
        sf = sum(f for _, f in raw)
        scale = min(1.0, max_daily_pct / sf) if sf > 0 else 1.0
        day_start = bank
        for b, f in raw:
            stake = bank * f * scale
            if stake < 0.10:
                continue
            pnl = stake * (b["odds"] - 1.0) if b["won"] == 1 else -stake
            unit_rets.append((b["odds"] - 1.0) if b["won"] == 1 else -1.0)
            total_staked += stake
            n_bets += 1
            wins += int(b["won"] == 1)
            bank += pnl
            if bank > peak:
                peak = bank
            dd = ((peak - bank) / peak) * 100.0 if peak > 0 else 0.0
            if dd > max_dd_pct:
                max_dd_pct = dd
        if day_start > 0:
            daily_rets.append((bank - day_start) / day_start)
        curve.append([n_bets, round(bank, 2), round(max_dd_pct, 1)])

    profit = bank - start_bank
    roi = (profit / total_staked * 100.0) if total_staked > 0 else 0.0
    d0 = pd.to_datetime(bets[0]["date"])
    d1 = pd.to_datetime(bets[-1]["date"])
    years = max((d1 - d0).days, 30) / 365.25
    ann_ret = (profit / start_bank * 100.0) / years
    calmar = ann_ret / max_dd_pct if max_dd_pct > 0.1 else 0.0
    dr = np.asarray(daily_rets, dtype=float)
    sharpe = (dr.mean() / dr.std(ddof=1)) * math.sqrt(min(len(dr) / years, 260)) if len(dr) > 2 and dr.std(ddof=1) > 1e-12 else 0.0
    if len(curve) > 25:
        step = (len(curve) - 1) / 24.0
        curve = [curve[int(round(i * step))] for i in range(24)] + [curve[-1]]
    return {
        "n_bets": n_bets,
        "hit_rate": round(wins / n_bets * 100.0, 2) if n_bets else 0.0,
        "roi": round(roi, 2),
        "profit": round(profit, 2),
        "final_bankroll": round(bank, 2),
        "max_dd_pct": round(max_dd_pct, 2),
        "calmar": round(calmar, 2),
        "sharpe": round(sharpe, 2),
        "curve": curve,
        **roi_sig(unit_rets),
    }


def backtest_football_real_odds():
    df = pd.read_csv(DATA_DIR / "football_odds_full.csv")
    df = df.rename(columns={
        "PC>2.5": "PC_O25", "PC<2.5": "PC_U25",
        "Avg>2.5": "Avg_O25", "Avg<2.5": "Avg_U25",
        "P>2.5": "P_O25", "P<2.5": "P_U25",
        "B365>2.5": "B365_O25", "B365<2.5": "B365_U25",
    })
    df["Date_dt"] = pd.to_datetime(df["Date_dt"])
    df = df.sort_values("Date_dt").reset_index(drop=True)

    # Track strictly past goal & SOT-weighted attack/defense per league and team
    lg_hg, lg_ag = defaultdict(list), defaultdict(list)
    t_gf, t_ga = defaultdict(list), defaultdict(list)
    t_sotf, t_sota = defaultdict(list), defaultdict(list)

    ou_records = []
    ml_records = []

    for gdate, day_df in df.groupby("Date_dt", sort=True):
        for row in day_df.itertuples(index=False):
            lg = row.League
            h = f"{lg}:{row.HomeTeam}"
            a = f"{lg}:{row.AwayTeam}"
            if len(lg_hg[lg]) >= 120 and len(t_gf[h]) >= 12 and len(t_gf[a]) >= 12:
                mu_h_lg = float(np.mean(lg_hg[lg][-300:]))
                mu_a_lg = float(np.mean(lg_ag[lg][-300:]))
                mu_avg = 0.5 * (mu_h_lg + mu_a_lg)

                # Blend actual goals (55%) + SOT-proxy xG (45%) with Empirical Bayes shrinkage
                def team_rate(g_lst, s_lst, k=10.0, prior=mu_avg):
                    g_val = (sum(g_lst[-20:]) + k * prior) / (len(g_lst[-20:]) + k)
                    if len(s_lst) >= 12:
                        # Typical conversion ~0.30 goals per shot on target
                        s_val = (sum(s_lst[-20:]) * 0.30 + k * prior) / (len(s_lst[-20:]) + k)
                        return 0.55 * g_val + 0.45 * s_val
                    return g_val

                h_att = team_rate(t_gf[h], t_sotf[h])
                h_def = team_rate(t_ga[h], t_sota[h])
                a_att = team_rate(t_gf[a], t_sotf[a])
                a_def = team_rate(t_ga[a], t_sota[a])

                lam_h = float(np.clip(mu_h_lg * (h_att / mu_avg) * (a_def / mu_avg), 0.25, 4.5))
                lam_a = float(np.clip(mu_a_lg * (a_att / mu_avg) * (h_def / mu_avg), 0.20, 4.0))

                # Poisson matrix (0..8 goals) for exact 1X2 and O/U 2.5
                p_mat = np.outer([poisson.pmf(i, lam_h) for i in range(9)], [poisson.pmf(j, lam_a) for j in range(9)])
                p_hwin = float(np.tril(p_mat, -1).sum())
                p_draw = float(np.trace(p_mat))
                p_awin = float(np.triu(p_mat, 1).sum())
                p_over25 = 1.0 - float(poisson.cdf(2, lam_h + lam_a))
                p_under25 = 1.0 - p_over25

                # 1) REAL O/U 2.5 odds (prefer Pinnacle close PC_O25, fallback Avg_O25)
                o_over = getattr(row, "PC_O25", np.nan)
                o_under = getattr(row, "PC_U25", np.nan)
                if not (pd.notna(o_over) and pd.notna(o_under)):
                    o_over = getattr(row, "Avg_O25", np.nan)
                    o_under = getattr(row, "Avg_U25", np.nan)

                if pd.notna(o_over) and pd.notna(o_under) and o_over > 1.05 and o_under > 1.05:
                    dv = devig_2way(float(o_over), float(o_under))
                    if dv:
                        mkt_po, mkt_pu = dv
                        y_over = 1 if (row.FTHG + row.FTAG) > 2.5 else 0
                        # Blend model slightly with market (sharp-book Bayesian update) for testing pure edge vs overfit
                        ou_records.append({
                            "date": gdate.strftime("%Y-%m-%d"),
                            "league": row.LeagueName,
                            "match": f"{row.HomeTeam} vs {row.AwayTeam}",
                            "y_over": y_over,
                            "mod_p_over": p_over25,
                            "mkt_p_over": mkt_po,
                            "book_odd_over": float(o_over),
                            "book_odd_under": float(o_under),
                            "poly_taker_over": poly_taker_eff_odd(mkt_po, half_spread=0.005),
                            "poly_taker_under": poly_taker_eff_odd(mkt_pu, half_spread=0.005),
                            "poly_maker_over": poly_maker_eff_odd(mkt_po, improve=0.005),
                            "poly_maker_under": poly_maker_eff_odd(mkt_pu, improve=0.005),
                        })

                # 2) REAL 1X2 Home Win odds (prefer Pinnacle close PSCH, fallback AvgH)
                oh = getattr(row, "PSCH", np.nan) if hasattr(row, "PSCH") else np.nan
                od = getattr(row, "PSCD", np.nan) if hasattr(row, "PSCD") else np.nan
                oa = getattr(row, "PSCA", np.nan) if hasattr(row, "PSCA") else np.nan
                if not (pd.notna(oh) and pd.notna(od) and pd.notna(oa)):
                    oh = getattr(row, "AvgH", np.nan) if hasattr(row, "AvgH") else np.nan
                    od = getattr(row, "AvgD", np.nan) if hasattr(row, "AvgD") else np.nan
                    oa = getattr(row, "AvgA", np.nan) if hasattr(row, "AvgA") else np.nan

                if pd.notna(oh) and pd.notna(od) and pd.notna(oa):
                    dv3 = devig_3way(float(oh), float(od), float(oa))
                    if dv3:
                        mph, mpd, mpa = dv3
                        y_hw = 1 if row.FTHG > row.FTAG else 0
                        ml_records.append({
                            "date": gdate.strftime("%Y-%m-%d"),
                            "league": row.LeagueName,
                            "match": f"{row.HomeTeam} vs {row.AwayTeam}",
                            "y_hw": y_hw,
                            "mod_p_hw": p_hwin,
                            "mkt_p_hw": mph,
                            "book_odd_hw": float(oh),
                            "poly_taker_hw": poly_taker_eff_odd(mph, half_spread=0.005),
                            "poly_maker_hw": poly_maker_eff_odd(mph, improve=0.005),
                        })

        for row in day_df.itertuples(index=False):
            lg = row.League
            h = f"{lg}:{row.HomeTeam}"
            a = f"{lg}:{row.AwayTeam}"
            lg_hg[lg].append(float(row.FTHG))
            lg_ag[lg].append(float(row.FTAG))
            t_gf[h].append(float(row.FTHG))
            t_ga[h].append(float(row.FTAG))
            t_gf[a].append(float(row.FTAG))
            t_ga[a].append(float(row.FTHG))
            if hasattr(row, "HST") and pd.notna(row.HST) and pd.notna(row.AST):
                t_sotf[h].append(float(row.HST))
                t_sota[h].append(float(row.AST))
                t_sotf[a].append(float(row.AST))
                t_sota[a].append(float(row.HST))

    return ou_records, ml_records


def eval_ou_channel(ou_records, odd_over_key, odd_under_key, label, min_ev=0.02):
    bets = []
    for r in ou_records:
        po = r["mod_p_over"]
        pu = 1.0 - po
        oo = r[odd_over_key]
        ou = r[odd_under_key]
        evo = po * oo - 1.0
        evu = pu * ou - 1.0
        if evo >= evu and evo >= min_ev:
            bets.append({"date": r["date"], "match": r["match"], "odds": oo, "model_p": po, "ev": evo, "won": r["y_over"]})
        elif evu >= min_ev:
            bets.append({"date": r["date"], "match": r["match"], "odds": ou, "model_p": pu, "ev": evu, "won": 1 - r["y_over"]})
    return {"label": label, **simulate(bets)}


def backtest_nhl():
    df = pd.read_csv(DATA_DIR / "nhl_games.csv")
    df["date_dt"] = pd.to_datetime(df["date"])
    df = df.sort_values("date_dt").reset_index(drop=True)

    lg_tot = []
    t_gf, t_ga, t_tot = defaultdict(list), defaultdict(list), defaultdict(list)
    recs = []
    for gdate, day_df in df.groupby("date_dt", sort=True):
        for row in day_df.itertuples(index=False):
            if len(lg_tot) >= 80 and len(t_gf[row.home]) >= 8 and len(t_gf[row.away]) >= 8:
                mu_lg = float(np.mean(lg_tot[-300:]))
                half = mu_lg / 2.0
                k = 10.0
                ha = (sum(t_gf[row.home][-20:]) + k * half) / (len(t_gf[row.home][-20:]) + k)
                hd = (sum(t_ga[row.home][-20:]) + k * half) / (len(t_ga[row.home][-20:]) + k)
                aa = (sum(t_gf[row.away][-20:]) + k * half) / (len(t_gf[row.away][-20:]) + k)
                ad = (sum(t_ga[row.away][-20:]) + k * half) / (len(t_ga[row.away][-20:]) + k)
                mu_mod = float(np.clip(half * (ha / half) * (ad / half) + half * (aa / half) * (hd / half), 3.5, 9.0))
                mu_mkt = 0.5 * (float(np.mean(t_tot[row.home][-10:])) + float(np.mean(t_tot[row.away][-10:])))
                line = 5.5 if mu_mkt < 6.0 else 6.5
                p_mod = 1.0 - float(poisson.cdf(int(math.floor(line)), mu_mod))
                p_mkt = 1.0 - float(poisson.cdf(int(math.floor(line)), mu_mkt))
                y = 1 if row.total_goals > line else 0
                recs.append({"y": y, "p_mod": p_mod, "p_mkt": p_mkt, "date": gdate.strftime("%Y-%m-%d")})
        for row in day_df.itertuples(index=False):
            lg_tot.append(float(row.total_goals))
            t_gf[row.home].append(float(row.home_goals))
            t_ga[row.home].append(float(row.away_goals))
            t_gf[row.away].append(float(row.away_goals))
            t_ga[row.away].append(float(row.home_goals))
            t_tot[row.home].append(float(row.total_goals))
            t_tot[row.away].append(float(row.total_goals))

    return {
        "n_oos": len(recs),
        "brier_model": round(brier([r["p_mod"] for r in recs], [r["y"] for r in recs]), 4),
        "brier_baseline": round(brier([r["p_mkt"] for r in recs], [r["y"] for r in recs]), 4),
        "logloss_model": round(log_loss([r["p_mod"] for r in recs], [r["y"] for r in recs]), 4),
        "logloss_baseline": round(log_loss([r["p_mkt"] for r in recs], [r["y"] for r in recs]), 4),
    }


def main():
    print("=== Sports EV Lab v3 — REAL Closing Odds Test ===\n")
    ou_recs, ml_recs = backtest_football_real_odds()
    nhl = backtest_nhl()

    b_ou_mod = brier([r["mod_p_over"] for r in ou_recs], [r["y_over"] for r in ou_recs])
    b_ou_mkt = brier([r["mkt_p_over"] for r in ou_recs], [r["y_over"] for r in ou_recs])
    b_ml_mod = brier([r["mod_p_hw"] for r in ml_recs], [r["y_hw"] for r in ml_recs])
    b_ml_mkt = brier([r["mkt_p_hw"] for r in ml_recs], [r["y_hw"] for r in ml_recs])

    print(f"Football O/U 2.5 (N={len(ou_recs)}, REAL Pinnacle/Avg Close):")
    print(f"  Brier: Model {b_ou_mod:.4f} vs Market Close {b_ou_mkt:.4f} (gap: {b_ou_mod - b_ou_mkt:+.4f})")
    print(f"Football 1X2 Home Win (N={len(ml_recs)}, REAL Pinnacle/Avg Close):")
    print(f"  Brier: Model {b_ml_mod:.4f} vs Market Close {b_ml_mkt:.4f} (gap: {b_ml_mod - b_ml_mkt:+.4f})")
    print(f"NHL Totals O/U (N={nhl['n_oos']}, vs Rolling L10 baseline):")
    print(f"  Brier: Model {nhl['brier_model']:.4f} vs Baseline {nhl['brier_baseline']:.4f} (gap: {nhl['brier_model'] - nhl['brier_baseline']:+.4f})\n")

    channels = [
        eval_ou_channel(ou_recs, "book_odd_over", "book_odd_under", "O/U 2.5 vs Pinnacle/Avg Real (EV>=2%)", min_ev=0.02),
        eval_ou_channel(ou_recs, "poly_taker_over", "poly_taker_under", "O/U 2.5 Polymarket Taker (1¢ spr + fee)", min_ev=0.02),
        eval_ou_channel(ou_recs, "poly_maker_over", "poly_maker_under", "O/U 2.5 Polymarket Maker (0% fee, -0.5¢)", min_ev=0.02),
        eval_ou_channel(ou_recs, "poly_maker_over", "poly_maker_under", "O/U 2.5 Polymarket Maker (EV>=5%)", min_ev=0.05),
    ]

    print(f"{'Canal (Futebol O/U 2.5 vs Odds REAIS)':<43} {'N':>5} {'Hit%':>6} {'ROI%':>7} {'DD%':>7} {'Calmar':>7} {'p-val':>7}")
    print("-" * 90)
    for c in channels:
        print(f"{c['label']:<43} {c['n_bets']:>5} {c['hit_rate']:>5.1f}% {c['roi']:>+6.2f}% {c['max_dd_pct']:>6.2f}% {c['calmar']:>7.2f} {c['p_value']:>7.4f}")

    out = {
        "football_ou": {
            "n_matches": len(ou_recs),
            "brier_model": round(b_ou_mod, 4),
            "brier_market_close": round(b_ou_mkt, 4),
            "channels": channels,
        },
        "football_1x2": {
            "n_matches": len(ml_recs),
            "brier_model": round(b_ml_mod, 4),
            "brier_market_close": round(b_ml_mkt, 4),
        },
        "nhl_totals": nhl,
    }
    out_path = OUT_DIR / "backtest_v3_real_odds.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
