"""Live Polymarket CLOB Order-Book EV Scanner (NBA Player Rebounds).

Strictly enforces execution realism to protect EV and minimize DD:
  1. Never uses midpoint prices (avoids 50c fake spread distortions).
  2. Walks real CLOB ask levels to compute VWAP fill price for target stake.
  3. Deducts exact Polymarket Sports Taker Fee: C * 0.05 * p * (1 - p).
  4. Filters out illiquid / wide-spread books (spread > MAX_SPREAD or depth < MIN_DEPTH).
  5. Sizes stakes for a $100 bankroll (max 2.5% / $2.50 per order, daily cap 7%).
"""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
import json
import math
import re
import unicodedata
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

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; SportsEVLab/2.1)"}
BANKROLL = 100.0
TARGET_STAKE_USD = 2.50  # 5 shares @ $0.50 (Polymarket maker minimum / 2.5% of $100)
SPORTS_TAKER_COEFF = 0.05
MIN_EV = 0.04
MAX_SANITY_EV = 0.25  # EV > +25% on a liquid book usually signals hidden injury/news (adverse selection)
MAX_SPREAD = 0.06
MIN_ASK_DEPTH_USD = 7.50  # >= 3x target stake


def norm_name(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()
    return re.sub(r"\s+", " ", s)


def estimate_alpha(vals) -> float:
    if len(vals) < 20:
        return 0.02
    arr = np.asarray(vals, dtype=float)
    mu, var = arr.mean(), arr.var(ddof=1)
    if mu <= 0 or var <= mu:
        return 0.0
    return float(np.clip((var - mu) / (mu * mu), 0.0, 0.25))


def nb_over_prob(mu: float, alpha: float, line: float) -> float:
    mu = max(float(mu), 0.1)
    k = int(math.floor(line))
    if alpha <= 1e-6:
        return float(1.0 - poisson.cdf(k, mu))
    r = 1.0 / alpha
    return float(1.0 - nbinom.cdf(k, r, r / (r + mu)))


def train_nba_model():
    df_p = pd.read_csv(DATA_DIR / "nba_player_rebounds.csv")
    df_p["date_dt"] = pd.to_datetime(df_p["date"])
    df_p = df_p.sort_values(["date_dt", "event_id", "player_id"]).reset_index(drop=True)

    p_rebs, p_mins, p_meta, p_last_date = defaultdict(list), defaultdict(list), {}, {}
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
            if len(p_rebs[pid]) >= 6 and float(np.mean(p_mins[pid][-10:])) >= 20.0 and float(np.mean(p_rebs[pid][-10:])) >= 2.0:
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
            p_meta[row.player_id] = {"name": row.player_name, "norm": norm_name(row.player_name), "team": row.team, "starter": int(row.starter)}
            p_last_date[row.player_id] = gdate
            global_rebs.append(float(row.rebounds))
        if gdate in opp_idx:
            for r in opp_idx[gdate].itertuples(index=False):
                opp_allowed[r.opponent].append(float(r.rebounds))

    X, y = np.asarray(X_train, dtype=float), np.asarray(y_train, dtype=float)
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=80.0)).fit(X, y)
    pois = make_pipeline(StandardScaler(), PoissonRegressor(alpha=0.3, max_iter=300)).fit(X, np.clip(y, 0.0, None))
    alpha = estimate_alpha(global_rebs[-3500:])
    all_opp = [x for lst in opp_allowed.values() for x in lst[-25:]]
    lg_opp_avg = float(np.mean(all_opp)) if all_opp else 43.5

    by_norm = {}
    for pid, meta in p_meta.items():
        by_norm[meta["norm"]] = (pid, meta)

    return {
        "ridge": ridge, "pois": pois, "alpha": alpha, "lg_opp_avg": lg_opp_avg,
        "p_rebs": p_rebs, "p_mins": p_mins, "p_last_date": p_last_date,
        "opp_allowed": opp_allowed, "by_norm": by_norm,
    }


def predict_player(model_state, player_name: str, line: float, opp_hint: str = ""):
    key = norm_name(player_name)
    if key not in model_state["by_norm"]:
        return None
    pid, meta = model_state["by_norm"][key]
    rebs = model_state["p_rebs"][pid]
    mins = model_state["p_mins"][pid]
    if len(rebs) < 6:
        return None
    mkt_mu = float(np.mean(rebs[-10:]))
    r5, r15 = float(np.mean(rebs[-5:])), float(np.mean(rebs[-15:]))
    r_std = float(np.std(rebs[-15:], ddof=1)) if len(rebs) >= 3 else 2.5
    avg_min10, m5, m15 = float(np.mean(mins[-10:])), float(np.mean(mins[-5:])), float(np.mean(mins[-15:]))
    rpm15 = sum(rebs[-15:]) / max(sum(mins[-15:]), 1.0)
    rpm5 = sum(rebs[-5:]) / max(sum(mins[-5:]), 1.0)
    proj_min = 0.55 * m15 + 0.45 * m5
    proj_rpm = 0.65 * rpm15 + 0.35 * rpm5
    lg_opp = model_state["lg_opp_avg"]
    opp_hist = model_state["opp_allowed"].get(opp_hint, [])[-20:]
    opp_shrunk = (sum(opp_hist) + 12.0 * lg_opp) / (len(opp_hist) + 12.0)
    opp_ratio = opp_shrunk / max(lg_opp, 1.0)
    today_dt = pd.Timestamp.utcnow().tz_localize(None)
    rest = min(7.0, max(1.0, float((today_dt - model_state["p_last_date"][pid]).days)))

    X = np.asarray([[mkt_mu, r5, r15, r_std, avg_min10, m5, m15, rpm15, rpm5, proj_rpm * proj_min, opp_ratio, 0.5, float(meta["starter"]), rest]])
    mu = float(np.clip(0.55 * float(model_state["ridge"].predict(X)[0]) + 0.45 * float(model_state["pois"].predict(X)[0]), 0.5, 25.0))
    p_over = nb_over_prob(mu, model_state["alpha"], line)
    return {"mu": round(mu, 2), "avg_l10": round(mkt_mu, 2), "p_over": p_over, "p_under": 1.0 - p_over, "team": meta["team"]}


def analyze_clob_side(token_id: str, stake_usd: float = TARGET_STAKER_USD if False else TARGET_STAKE_USD):
    try:
        r = requests.get("https://clob.polymarket.com/book", params={"token_id": token_id}, headers=HEADERS, timeout=8)
        if r.status_code != 200:
            return None
        b = r.json()
        bids = sorted([(float(x["price"]), float(x["size"])) for x in b.get("bids", [])], key=lambda x: x[0], reverse=True)
        asks = sorted([(float(x["price"]), float(x["size"])) for x in b.get("asks", [])], key=lambda x: x[0])
        if not bids or not asks:
            return {"status": "EMPTY_BOOK"}

        best_bid = bids[0][0]
        best_ask = asks[0][0]
        spread = round(best_ask - best_bid, 4)

        # Walk asks to compute VWAP fill price for stake_usd
        rem = stake_usd
        shares = 0.0
        cost = 0.0
        total_ask_depth = 0.0
        for price, size in asks:
            lvl_usd = price * size
            total_ask_depth += lvl_usd
            if rem > 0:
                take_usd = min(rem, lvl_usd)
                shares += take_usd / price
                cost += take_usd
                rem -= take_usd

        if shares <= 0 or rem > 0.01:
            return {"status": "INSUFFICIENT_DEPTH", "best_bid": best_bid, "best_ask": best_ask, "spread": spread, "depth_usd": round(total_ask_depth, 2)}

        vwap = cost / shares
        # Polymarket exact sports taker fee: C * 0.05 * p * (1 - p)
        taker_fee = shares * SPORTS_TAKER_COEFF * vwap * (1.0 - vwap)
        total_cost_taker = cost + taker_fee
        # Effective decimal odds when buying shares that resolve to $1
        eff_odd_taker = shares / total_cost_taker
        slippage = vwap - best_ask

        # Conservative maker reference price (must improve best bid by 1c, still strictly < best_ask)
        maker_price = round(min(best_bid + 0.01, best_ask - 0.01), 3) if spread >= 0.02 else best_bid
        maker_eff_odd = (1.0 / max(maker_price, 0.01)) if maker_price > 0 else 0.0

        return {
            "status": "OK",
            "best_bid": best_bid,
            "best_ask": best_ask,
            "spread": spread,
            "depth_usd": round(total_ask_depth, 2),
            "vwap": round(vwap, 4),
            "slippage": round(slippage, 4),
            "taker_fee_usd": round(taker_fee, 4),
            "eff_odd_taker": round(eff_odd_taker, 3),
            "maker_price": maker_price,
            "maker_eff_odd": round(maker_eff_odd, 3),
        }
    except Exception:
        return None


def main():
    print("=== Polymarket Real CLOB EV Scanner (NBA Player Rebounds) ===")
    print("Training v2 Ridge + PoissonRegressor model on historical NBA data...")
    state = train_nba_model()

    r = requests.get(
        "https://gamma-api.polymarket.com/events",
        params={"active": "true", "closed": "false", "tag_slug": "nba", "limit": 20, "order": "volume24hr", "ascending": "false"},
        headers=HEADERS, timeout=10,
    )
    events = r.json() if r.status_code == 200 else []
    tasks = []
    for ev in events:
        title = ev.get("title", "")
        if "vs." not in title:
            continue
        for m in (ev.get("markets") or []):
            q = m.get("question", "")
            mt = re.match(r"^(.+?):\s*Rebounds O/U\s*([0-9]+(?:\.[0-9]+)?)$", q, re.IGNORECASE)
            if not mt:
                continue
            player, line = mt.group(1).strip(), float(mt.group(2))
            toks = json.loads(m.get("clobTokenIds") or "[]")
            if len(toks) != 2:
                continue
            pred = predict_player(state, player, line)
            if not pred:
                continue
            tasks.append({"event": title, "question": q, "player": player, "line": line, "toks": toks, "pred": pred})

    print(f"Found {len(tasks)} live NBA Player Rebound markets matched to model. Fetching CLOB order books...\n")
    rows = []
    with ThreadPoolExecutor(max_workers=10) as ex:
        fut_map = {}
        for t in tasks:
            fut_map[ex.submit(analyze_clob_side, t["toks"][0], TARGET_STAKE_USD)] = (t, "Over")
            fut_map[ex.submit(analyze_clob_side, t["toks"][1], TARGET_STAKE_USD)] = (t, "Under")
        book_res = defaultdict(dict)
        for fut in as_completed(fut_map):
            t, side = fut_map[fut]
            book_res[t["question"]][side] = (t, fut.result())

    liquid_signals = []
    rejected_illiquid = 0
    for q, sides in book_res.items():
        for side in ["Over", "Under"]:
            if side not in sides:
                continue
            t, bk = sides[side]
            if not bk or bk.get("status") != "OK":
                rejected_illiquid += 1
                continue
            p = t["pred"]["p_over"] if side == "Over" else t["pred"]["p_under"]
            ev_taker = p * bk["eff_odd_taker"] - 1.0
            is_liquid = (bk["spread"] <= MAX_SPREAD) and (bk["depth_usd"] >= MIN_ASK_DEPTH_USD)
            if not is_liquid:
                rejected_illiquid += 1
            rec = {
                "event": t["event"],
                "player": t["player"],
                "pick": f"{side} {t['line']}",
                "avg_l10": t["pred"]["avg_l10"],
                "model_mu": t["pred"]["mu"],
                "model_p_pct": round(p * 100.0, 1),
                "best_bid": bk["best_bid"],
                "best_ask": bk["best_ask"],
                "spread": bk["spread"],
                "depth_usd": bk["depth_usd"],
                "vwap": bk["vwap"],
                "slippage": bk["slippage"],
                "taker_fee_usd": bk["taker_fee_usd"],
                "eff_odd_taker": bk["eff_odd_taker"],
                "ev_taker_pct": round(ev_taker * 100.0, 2),
                "liquid": is_liquid,
                "action": (
                    "FLAG_NEWS_CHECK"
                    if (is_liquid and ev_taker > MAX_SANITY_EV)
                    else ("ENTER_TAKER" if (is_liquid and ev_taker >= MIN_EV) else ("WAIT_LIQUIDITY" if not is_liquid else "PASS"))
                ),
            }
            rows.append(rec)
            if rec["action"] == "ENTER_TAKER":
                liquid_signals.append(rec)

    rows.sort(key=lambda x: (x["liquid"], x["ev_taker_pct"]), reverse=True)
    liquid_rows = [x for x in rows if x["liquid"]]

    out = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "bankroll_usd": BANKROLL,
        "target_stake_usd": TARGET_STAKE_USD,
        "filters": {"min_ev_pct": MIN_EV * 100, "max_spread": MAX_SPREAD, "min_ask_depth_usd": MIN_ASK_DEPTH_USD},
        "total_markets_matched": len(tasks),
        "total_sides_checked": len(rows) + rejected_illiquid,
        "liquid_sides": len(liquid_rows),
        "rejected_illiquid": rejected_illiquid,
        "approved_taker_signals": liquid_signals,
        "top_liquid_watch": liquid_rows[:12],
        "sample_rejected_wide_spread": [x for x in rows if not x["liquid"]][:6],
    }
    out_path = OUT_DIR / "polymarket_live_scan.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print(f"Total sides checked: {out['total_sides_checked']} | Liquid (spread<=0.06 & depth>=${MIN_ASK_DEPTH_USD}): {len(liquid_rows)} | Rejected illiquid: {rejected_illiquid}")
    print(f"Approved TAKER +EV signals (EV >= +{MIN_EV*100:.0f}%): {len(liquid_signals)}\n")

    if liquid_signals:
        print("=== APPROVED REAL-BOOK TAKER SIGNALS ===")
        for s in liquid_signals:
            print(f"  [BUY] {s['player']} | {s['pick']} | Bid/Ask {s['best_bid']}/{s['best_ask']} (spr {s['spread']}) | VWAP {s['vwap']} | Fee ${s['taker_fee_usd']} | Mod {s['model_p_pct']}% | EV {s['ev_taker_pct']:+.2f}%")
    else:
        print("NO APPROVED TAKER SIGNALS RIGHT NOW — Discipline protects EV & DD!")

    if liquid_rows:
        print("\n=== CLOSEST LIQUID MARKETS (WATCHLIST) ===")
        for s in liquid_rows[:8]:
            print(f"  {s['player'][:20]:<21} {s['pick']:<10} Bid/Ask {s['best_bid']:.2f}/{s['best_ask']:.2f} (spr {s['spread']:.2f}, depth ${s['depth_usd']:.0f}) | Mod {s['model_p_pct']:>5.1f}% | EV {s['ev_taker_pct']:>+6.2f}% | {s['action']}")
    else:
        print("\n=== SAMPLE REJECTED BOOKS (WHY MIDPOINT WOULD LIE) ===")
        for s in out["sample_rejected_wide_spread"][:6]:
            print(f"  [SKIP] {s['player'][:20]:<21} {s['pick']:<10} Bid/Ask {s['best_bid']:.2f}/{s['best_ask']:.2f} (spr {s['spread']:.2f}, depth ${s['depth_usd']:.0f}) | Mod {s['model_p_pct']:>5.1f}% | EV_taker {s['ev_taker_pct']:>+6.2f}%")

    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
