"""Live Polymarket NBA Market-Inversion Cross-Market Scanner.

NBA mathematical analog to @nofadsec's Football Poisson-Inversion method:
  - Football uses 2-parameter Dixon-Coles Poisson (lambda_home, lambda_away).
  - NBA uses Normal margin & total distributions parameterized by:
        mu_margin (expected home - away points), sigma_margin (~11.8 pts)
        mu_total  (expected home + away points), sigma_total  (~18.5 pts)
  1. Fetches ALL active NBA game events on Polymarket right now.
  2. Reads REAL CLOB order books (bid, ask, spread, depth_2c) for Moneyline, Spreads & Totals.
  3. Fits (mu_margin, mu_total) from the most liquid anchor lines (spread <= 3c, depth >= $100).
  4. Flags any cross-market mispricing where EV_taker >= +2% OR EV_maker >= +3%.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
import json
import math
import re

import numpy as np
import requests
from scipy.optimize import minimize
from scipy.stats import norm

OUT_DIR = Path(__file__).parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; SportsEVLab/3.2)"}
SPORTS_TAKER_COEFF = 0.05
SIGMA_MARGIN_DEFAULT = 11.8
SIGMA_TOTAL_DEFAULT = 18.5


def fetch_book(token_id: str):
    try:
        r = requests.get("https://clob.polymarket.com/book", params={"token_id": token_id}, headers=HEADERS, timeout=7)
        if r.status_code != 200:
            return None
        b = r.json()
        bids = sorted([(float(x["price"]), float(x["size"])) for x in b.get("bids", [])], key=lambda x: x[0], reverse=True)
        asks = sorted([(float(x["price"]), float(x["size"])) for x in b.get("asks", [])], key=lambda x: x[0])
        if not bids or not asks:
            return None
        bb, ba = bids[0][0], asks[0][0]
        spread = round(ba - bb, 4)
        depth_2c = sum(p * s for p, s in asks if p <= ba + 0.02 + 1e-9)
        return {"bid": bb, "ask": ba, "mid": round(0.5 * (bb + ba), 4), "spread": spread, "depth_2c": round(depth_2c, 1)}
    except Exception:
        return None


def model_prob(kind: str, param: float, mu_margin: float, mu_total: float, sm: float = SIGMA_MARGIN_DEFAULT, st: float = SIGMA_TOTAL_DEFAULT) -> float:
    # token[0] is typically team1 (away) for NBA Moneyline ("Away vs. Home"), so be careful!
    if kind == "team0_ml":
        # P(away wins) = P(margin < 0) where margin = home - away
        return float(norm.cdf(0.0, loc=mu_margin, scale=sm))
    if kind == "home_spread":
        # P(home + param > away) = P(margin > -param)
        return float(1.0 - norm.cdf(-param, loc=mu_margin, scale=sm))
    if kind == "away_spread":
        # P(away + param > home) = P(margin < param)
        return float(norm.cdf(param, loc=mu_margin, scale=sm))
    if kind == "over":
        return float(1.0 - norm.cdf(param, loc=mu_total, scale=st))
    return 0.5


def parse_nba_market(question: str, team0: str, team1: str):
    ql = question.lower().strip()
    if any(k in ql for k in ["1h", "1q", "2h", "2q", "3q", "4q", "half", "quarter", "rebound", "assist", "point", "three", "block", "steal"]):
        return None
    # Moneyline: exact "Away vs. Home"
    if ql == f"{team0.lower()} vs. {team1.lower()}":
        return ("team0_ml", 0.0)
    # Full-game Total: "Away vs. Home: O/U 228.5"
    m_ou = re.search(r"vs\.?.+?:\s*o/u\s*([0-9]+(?:\.[0-9]+)?)$", ql)
    if m_ou:
        return ("over", float(m_ou.group(1)))
    # Full-game Spread: "Spread: Team (-4.5)"
    m_sp = re.search(r"spread:\s*(.+?)\s*\(([+-]?[0-9]+(?:\.[0-9]+)?)\)$", ql)
    if m_sp:
        tname, val = m_sp.group(1).strip(), float(m_sp.group(2))
        if team1.lower() in tname or tname in team1.lower():
            return ("home_spread", val)
        if team0.lower() in tname or tname in team0.lower():
            return ("away_spread", val)
    return None


def main():
    print("=== Polymarket Live NBA Market-Inversion Scanner ===\n")
    r = requests.get(
        "https://gamma-api.polymarket.com/events",
        params={"active": "true", "closed": "false", "tag_slug": "nba", "limit": 20, "order": "volume24hr", "ascending": "false"},
        headers=HEADERS, timeout=10,
    )
    events = r.json() if r.status_code == 200 and isinstance(r.json(), list) else []
    games = []
    for ev in events:
        title = ev.get("title", "")
        if " vs. " not in title:
            continue
        parts = title.split(" vs. ")
        if len(parts) != 2:
            continue
        t0, t1 = parts[0].strip(), parts[1].strip()
        mkts = []
        for m in (ev.get("markets") or []):
            parsed = parse_nba_market(m.get("question", ""), t0, t1)
            if not parsed:
                continue
            toks_raw = m.get("clobTokenIds")
            try:
                toks = json.loads(toks_raw) if isinstance(toks_raw, str) else toks_raw
            except Exception:
                continue
            if not toks:
                continue
            mkts.append({"question": m.get("question", ""), "kind": parsed[0], "param": parsed[1], "token": toks[0]})
        if len(mkts) >= 4:
            games.append({"title": title, "t0": t0, "t1": t1, "vol24": float(ev.get("volume24hr") or 0), "mkts": mkts})

    print(f"Found {len(games)} active NBA games with >=4 linked main/alt lines. Fetching CLOB order books...")
    all_toks = list({m["token"] for g in games for m in g["mkts"]})
    books = {}
    with ThreadPoolExecutor(max_workers=14) as ex:
        futs = {ex.submit(fetch_book, t): t for t in all_toks}
        for fut in as_completed(futs):
            v = fut.result()
            if v:
                books[futs[fut]] = v

    results = []
    opps = []
    for g in games:
        linked = [{**m, **books[m["token"]]} for m in g["mkts"] if m["token"] in books]
        anchors = [x for x in linked if x["spread"] <= 0.04 and x["depth_2c"] >= 100.0 and 0.08 <= x["mid"] <= 0.92]
        margin_anchors = [x for x in anchors if x["kind"] in ("team0_ml", "home_spread", "away_spread")]
        total_anchors = [x for x in anchors if x["kind"] == "over"]
        if len(margin_anchors) < 2 or len(total_anchors) < 1:
            continue

        # Fit (mu_margin, sigma_margin) and (mu_total) from liquid books
        def loss_m(params):
            mm, sm = params
            return sum(
                (math.log1p(a["depth_2c"]) / max(a["spread"], 0.01)) * (model_prob(a["kind"], a["param"], mm, 225.0, sm=sm) - a["mid"]) ** 2
                for a in margin_anchors
            )

        res_m = minimize(loss_m, x0=[0.0, 11.8], bounds=[(-25.0, 25.0), (8.0, 16.0)], method="L-BFGS-B")
        mu_margin, sigma_margin = float(res_m.x[0]), float(res_m.x[1])

        def loss_t(params):
            mt, st = params
            return sum(
                (math.log1p(a["depth_2c"]) / max(a["spread"], 0.01)) * (model_prob(a["kind"], a["param"], mu_margin, mt, st=st) - a["mid"]) ** 2
                for a in total_anchors
            )

        res_t = minimize(loss_t, x0=[225.0, 18.5], bounds=[(185.0, 265.0), (13.0, 24.0)], method="L-BFGS-B")
        mu_total, sigma_total = float(res_t.x[0]), float(res_t.x[1])

        sheet = []
        for x in linked:
            if x["spread"] > 0.06 or x["depth_2c"] < 25.0:
                continue
            fair_p = model_prob(x["kind"], x["param"], mu_margin, mu_total, sigma_margin, sigma_total)
            ask = x["ask"]
            fee = SPORTS_TAKER_COEFF * ask * (1.0 - ask)
            eff_odd_taker = 1.0 / max(ask + fee, 0.01)
            ev_t = fair_p * eff_odd_taker - 1.0

            maker_px = round(min(x["bid"] + 0.01, x["ask"] - 0.01), 3) if x["spread"] >= 0.02 else x["bid"]
            ev_m = (fair_p / max(maker_px, 0.01)) - 1.0

            row = {
                "game": g["title"],
                "question": x["question"],
                "bid": x["bid"],
                "ask": x["ask"],
                "spread": x["spread"],
                "depth_2c": x["depth_2c"],
                "fair_p_pct": round(fair_p * 100.0, 1),
                "mid_pct": round(x["mid"] * 100.0, 1),
                "gap_pp": round((fair_p - x["mid"]) * 100.0, 1),
                "ev_taker_pct": round(ev_t * 100.0, 2),
                "ev_maker_pct": round(ev_m * 100.0, 2),
            }
            sheet.append(row)
            if (ev_t >= 0.02 or ev_m >= 0.03) and abs(fair_p - x["mid"]) <= 0.15 and 0.15 <= x["bid"] <= 0.85:
                opps.append(row)

        results.append({
            "game": g["title"],
            "mu_margin_home": round(mu_margin, 2),
            "sigma_margin": round(sigma_margin, 2),
            "mu_total": round(mu_total, 2),
            "sigma_total": round(sigma_total, 2),
            "n_anchors": len(anchors),
            "sheet": sorted(sheet, key=lambda r: abs(r["gap_pp"]), reverse=True)[:4],
        })

    opps.sort(key=lambda r: r["ev_maker_pct"], reverse=True)
    out_path = OUT_DIR / "polymarket_nba_inversion.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "games_modeled": len(results),
            "opportunities": opps[:15],
            "games": results,
        }, f, indent=2, ensure_ascii=False)

    print(f"\nModeled {len(results)} LIVE NBA games:\n")
    for g in results:
        print(f"  {g['game']} -> μ_margin(home)={g['mu_margin_home']:+.1f} (σ={g['sigma_margin']:.1f}), μ_total={g['mu_total']:.1f} (σ={g['sigma_total']:.1f}) [{g['n_anchors']} anchors]")
        for s in g["sheet"][:3]:
            print(f"     {s['question'][:40]:<41} Bid/Ask {s['bid']:.2f}/{s['ask']:.2f} | Fit {s['fair_p_pct']:>5.1f}% (gap {s['gap_pp']:>+5.1f}pp) | EV_T {s['ev_taker_pct']:>+6.1f}% | EV_M {s['ev_maker_pct']:>+6.1f}%")

    print(f"\nTotal filtered NBA cross-market opportunities (EV_T>=2% or EV_M>=3%, price 0.15–0.85): {len(opps)}")
    if opps:
        print("\n=== TOP NBA MAKER/TAKER OPPORTUNITIES RIGHT NOW ===")
        for o in opps[:8]:
            print(f"  [{o['game']:<22}] {o['question'][:32]:<33} {o['bid']:.2f}/{o['ask']:.2f} (d=${o['depth_2c']:.0f}) | Fit {o['fair_p_pct']:>5.1f}% | EV_T {o['ev_taker_pct']:>+6.1f}% | EV_M {o['ev_maker_pct']:>+6.1f}%")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
