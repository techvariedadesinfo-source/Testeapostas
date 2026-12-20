"""Live Polymarket Poisson-Inversion + Dixon-Coles Cross-Market Scanner.

Implements the exact quantitative workflow from @nofadsec's guide (with Dixon-Coles
low-score draw correction rho = -0.08) across live football markets on Polymarket:
  1. Fetch active football match events (EPL, La Liga, Serie A, Bundesliga, UCL).
  2. Read REAL CLOB order books (bid, ask, spread, depth) for linked markets:
       - Moneyline 3-way (Home Win / Draw / Away Win)
       - Totals (O/U 1.5, 2.5, 3.5, 4.5)
       - Spreads / Handicaps (-1.5, -2.5, etc.)
       - BTTS (Both Teams To Score) when listed
  3. Fit implied (lambda_home, lambda_away) by minimizing squared probability error
     against the MOST LIQUID anchor lines (spread <= 4c, weighted by log(depth)).
  4. Generate the full Dixon-Coles Score Grid P(i, j) and print a Fair-Price Sheet
     flagging any mispriced derivative market where:
       EV_maker >= +2%  (0% fee)  OR  EV_taker >= +2% (after sports taker fee).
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
from scipy.stats import poisson

OUT_DIR = Path(__file__).parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; SportsEVLab/3.1)"}
SPORTS_TAKER_COEFF = 0.05
MAX_GOALS = 9
DIXON_COLES_RHO = -0.08  # Standard mild correction to avoid underpricing 0-0 / 1-1 draws


def dixon_coles_grid(lh: float, la: float, rho: float = DIXON_COLES_RHO) -> np.ndarray:
    ph = np.array([poisson.pmf(i, lh) for i in range(MAX_GOALS + 1)])
    pa = np.array([poisson.pmf(j, la) for j in range(MAX_GOALS + 1)])
    grid = np.outer(ph, pa)
    # Apply Dixon-Coles tau adjustment to low scores (0-0, 1-0, 0-1, 1-1)
    tau00 = max(0.01, 1.0 - lh * la * rho)
    tau10 = max(0.01, 1.0 + la * rho)
    tau01 = max(0.01, 1.0 + lh * rho)
    tau11 = max(0.01, 1.0 - rho)
    grid[0, 0] *= tau00
    grid[1, 0] *= tau10
    grid[0, 1] *= tau01
    grid[1, 1] *= tau11
    grid /= grid.sum()
    return grid


def grid_prob(grid: np.ndarray, kind: str, param: float = 0.0) -> float:
    n = grid.shape[0]
    if kind == "home_win":
        return float(np.tril(grid, -1).sum())
    if kind == "draw":
        return float(np.trace(grid))
    if kind == "away_win":
        return float(np.triu(grid, 1).sum())
    if kind == "over":
        total = 0.0
        for i in range(n):
            for j in range(n):
                if i + j > param:
                    total += grid[i, j]
        return float(total)
    if kind == "home_spread":
        # param is line like -1.5 meaning home_goals + param > away_goals
        total = 0.0
        for i in range(n):
            for j in range(n):
                if i + param > j:
                    total += grid[i, j]
        return float(total)
    if kind == "away_spread":
        total = 0.0
        for i in range(n):
            for j in range(n):
                if j + param > i:
                    total += grid[i, j]
        return float(total)
    if kind == "btts":
        return float(grid[1:, 1:].sum())
    return 0.5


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
        mid = 0.5 * (bb + ba)
        depth_2c = sum(p * s for p, s in asks if p <= ba + 0.02 + 1e-9)
        return {"bid": bb, "ask": ba, "mid": round(mid, 4), "spread": spread, "depth_2c": round(depth_2c, 1)}
    except Exception:
        return None


def parse_market(question: str, home_hint: str, away_hint: str):
    ql = question.lower().strip()
    # Strictly full-match goals markets only (avoid 1st half / 2nd half / corners / team-only totals)
    if any(k in ql for k in ["1st half", "2nd half", "first half", "second half", "corner", "card", "ht/ft", "halftime", "exact score"]):
        return None
    if "end in a draw" in ql:
        return ("draw", 0.0)
    # Only accept full-match "Team A vs Team B: O/U X.5" (skip single-team totals)
    m_ou = re.search(r"vs\.?.+?:\s*o/u\s*([0-9]+(?:\.[0-9]+)?)$", ql)
    if m_ou:
        return ("over", float(m_ou.group(1)))
    if "both teams to score" in ql:
        return ("btts", 0.0)
    m_sp = re.search(r"spread:\s*(.+?)\s*\(([+-]?[0-9]+(?:\.[0-9]+)?)\)", ql)
    if m_sp:
        team_part, val = m_sp.group(1).strip(), float(m_sp.group(2))
        if team_part in home_hint.lower() or any(w in team_part for w in home_hint.lower().split() if len(w) > 3):
            return ("home_spread", val)
        if team_part in away_hint.lower() or any(w in team_part for w in away_hint.lower().split() if len(w) > 3):
            return ("away_spread", val)
    m_win = re.search(r"will\s+(.+?)\s+win\s+on\s+", ql)
    if m_win:
        t = m_win.group(1).strip()
        if t in home_hint.lower() or any(w in t for w in home_hint.lower().split() if len(w) > 3):
            return ("home_win", 0.0)
        if t in away_hint.lower() or any(w in t for w in away_hint.lower().split() if len(w) > 3):
            return ("away_win", 0.0)
    return None


def main():
    print("=== Polymarket Live Poisson-Inversion + Dixon-Coles Scanner ===\n")
    tags = ["premier-league", "la-liga", "serie-a", "bundesliga"]
    raw_matches = {}

    for tag in tags:
        try:
            r = requests.get(
                "https://gamma-api.polymarket.com/events",
                params={"active": "true", "closed": "false", "tag_slug": tag, "limit": 15, "order": "volume24hr", "ascending": "false"},
                headers=HEADERS, timeout=8,
            )
            evs = r.json() if r.status_code == 200 and isinstance(r.json(), list) else []
        except Exception:
            evs = []
        for e in evs:
            title = e.get("title", "")
            if "vs." not in title or any(k in title.lower() for k in ["corner", "card", "halftime", "1st half"]):
                continue
            base = title.replace(" - More Markets", "").strip()
            parts = base.split(" vs. ")
            if len(parts) != 2:
                continue
            home, away = parts[0].strip(), parts[1].strip()
            if base not in raw_matches:
                raw_matches[base] = {"tag": tag, "home": home, "away": away, "markets": []}
            for m in (e.get("markets") or []):
                parsed = parse_market(m.get("question", ""), home, away)
                if not parsed:
                    continue
                toks_raw = m.get("clobTokenIds")
                try:
                    toks = json.loads(toks_raw) if isinstance(toks_raw, str) else toks_raw
                except Exception:
                    continue
                if not toks:
                    continue
                raw_matches[base]["markets"].append({
                    "question": m.get("question", ""),
                    "kind": parsed[0],
                    "param": parsed[1],
                    "token_yes": toks[0],
                })

    # Keep top 8 matches with the most linked markets
    matches = sorted(raw_matches.values(), key=lambda x: len(x["markets"]), reverse=True)[:8]
    print(f"Found {len(matches)} multi-market football matches. Fetching CLOB order books...")

    # Fetch all books in parallel
    all_toks = list({m["token_yes"] for match in matches for m in match["markets"]})
    books = {}
    with ThreadPoolExecutor(max_workers=14) as ex:
        futs = {ex.submit(fetch_book, t): t for t in all_toks}
        for fut in as_completed(futs):
            v = fut.result()
            if v:
                books[futs[fut]] = v

    report = []
    opportunities = []

    for match in matches:
        linked = []
        for m in match["markets"]:
            bk = books.get(m["token_yes"])
            if not bk:
                continue
            linked.append({**m, **bk})

        # Anchors: tight liquid lines (spread <= 0.04, depth >= 100)
        anchors = [x for x in linked if x["spread"] <= 0.04 and x["depth_2c"] >= 100.0 and 0.08 <= x["mid"] <= 0.92]
        if len(anchors) < 3:
            continue

        # Solve (lambda_home, lambda_away) weighted by log(depth)
        def loss(params):
            lh, la = params
            g = dixon_coles_grid(lh, la)
            err = 0.0
            for a in anchors:
                pm = grid_prob(g, a["kind"], a["param"])
                w = math.log1p(a["depth_2c"]) / max(a["spread"], 0.01)
                err += w * (pm - a["mid"]) ** 2
            return err

        res = minimize(loss, x0=[1.45, 1.15], bounds=[(0.25, 4.5), (0.20, 4.2)], method="L-BFGS-B")
        lh, la = float(res.x[0]), float(res.x[1])
        grid = dixon_coles_grid(lh, la)

        sheet = []
        for x in linked:
            if x["spread"] > 0.08 or x["depth_2c"] < 15.0:
                continue
            fair_p = grid_prob(grid, x["kind"], x["param"])
            # Evaluate buying YES at Ask (Taker) or Bid+0.01 (Maker 0%)
            ask = x["ask"]
            taker_fee = SPORTS_TAKER_COEFF * ask * (1.0 - ask)
            eff_odd_taker = 1.0 / max(ask + taker_fee, 0.01)
            ev_taker = fair_p * eff_odd_taker - 1.0

            maker_px = round(min(x["bid"] + 0.01, x["ask"] - 0.01), 3) if x["spread"] >= 0.02 else x["bid"]
            ev_maker = (fair_p / max(maker_px, 0.01)) - 1.0

            gap_pp = (fair_p - x["mid"]) * 100.0
            row = {
                "match": f"{match['home']} vs. {match['away']}",
                "question": x["question"],
                "kind": x["kind"],
                "bid": x["bid"],
                "ask": x["ask"],
                "spread": x["spread"],
                "depth_2c": x["depth_2c"],
                "fair_p_pct": round(fair_p * 100.0, 1),
                "mid_pct": round(x["mid"] * 100.0, 1),
                "gap_pp": round(gap_pp, 1),
                "ev_taker_pct": round(ev_taker * 100.0, 2),
                "ev_maker_pct": round(ev_maker * 100.0, 2),
            }
            sheet.append(row)
            if ev_taker >= 0.02 or ev_maker >= 0.03:
                opportunities.append(row)

        report.append({
            "match": f"{match['home']} vs. {match['away']}",
            "tag": match["tag"],
            "lambda_home": round(lh, 2),
            "lambda_away": round(la, 2),
            "n_anchors": len(anchors),
            "sheet": sorted(sheet, key=lambda r: abs(r["gap_pp"]), reverse=True)[:8],
        })

    opportunities.sort(key=lambda r: r["ev_taker_pct"], reverse=True)
    out_path = OUT_DIR / "polymarket_poisson_arb.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "rho_dixon_coles": DIXON_COLES_RHO,
            "matches_modeled": len(report),
            "opportunities": opportunities[:15],
            "matches": report,
        }, f, indent=2, ensure_ascii=False)

    print(f"\nModeled {len(report)} matches with real CLOB anchor lines:\n")
    for m in report:
        print(f"  {m['match']} [{m['tag']}] -> λ_home={m['lambda_home']:.2f}, λ_away={m['lambda_away']:.2f} ({m['n_anchors']} anchors)")
        for s in m["sheet"][:3]:
            print(f"     {s['question'][:44]:<45} Bid/Ask {s['bid']:.2f}/{s['ask']:.2f} | Grid {s['fair_p_pct']:>5.1f}% (gap {s['gap_pp']:>+5.1f}pp) | EV_T {s['ev_taker_pct']:>+6.1f}% | EV_M {s['ev_maker_pct']:>+6.1f}%")

    print(f"\nTotal cross-market discrepancies (EV_T >= 2% or EV_M >= 3%): {len(opportunities)}")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
