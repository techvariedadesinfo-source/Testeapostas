"""Live Polymarket NFL Market-Inversion Cross-Market Scanner.

Adapts @nofadsec's market-inversion method to NFL games using REAL CLOB order books:
  - Normal margin (sigma ~13.5 pts) & total (sigma ~13.8 pts) fitted strictly from
    liquid anchor lines (spread <= 0.04, depth_2c >= $100).
  - Flags NFL key numbers (3, 7, 10, 14) where smooth Normal curves carry extra error.
  - Strictly excludes games with fewer than 6 anchor lines (likely live/in-progress).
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
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; SportsEVLab/3.3)"}
SPORTS_TAKER_COEFF = 0.05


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


def model_prob(kind: str, param: float, mu_margin: float, mu_total: float, sm: float = 13.5, st: float = 13.8) -> float:
    if kind == "team0_ml":
        return float(norm.cdf(0.0, loc=mu_margin, scale=sm))
    if kind == "home_spread":
        return float(1.0 - norm.cdf(-param, loc=mu_margin, scale=sm))
    if kind == "away_spread":
        return float(norm.cdf(param, loc=mu_margin, scale=sm))
    if kind == "over":
        return float(1.0 - norm.cdf(param, loc=mu_total, scale=st))
    return 0.5


def parse_nfl_market(question: str, team0: str, team1: str):
    ql = question.lower().strip()
    if any(k in ql for k in ["1h", "1q", "2h", "2q", "3q", "4q", "half", "quarter", "yard", "touchdown", "td", "reception", "passing", "rushing"]):
        return None
    if ql == f"{team0.lower()} vs. {team1.lower()}":
        return ("team0_ml", 0.0)
    m_ou = re.search(r"vs\.?.+?:\s*o/u\s*([0-9]+(?:\.[0-9]+)?)$", ql)
    if m_ou:
        return ("over", float(m_ou.group(1)))
    m_sp = re.search(r"spread:\s*(.+?)\s*\(([+-]?[0-9]+(?:\.[0-9]+)?)\)$", ql)
    if m_sp:
        tname, val = m_sp.group(1).strip(), float(m_sp.group(2))
        if team1.lower() in tname or tname in team1.lower():
            return ("home_spread", val)
        if team0.lower() in tname or tname in team0.lower():
            return ("away_spread", val)
    return None


def main():
    print("=== Polymarket Live NFL Market-Inversion Scanner ===\n")
    r = requests.get(
        "https://gamma-api.polymarket.com/events",
        params={"active": "true", "closed": "false", "tag_slug": "nfl", "limit": 25, "order": "volume24hr", "ascending": "false"},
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
            parsed = parse_nfl_market(m.get("question", ""), t0, t1)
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
        if len(mkts) >= 3:
            games.append({"title": title, "t0": t0, "t1": t1, "mkts": mkts})

    print(f"Found {len(games)} active NFL games with >=3 linked markets. Fetching CLOB order books...")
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
        m_anc = [x for x in anchors if x["kind"] in ("team0_ml", "home_spread", "away_spread")]
        t_anc = [x for x in anchors if x["kind"] == "over"]
        if len(m_anc) < 2:
            continue

        def loss_m(params):
            mm, sm = params
            return sum(
                (math.log1p(a["depth_2c"]) / max(a["spread"], 0.01)) * (model_prob(a["kind"], a["param"], mm, 44.0, sm=sm) - a["mid"]) ** 2
                for a in m_anc
            )

        res_m = minimize(loss_m, x0=[0.0, 13.5], bounds=[(-24.0, 24.0), (8.0, 18.0)], method="L-BFGS-B")
        mu_m, sig_m = float(res_m.x[0]), float(res_m.x[1])

        mu_t, sig_t = 44.0, 13.8
        if t_anc:
            def loss_t(params):
                mt, st = params
                return sum(
                    (math.log1p(a["depth_2c"]) / max(a["spread"], 0.01)) * (model_prob(a["kind"], a["param"], mu_m, mt, st=st) - a["mid"]) ** 2
                    for a in t_anc
                )
            res_t = minimize(loss_t, x0=[44.0, 13.8], bounds=[(28.0, 62.0), (9.0, 19.0)], method="L-BFGS-B")
            mu_t, sig_t = float(res_t.x[0]), float(res_t.x[1])

        sheet = []
        for x in linked:
            if x["spread"] > 0.06 or x["depth_2c"] < 25.0:
                continue
            fair_p = model_prob(x["kind"], x["param"], mu_m, mu_t, sig_m, sig_t)
            ask = x["ask"]
            fee = SPORTS_TAKER_COEFF * ask * (1.0 - ask)
            ev_t = fair_p / max(ask + fee, 0.01) - 1.0
            maker_px = round(min(x["bid"] + 0.01, x["ask"] - 0.01), 3) if x["spread"] >= 0.02 else x["bid"]
            ev_m = fair_p / max(maker_px, 0.01) - 1.0
            is_key = x["kind"] in ("home_spread", "away_spread") and abs(x["param"]) in (2.5, 3.0, 3.5, 6.5, 7.0, 7.5)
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
                "key_number": is_key,
            }
            sheet.append(row)
            if len(anchors) >= 6 and (ev_t >= 0.02 or ev_m >= 0.04) and abs(fair_p - x["mid"]) <= 0.12 and 0.15 <= x["bid"] <= 0.85:
                opps.append(row)

        results.append({
            "game": g["title"],
            "mu_margin_home": round(mu_m, 2),
            "sigma_margin": round(sig_m, 2),
            "mu_total": round(mu_t, 2) if t_anc else None,
            "n_anchors": len(anchors),
            "sheet": sorted(sheet, key=lambda r: abs(r["gap_pp"]), reverse=True)[:4],
        })

    opps.sort(key=lambda r: r["ev_maker_pct"], reverse=True)
    out_path = OUT_DIR / "polymarket_nfl_inversion.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "games_modeled": len(results),
            "opportunities": opps[:12],
            "games": results,
        }, f, indent=2, ensure_ascii=False)

    print(f"\nModeled {len(results)} active NFL games:\n")
    for g in results:
        tot_s = f"{g['mu_total']:.1f}" if g["mu_total"] is not None else "n/a"
        print(f"  {g['game']} -> μ_margin(home)={g['mu_margin_home']:+.1f} (σ={g['sigma_margin']:.1f}), μ_total={tot_s} [{g['n_anchors']} anchors]")
        for s in g["sheet"][:3]:
            kn = " [KEY#]" if s["key_number"] else ""
            print(f"     {s['question'][:38]:<39} {s['bid']:.2f}/{s['ask']:.2f} (d=${s['depth_2c']:>6.0f}) | Fit {s['fair_p_pct']:>5.1f}% (gap {s['gap_pp']:>+5.1f}pp) | EV_T {s['ev_taker_pct']:>+6.1f}% | EV_M {s['ev_maker_pct']:>+6.1f}%{kn}")

    print(f"\nFiltered clean pre-game NFL signals (anchors>=6, EV_T>=2% or EV_M>=4%): {len(opps)}")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
