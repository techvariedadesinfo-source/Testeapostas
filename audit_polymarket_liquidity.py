"""Live Polymarket Cross-Sport & Esports CLOB Liquidity/Spread Audit.

Fetches real active events across major sports and esports categories,
inspects actual CLOB order books (bid, ask, spread, ask depth within 2c of best ask),
and ranks categories by real executable liquidity for a $100 bankroll and scalable bankrolls.
"""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import json
import re

import numpy as np
import requests

OUT_DIR = Path(__file__).parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; SportsEVLab/2.2)"}

TAGS = [
    ("NBA", "nba"),
    ("NFL", "nfl"),
    ("Futebol (EPL)", "premier-league"),
    ("Futebol (La Liga)", "la-liga"),
    ("Futebol (Serie A)", "serie-a"),
    ("Futebol (UCL)", "champions-league"),
    ("NHL", "nhl"),
    ("UFC / MMA", "ufc"),
    ("Esports (Geral)", "esports"),
    ("CS2", "counter-strike"),
    ("Valorant", "valorant"),
    ("Dota 2", "dota-2"),
    ("LoL", "league-of-legends"),
]


def classify_market(question: str) -> str:
    ql = question.lower()
    if any(k in ql for k in ["champion", "winner of", "mvp", "leader", "top scorer", "relegate", "finish", "win the 202", "qualify"]):
        return "Futures"
    if "rebound" in ql or "assist" in ql or "point" in ql or "touchdown" in ql or "yard" in ql or "goalscorer" in ql or re.search(r":\s*(pts|reb|ast|threes|kills|deaths)", ql):
        return "Player Prop"
    if "spread" in ql or "handicap" in ql or re.search(r"[+-]\d+\.5", ql):
        return "Spread/Handicap"
    if "o/u" in ql or "over/under" in ql or "total" in ql or "goals" in ql or "corners" in ql or "cards" in ql or "maps" in ql:
        return "Totals/O-U"
    if "vs" in ql or "win on " in ql or "draw" in ql or "bo3" in ql or "bo5" in ql or "bo1" in ql:
        return "Moneyline/Match"
    return "Other"


def fetch_book(token_id: str):
    try:
        r = requests.get("https://clob.polymarket.com/book", params={"token_id": token_id}, headers=HEADERS, timeout=7)
        if r.status_code != 200:
            return None
        b = r.json()
        bids = sorted([(float(x["price"]), float(x["size"])) for x in b.get("bids", [])], key=lambda x: x[0], reverse=True)
        asks = sorted([(float(x["price"]), float(x["size"])) for x in b.get("asks", [])], key=lambda x: x[0])
        if not bids or not asks:
            return {"spread": 1.0, "best_bid": 0.0, "best_ask": 1.0, "depth_2c": 0.0, "depth_total": 0.0}
        bb, ba = bids[0][0], asks[0][0]
        spread = round(ba - bb, 4)
        depth_2c = sum(p * s for p, s in asks if p <= ba + 0.02 + 1e-9)
        depth_tot = sum(p * s for p, s in asks)
        return {
            "spread": spread,
            "best_bid": bb,
            "best_ask": ba,
            "depth_2c": round(depth_2c, 2),
            "depth_total": round(depth_tot, 2),
        }
    except Exception:
        return None


def main():
    print("=== Polymarket Cross-Sport & Esports Live Liquidity Audit ===\n")
    candidates = []
    tag_event_stats = {}

    for label, slug in TAGS:
        try:
            r = requests.get(
                "https://gamma-api.polymarket.com/events",
                params={"active": "true", "closed": "false", "tag_slug": slug, "limit": 12, "order": "volume24hr", "ascending": "false"},
                headers=HEADERS, timeout=8,
            )
            evs = r.json() if r.status_code == 200 and isinstance(r.json(), list) else []
        except Exception:
            evs = []

        # Filter to actual match/series events when possible, keep up to 6 top events per tag
        match_evs = [e for e in evs if "vs" in (e.get("title") or "").lower() or "bo3" in (e.get("title") or "").lower() or "bo5" in (e.get("title") or "").lower()]
        sample_evs = match_evs[:5] if match_evs else evs[:4]
        tot_vol24 = sum(float(e.get("volume24hr") or 0) for e in sample_evs)
        tot_liq = sum(float(e.get("liquidity") or 0) for e in sample_evs)
        tag_event_stats[label] = {"n_events": len(evs), "n_match_events": len(match_evs), "sample_vol24": round(tot_vol24), "sample_liq": round(tot_liq)}

        # Pick up to 2 markets per type per event (max 14 markets per tag to keep fast)
        seen_per_tag = 0
        for e in sample_evs:
            ev_title = e.get("title", "")
            ev_mkts = e.get("markets") or []
            per_type_count = defaultdict(int)
            for m in ev_mkts:
                if seen_per_tag >= 16:
                    break
                q = m.get("question", "")
                mtype = classify_market(q)
                if mtype == "Futures" and len(match_evs) > 0:
                    continue
                if per_type_count[mtype] >= 2:
                    continue
                toks_raw = m.get("clobTokenIds")
                if not toks_raw:
                    continue
                try:
                    toks = json.loads(toks_raw) if isinstance(toks_raw, str) else toks_raw
                except Exception:
                    continue
                if not toks:
                    continue
                per_type_count[mtype] += 1
                seen_per_tag += 1
                candidates.append({
                    "tag": label,
                    "event": ev_title,
                    "question": q,
                    "mtype": mtype,
                    "vol24": float(m.get("volume24hr") or 0),
                    "token": toks[0],
                })

    print(f"Sampling {len(candidates)} real CLOB order books across {len(TAGS)} categories...\n")
    books = []
    with ThreadPoolExecutor(max_workers=14) as ex:
        fut_map = {ex.submit(fetch_book, c["token"]): c for c in candidates}
        for fut in as_completed(fut_map):
            c = fut_map[fut]
            bk = fut.result()
            if bk:
                books.append({**c, **bk})

    # Aggregate by (tag, mtype)
    grp = defaultdict(list)
    for b in books:
        grp[(b["tag"], b["mtype"])].append(b)

    summary_by_tag = defaultdict(list)
    for (tag, mtype), lst in grp.items():
        spreads = [x["spread"] for x in lst]
        depths = [x["depth_2c"] for x in lst]
        liquid_pct = sum(1 for x in lst if x["spread"] <= 0.04 and x["depth_2c"] >= 25.0) / len(lst) * 100.0
        tight_pct = sum(1 for x in lst if x["spread"] <= 0.02 and x["depth_2c"] >= 100.0) / len(lst) * 100.0
        summary_by_tag[tag].append({
            "mtype": mtype,
            "n": len(lst),
            "med_spread": round(float(np.median(spreads)), 3),
            "med_depth_2c": round(float(np.median(depths)), 1),
            "liquid_4c_25usd_pct": round(liquid_pct, 1),
            "tight_2c_100usd_pct": round(tight_pct, 1),
        })

    # Sort tags by overall share of tight/liquid markets & vol24
    print(f"{'Categoria':<20} {'Tipo Mercado':<17} {'N':>3} {'MedSpr':>7} {'MedDepth2c':>11} {'Liq(<=4c)':>10} {'Tight(<=2c)':>11}")
    print("-" * 88)
    for label, _ in TAGS:
        rows = sorted(summary_by_tag.get(label, []), key=lambda x: (x["med_spread"], -x["med_depth_2c"]))
        if not rows:
            print(f"{label:<20} {'(sem mercados)':<17}")
            continue
        for r in rows:
            print(f"{label:<20} {r['mtype']:<17} {r['n']:>3} {r['med_spread']:>7.3f} ${r['med_depth_2c']:>9.0f} {r['liquid_4c_25usd_pct']:>9.0f}% {r['tight_2c_100usd_pct']:>10.0f}%")

    # Top 10 best liquid individual markets right now
    best = sorted([b for b in books if b["spread"] <= 0.03 and b["depth_2c"] >= 50], key=lambda x: (x["spread"], -x["depth_2c"]))[:12]
    print("\n=== TOP 12 MERCADOS MAIS LÍQUIDOS AGORA (Spread <= 3¢, Prof. >= $50) ===")
    for b in best:
        print(f"  [{b['tag']:<15}] {b['question'][:46]:<47} {b['best_bid']:.2f}/{b['best_ask']:.2f} (spr {b['spread']:.2f}) depth2c=${b['depth_2c']:>7.0f}")

    out = {"tag_stats": tag_event_stats, "by_tag": dict(summary_by_tag), "top_liquid": best}
    out_path = OUT_DIR / "polymarket_liquidity_audit.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
