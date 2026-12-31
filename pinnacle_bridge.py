"""PinnFeed (Pinnacle no-vig) vs. Polymarket shadow comparator.

Reads API key safely from:
  1. Env var PINNFEED_API_KEY (or PINNFEED_KEY)
  2. Local gitignored file `pinnfeed_key.txt` in repo root

Never commits/prints the key. Logs matched edges strictly in SHADOW mode to
`data/pinnacle_shadow.csv` (never touches main bankroll `paper_trades_v3.csv`).
Uses only 2 REST calls per scan (soccer + basketball) -> ~180/1000 daily free quota.
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
import csv
import json
import os
import re

import pandas as pd
import requests

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
PINN_SHADOW_PATH = DATA_DIR / "pinnacle_shadow.csv"
PINN_KEY_FILE = ROOT / "pinnfeed_key.txt"
PINN_BASE = "https://pinnfeed.io/v1/odds"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; SportsEVLab/3.5)"}

PINN_COLS = [
    "date_utc", "sport", "event", "pick", "market_kind", "line",
    "poly_exec_px", "pinn_fair_odd", "pinn_fair_p_pct", "edge_pp", "ev_pct",
    "depth_2c_usd", "spread", "market_id", "token_id",
    "closing_price", "clv_pp", "status", "outcome_win", "pnl_per_usd",
]

_STOP = {"fc", "cf", "cd", "sc", "ac", "rcd", "afc", "de", "da", "do", "del", "the", "and", "club", "e", "united", "city"}


def load_pinnfeed_key() -> str:
    """Return PinnFeed API key from env var or local gitignored pinnfeed_key.txt."""
    for var in ("PINNFEED_API_KEY", "PINNFEED_KEY"):
        v = os.environ.get(var, "").strip()
        if v:
            return v
    if PINN_KEY_FILE.exists():
        try:
            v = PINN_KEY_FILE.read_text(encoding="utf-8").strip().splitlines()[0].strip()
            if v:
                return v
        except Exception:
            pass
    return ""


def ensure_pinn_shadow():
    if not PINN_SHADOW_PATH.exists():
        with open(PINN_SHADOW_PATH, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(PINN_COLS)


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", s.lower()).strip()


def _team_sim(a: str, b: str) -> float:
    na, nb = _norm(a), _norm(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    ta = {w for w in na.split() if w not in _STOP and len(w) > 1}
    tb = {w for w in nb.split() if w not in _STOP and len(w) > 1}
    jacc = (len(ta & tb) / len(ta | tb)) if (ta and tb) else 0.0
    return max(jacc, SequenceMatcher(None, na, nb).ratio())


def _match_event(home: str, away: str, pinn_events: list[dict]):
    """Match a Polymarket game to a PinnFeed event. Returns (ev, swapped_bool) or (None, False)."""
    best = (0.0, None, False)
    for ev in pinn_events:
        ph, pa = ev.get("home", ""), ev.get("away", "")
        s_norm = 0.5 * (_team_sim(home, ph) + _team_sim(away, pa))
        s_swap = 0.5 * (_team_sim(home, pa) + _team_sim(away, ph))
        if s_norm >= s_swap and s_norm > best[0]:
            best = (s_norm, ev, False)
        elif s_swap > s_norm and s_swap > best[0]:
            best = (s_swap, ev, True)
    if best[0] >= 0.62:
        return best[1], best[2]
    return None, False


def _fetch_pinnfeed_sport(sport: str, api_key: str) -> list[dict]:
    """Fetch prematch main-line odds for one sport (1 REST request)."""
    try:
        r = requests.get(
            PINN_BASE,
            params={"sport": sport, "market": "moneyline,spread,total", "live": "false", "main": "true", "limit": 500},
            headers={"x-api-key": api_key, **HEADERS},
            timeout=12,
        )
        if r.status_code != 200:
            return []
        data = r.json()
        return data.get("events", []) if isinstance(data, dict) else []
    except Exception:
        return []


def _outcome_fair_prob(m: dict, name_candidates: tuple[str, ...]) -> tuple[float, float] | tuple[None, None]:
    """Return (fair_prob, fair_decimal) from PinnFeed market outcomes."""
    for o in m.get("outcomes") or []:
        oname = str(o.get("name", "")).lower().strip()
        if oname in name_candidates:
            fair = o.get("fair") or o.get("decimal")
            try:
                f = float(fair)
                if f > 1.01:
                    return 1.0 / f, f
            except Exception:
                continue
    return None, None


def _lookup_pinn_prob(ev: dict, swapped: bool, kind: str, line: float, is_nba: bool = False):
    """Find matching Pinnacle no-vig probability for a Polymarket market row."""
    markets = [m for m in (ev.get("markets") or []) if m.get("period", 0) in (0, None)]
    for m in markets:
        mtype = str(m.get("type", "")).lower()
        mline = m.get("line")
        if kind == "draw" and mtype == "moneyline":
            return _outcome_fair_prob(m, ("draw", "tie"))
        if kind == "home_win" and mtype == "moneyline":
            return _outcome_fair_prob(m, ("away",) if swapped else ("home",))
        if kind in ("away_win", "team0_ml") and mtype == "moneyline":
            # In NBA Polymarket, token[0] is team0 (away)
            return _outcome_fair_prob(m, ("home",) if swapped else ("away",))
        if kind == "over" and mtype == "total" and mline is not None:
            try:
                if abs(float(mline) - float(line)) < 0.01:
                    return _outcome_fair_prob(m, ("over",))
            except Exception:
                pass
        if kind == "home_spread" and mtype == "spread" and mline is not None:
            # PinnFeed line is typically from home perspective
            try:
                target = -float(line) if swapped else float(line)
                if abs(float(mline) - target) < 0.01:
                    return _outcome_fair_prob(m, ("away",) if swapped else ("home",))
            except Exception:
                pass
        if kind == "away_spread" and mtype == "spread" and mline is not None:
            try:
                target = float(line) if swapped else -float(line)
                if abs(float(mline) - target) < 0.01:
                    return _outcome_fair_prob(m, ("home",) if swapped else ("away",))
            except Exception:
                pass
    return None, None


def scan_pinnacle_shadow(shadow_rows: list[dict], clv_mids: dict | None = None) -> tuple[bool, int, int]:
    """Compare Polymarket shadow markets against Pinnacle no-vig fair odds (PinnFeed).
    Returns (enabled, matched_count, newly_logged_count)."""
    api_key = load_pinnfeed_key()
    if not api_key:
        return False, 0, 0

    ensure_pinn_shadow()
    # 2 REST calls total per scan: soccer + basketball (uses ~180 / 1000 daily free quota)
    pinn_soccer = _fetch_pinnfeed_sport("soccer", api_key)
    pinn_basket = _fetch_pinnfeed_sport("basketball", api_key)
    if not pinn_soccer and not pinn_basket:
        return True, 0, 0

    # Deduplicate against existing entries in pinn_shadow.csv
    df_ex = pd.read_csv(PINN_SHADOW_PATH)
    existing = set()
    if not df_ex.empty:
        existing = set((df_ex["date_utc"].astype(str) + "|" + df_ex["event"].astype(str) + "|" + df_ex["pick"].astype(str)).tolist())

    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    matched = 0
    new_rows = []

    for r in shadow_rows:
        sp = str(r.get("sport", ""))
        is_nba = sp.startswith("NBA")
        is_fb = sp.startswith("Football")
        if not (is_fb or is_nba):
            continue
        ev_name = str(r.get("event", ""))
        if " vs. " not in ev_name:
            continue
        t0, t1 = [x.strip() for x in ev_name.split(" vs. ", 1)]
        pool = pinn_basket if is_nba else pinn_soccer
        p_ev, swapped = _match_event(t1 if is_nba else t0, t0 if is_nba else t1, pool)
        if not p_ev:
            continue
        p_fair, odd_fair = _lookup_pinn_prob(p_ev, swapped, str(r.get("market_kind", "")), float(r.get("line", 0.0)), is_nba=is_nba)
        if p_fair is None or odd_fair is None:
            continue
        matched += 1
        poly_px = float(r.get("exec_price", 0.0))
        if poly_px <= 0.05 or poly_px >= 0.95:
            continue
        edge_pp = (p_fair - poly_px) * 100.0
        ev_pct = ((p_fair / poly_px) - 1.0) * 100.0
        # Log any positive edge >= +1.0% vs Pinnacle no-vig (and <= +25% sanity guard)
        if 1.0 <= ev_pct <= 25.0:
            key = f"{today_str}|{ev_name}|{r.get('pick', '')}"
            if key in existing:
                continue
            existing.add(key)
            new_rows.append([
                today_str, sp, ev_name, r.get("pick", ""), r.get("market_kind", ""), r.get("line", 0.0),
                round(poly_px, 4), round(odd_fair, 3), round(p_fair * 100.0, 2), round(edge_pp, 2), round(ev_pct, 2),
                r.get("depth_2c_usd", 0.0), r.get("spread", 0.0), r.get("market_id", ""), r.get("token_id", ""),
                "", "", "PINN_OPEN", "", "",
            ])

    if new_rows:
        with open(PINN_SHADOW_PATH, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(new_rows)
    return True, matched, len(new_rows)


def update_and_settle_pinn_shadow(clv_mids: dict | None = None) -> tuple[int, int, int]:
    """Update CLV and auto-settle closed PINN_OPEN markets in parallel."""
    ensure_pinn_shadow()
    df = pd.read_csv(PINN_SHADOW_PATH)
    if df.empty:
        return 0, 0, 0
    changed = 0
    open_mask = df["status"].astype(str) == "PINN_OPEN"

    if clv_mids:
        for idx, row in df[open_mask].iterrows():
            tid = str(row.get("token_id", "")).strip()
            if tid in clv_mids:
                try:
                    ex_px = float(row["poly_exec_px"])
                    mid = float(clv_mids[tid])
                    if ex_px > 0 and 0.0 < mid < 1.0:
                        df.at[idx, "closing_price"] = round(mid, 4)
                        df.at[idx, "clv_pp"] = round((mid - ex_px) * 100.0, 2)
                        changed += 1
                except Exception:
                    continue

    unique_mids = sorted({
        str(m).strip() for m in df.loc[open_mask, "market_id"].tolist()
        if str(m).strip() and str(m).strip().lower() != "nan"
    })
    settled_now = 0
    if unique_mids:
        def _res(mid: str):
            try:
                r = requests.get(f"https://gamma-api.polymarket.com/markets/{mid}", headers=HEADERS, timeout=8)
                if r.status_code != 200:
                    return mid, None
                m = r.json()
                if not m.get("closed"):
                    return mid, None
                pr = m.get("outcomePrices")
                prices = json.loads(pr) if isinstance(pr, str) else (pr or [])
                if len(prices) < 2:
                    return mid, None
                return mid, (float(prices[0]), float(prices[1]))
            except Exception:
                return mid, None

        res_map = {}
        with ThreadPoolExecutor(max_workers=12) as ex:
            for mid, res in ex.map(_res, unique_mids):
                if res is not None:
                    res_map[mid] = res

        for idx, row in df[open_mask].iterrows():
            mid = str(row.get("market_id", "")).strip()
            res = res_map.get(mid)
            if res is None:
                continue
            p_yes, p_no = res
            px = float(row["poly_exec_px"])
            if p_yes >= 0.99 and p_no <= 0.01 and px > 0:
                df.at[idx, "status"] = "PINN_WIN"
                df.at[idx, "outcome_win"] = 1
                df.at[idx, "pnl_per_usd"] = round((1.0 / px) - 1.0, 4)
                settled_now += 1
                changed += 1
            elif p_yes <= 0.01 and p_no >= 0.99:
                df.at[idx, "status"] = "PINN_LOSS"
                df.at[idx, "outcome_win"] = 0
                df.at[idx, "pnl_per_usd"] = -1.0
                settled_now += 1
                changed += 1

    if changed > 0:
        df.to_csv(PINN_SHADOW_PATH, index=False)
    n_open = int((df["status"] == "PINN_OPEN").sum())
    n_setl = int(df["status"].isin(["PINN_WIN", "PINN_LOSS"]).sum())
    return settled_now, n_open, n_setl


def print_pinn_summary():
    """Print Pinnacle no-vig vs Polymarket shadow calibration summary."""
    ensure_pinn_shadow()
    df = pd.read_csv(PINN_SHADOW_PATH)
    has_key = bool(load_pinnfeed_key())
    print(f"\n=== Pinnacle (PinnFeed) vs Polymarket Shadow ({PINN_SHADOW_PATH.name}) ===")
    if not has_key and df.empty:
        print("Chave PINNFEED_API_KEY / pinnfeed_key.txt ainda não configurada localmente.")
        return
    if df.empty:
        print("Chave detectada! Aguardando primeiras divergências >= +1% vs Pinnacle no-vig.")
        return
    n_open = int((df["status"] == "PINN_OPEN").sum())
    setl = df[df["status"].isin(["PINN_WIN", "PINN_LOSS"])].copy()
    print(f"Total: {len(df)} sinais ({df['event'].nunique()} jogos únicos) | {n_open} abertos | {len(setl)} liquidados")
    if setl.empty:
        return
    setl["y"] = pd.to_numeric(setl["outcome_win"], errors="coerce").fillna(0.0)
    setl["p_poly"] = pd.to_numeric(setl["poly_exec_px"], errors="coerce").fillna(0.0)
    setl["p_pinn"] = pd.to_numeric(setl["pinn_fair_p_pct"], errors="coerce").fillna(0.0) / 100.0
    setl["pnl"] = pd.to_numeric(setl["pnl_per_usd"], errors="coerce").fillna(0.0)
    setl["clv"] = pd.to_numeric(setl["clv_pp"], errors="coerce")
    clv_s = f"{setl['clv'].dropna().mean():>+6.2f}" if setl["clv"].notna().any() else "  --"
    print(
        f"  Win%: {setl['y'].mean()*100:.1f}% | Pinn%: {setl['p_pinn'].mean()*100:.1f}% | Poly%: {setl['p_poly'].mean()*100:.1f}% | "
        f"CLVpp: {clv_s} | ROI/$1: {setl['pnl'].mean()*100:+.1f}% | "
        f"BrierPinn: {((setl['p_pinn']-setl['y'])**2).mean():.4f} vs BrierPoly: {((setl['p_poly']-setl['y'])**2).mean():.4f}"
    )
