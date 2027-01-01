"""PinnFeed (Pinnacle no-vig) vs. Polymarket realistic paper/shadow comparator (v2).

Real-world safeguards enforced:
  1. Reads API key from PINNFEED_API_KEY / PINNFEED_KEY or local gitignored pinnfeed_key.txt.
  2. Evaluates ALL liquid Football + NBA markets (2 REST calls/scan -> ~180/1000 daily free quota),
     including full 30-team NBA nickname normalization and <=24h kickoff timestamp verification.
  3. Queue-conservative pre-kickoff CLOB Maker fill simulation (PINN_ORDER -> PINN_FILLED)
     with strict GTD cancel 2 minutes before kickoff (PINN_EXPIRED -> $0 Maker PnL, zero in-play fills).
  4. Honest mid-to-mid CLV (closing_mid - entry_mid) plus Maker execution CLV and Taker VWAP+fee PnL.
  5. Cross-day deduplication by market_id (never double-bets the same market across days).
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
import csv
import json
import os
import re
import shutil

import pandas as pd
import requests

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
ARCHIVE_DIR = DATA_DIR / "archive_v1"
DATA_DIR.mkdir(parents=True, exist_ok=True)
PINN_SHADOW_PATH = DATA_DIR / "pinnacle_shadow.csv"
PINN_KEY_FILE = ROOT / "pinnfeed_key.txt"
PINN_BASE = "https://pinnfeed.io/v1/odds"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; SportsEVLab/3.6)"}
SPORTS_TAKER_COEFF = 0.05
ADVERSE_DROP_THRESHOLD = 0.04

PINN_COLS = [
    "date_utc", "game_start_utc", "sport", "event", "pick", "market_kind", "line",
    "entry_bid", "entry_mid", "entry_ask", "poly_exec_px", "taker_eff_px",
    "pinn_fair_odd", "pinn_fair_p_pct", "edge_pp", "ev_pct", "ev_taker_pct",
    "depth_2c_usd", "spread", "market_id", "token_id", "adverse_flag",
    "closing_price", "clv_pp", "clv_exec_pp",
    "status", "outcome_win", "pnl_per_usd", "taker_pnl_per_usd",
]

_STOP = {"fc", "cf", "cd", "sc", "ac", "rcd", "afc", "de", "da", "do", "del", "the", "and", "club", "e", "united", "city"}

_NBA_CANON = {
    "hawks": "atlanta hawks",
    "celtics": "boston celtics",
    "nets": "brooklyn nets",
    "hornets": "charlotte hornets",
    "bulls": "chicago bulls",
    "cavaliers": "cleveland cavaliers",
    "cavs": "cleveland cavaliers",
    "mavericks": "dallas mavericks",
    "mavs": "dallas mavericks",
    "nuggets": "denver nuggets",
    "pistons": "detroit pistons",
    "warriors": "golden state warriors",
    "rockets": "houston rockets",
    "pacers": "indiana pacers",
    "clippers": "los angeles clippers",
    "la clippers": "los angeles clippers",
    "lakers": "los angeles lakers",
    "la lakers": "los angeles lakers",
    "grizzlies": "memphis grizzlies",
    "heat": "miami heat",
    "bucks": "milwaukee bucks",
    "timberwolves": "minnesota timberwolves",
    "wolves": "minnesota timberwolves",
    "pelicans": "new orleans pelicans",
    "knicks": "new york knicks",
    "thunder": "oklahoma city thunder",
    "magic": "orlando magic",
    "76ers": "philadelphia 76ers",
    "sixers": "philadelphia 76ers",
    "suns": "phoenix suns",
    "trail blazers": "portland trail blazers",
    "blazers": "portland trail blazers",
    "kings": "sacramento kings",
    "spurs": "san antonio spurs",
    "raptors": "toronto raptors",
    "jazz": "utah jazz",
    "wizards": "washington wizards",
}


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


def ensure_pinn_shadow(allow_v2_reset: bool = False):
    """Ensure pinnacle_shadow.csv exists; if allow_v2_reset=True and file is v1, archive & reset cleanly."""
    if not PINN_SHADOW_PATH.exists():
        with open(PINN_SHADOW_PATH, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(PINN_COLS)
        return
    if allow_v2_reset:
        try:
            cols = list(pd.read_csv(PINN_SHADOW_PATH, nrows=0).columns)
        except Exception:
            cols = []
        if "game_start_utc" not in cols:
            ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
            shutil.copy2(PINN_SHADOW_PATH, ARCHIVE_DIR / "pinnacle_shadow_v1.csv")
            with open(PINN_SHADOW_PATH, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(PINN_COLS)


def compute_taker_eff_px(asks: list, fallback_ask: float, target_usd: float = 2.0) -> float:
    """Compute realistic Taker effective cost per share: order-book VWAP + Polymarket sports fee."""
    vwap = float(fallback_ask)
    if asks:
        rem_usd = target_usd
        tot_shares = 0.0
        tot_cost = 0.0
        for p, sz in asks:
            p, sz = float(p), float(sz)
            if p <= 0 or sz <= 0:
                continue
            lvl_usd = p * sz
            take_usd = min(rem_usd, lvl_usd)
            tot_cost += take_usd
            tot_shares += take_usd / p
            rem_usd -= take_usd
            if rem_usd <= 1e-6:
                break
        if tot_shares > 0:
            vwap = tot_cost / tot_shares
    fee_per_share = SPORTS_TAKER_COEFF * vwap * max(0.0, 1.0 - vwap)
    return round(min(0.999, vwap + fee_per_share), 4)


def _norm(s: str, is_nba: bool = False, is_ncaab: bool = False) -> str:
    n = re.sub(r"[^a-z0-9& ]+", " ", s.lower()).strip()
    n = re.sub(r"\s+", " ", n)
    if is_ncaab:
        # Normalize common PinnFeed college abbreviations ("New Mexico St" -> "New Mexico State")
        n = re.sub(r"\bst\b", "state", n)
    if is_nba and n in _NBA_CANON:
        return _NBA_CANON[n]
    return n


def _team_sim(a: str, b: str, is_nba: bool = False, is_ncaab: bool = False) -> float:
    na, nb = _norm(a, is_nba=is_nba, is_ncaab=is_ncaab), _norm(b, is_nba=is_nba, is_ncaab=is_ncaab)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    ta = {w for w in na.split() if w not in _STOP and len(w) > 1}
    tb = {w for w in nb.split() if w not in _STOP and len(w) > 1}
    if is_ncaab:
        # Never collide "Michigan" with "Michigan State", "Texas" with "Texas Tech/A&M", etc.
        for qual in ("state", "tech", "a&m", "southern", "northern", "eastern", "western", "central"):
            if (qual in ta) != (qual in tb):
                return 0.15
    jacc = (len(ta & tb) / len(ta | tb)) if (ta and tb) else 0.0
    sub = 0.0
    if is_ncaab and ta and tb and (ta <= tb or tb <= ta):
        # e.g. {"new", "mexico", "state"} <= {"new", "mexico", "state", "aggies"}
        sub = 0.88 if min(len(ta), len(tb)) >= 2 else 0.78
    return max(jacc, sub, SequenceMatcher(None, na, nb).ratio())


def _kickoff_compatible(poly_start: str, pinn_start: str, max_hours: float = 24.0) -> bool:
    """Prevent matching today's Polymarket game to a rematch days later on Pinnacle."""
    if not poly_start or not pinn_start:
        return True
    try:
        t1 = pd.to_datetime(poly_start, utc=True)
        t2 = pd.to_datetime(pinn_start, utc=True)
        return abs((t1 - t2).total_seconds()) <= max_hours * 3600.0
    except Exception:
        return True


def _match_event(home: str, away: str, pinn_events: list[dict], is_nba: bool = False, is_ncaab: bool = False, poly_start: str = ""):
    """Match a Polymarket game to a PinnFeed event. Returns (ev, swapped_bool) or (None, False)."""
    best = (0.0, None, False)
    for ev in pinn_events:
        if not _kickoff_compatible(poly_start, str(ev.get("startTime") or "")):
            continue
        ph, pa = ev.get("home", ""), ev.get("away", "")
        s_norm = 0.5 * (_team_sim(home, ph, is_nba=is_nba, is_ncaab=is_ncaab) + _team_sim(away, pa, is_nba=is_nba, is_ncaab=is_ncaab))
        s_swap = 0.5 * (_team_sim(home, pa, is_nba=is_nba, is_ncaab=is_ncaab) + _team_sim(away, ph, is_nba=is_nba, is_ncaab=is_ncaab))
        if s_norm >= s_swap and s_norm > best[0]:
            best = (s_norm, ev, False)
        elif s_swap > s_norm and s_swap > best[0]:
            best = (s_swap, ev, True)
    thresh = 0.70 if is_ncaab else 0.62
    if best[0] >= thresh:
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
    """Return (fair_prob, fair_decimal) from PinnFeed market outcomes (strictly prefers no-vig 'fair')."""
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
            return _outcome_fair_prob(m, ("home",) if swapped else ("away",))
        if kind == "over" and mtype == "total" and mline is not None:
            try:
                if abs(float(mline) - float(line)) < 0.01:
                    return _outcome_fair_prob(m, ("over",))
            except Exception:
                pass
        if kind == "home_spread" and mtype == "spread" and mline is not None:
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


def _is_pre_kickoff(game_start_utc: str, buffer_minutes: float = 2.0) -> bool:
    """Return True strictly before kickoff - buffer_minutes (GTD order expiration guard)."""
    if not game_start_utc or str(game_start_utc).strip().lower() in ("", "nan", "none"):
        return True
    try:
        ts = pd.to_datetime(game_start_utc, utc=True)
        now = pd.Timestamp.now(tz="UTC")
        return bool(ts > now + pd.Timedelta(minutes=buffer_minutes))
    except Exception:
        return True


def scan_pinnacle_shadow(market_rows: list[dict], clv_mids: dict | None = None) -> tuple[bool, int, int]:
    """Compare ALL liquid Football + NBA Polymarket markets against Pinnacle no-vig fair odds.
    Logs resting PINN_ORDER candidates (must fill on CLOB pre-kickoff!).
    Returns (enabled, matched_count, newly_logged_count)."""
    api_key = load_pinnfeed_key()
    if not api_key:
        return False, 0, 0

    ensure_pinn_shadow(allow_v2_reset=True)
    pinn_soccer = _fetch_pinnfeed_sport("soccer", api_key)
    pinn_basket = _fetch_pinnfeed_sport("basketball", api_key)
    if not pinn_soccer and not pinn_basket:
        return True, 0, 0

    df_ex = pd.read_csv(PINN_SHADOW_PATH)
    existing_mids = set()
    existing_ep = set()
    if not df_ex.empty:
        if "market_id" in df_ex.columns:
            existing_mids = {str(x).strip() for x in df_ex["market_id"].tolist() if str(x).strip() and str(x).strip().lower() != "nan"}
        existing_ep = set((df_ex["event"].astype(str) + "|" + df_ex["pick"].astype(str)).tolist())

    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    matched = 0
    new_rows = []

    for r in market_rows:
        sp = str(r.get("sport", ""))
        is_nba = sp.startswith("NBA")
        is_ncaab = sp.startswith("NCAAB")
        is_basket = is_nba or is_ncaab
        is_fb = sp.startswith("Football")
        if not (is_fb or is_basket):
            continue
        ev_name = str(r.get("event", ""))
        if " vs. " not in ev_name:
            continue
        g_start = str(r.get("game_start_utc", "") or "")
        if not _is_pre_kickoff(g_start, buffer_minutes=10.0):
            continue

        t0, t1 = [x.strip() for x in ev_name.split(" vs. ", 1)]
        pool = pinn_basket if is_basket else pinn_soccer
        # US Basketball Polymarket titles are "Away vs. Home"; Football titles are "Home vs. Away"
        p_ev, swapped = _match_event(
            t1 if is_basket else t0,
            t0 if is_basket else t1,
            pool,
            is_nba=is_nba,
            is_ncaab=is_ncaab,
            poly_start=g_start,
        )
        if not p_ev:
            continue
        p_fair, odd_fair = _lookup_pinn_prob(
            p_ev, swapped, str(r.get("market_kind", "")), float(r.get("line", 0.0)), is_nba=is_basket
        )
        if p_fair is None or odd_fair is None:
            continue
        matched += 1

        poly_px = float(r.get("exec_price", 0.0))
        # Block extreme longshot/heavy-favorite tails (<0.20 or >0.82) where 1c tick rounding distorts EV
        if poly_px < 0.20 or poly_px > 0.82:
            continue
        entry_bid = float(r.get("entry_bid", poly_px))
        entry_ask = float(r.get("entry_ask", poly_px + float(r.get("spread", 0.01))))
        entry_mid = float(r.get("entry_mid", 0.5 * (entry_bid + entry_ask)))
        taker_px = float(r.get("taker_eff_px") or compute_taker_eff_px(r.get("asks") or [], entry_ask))

        edge_pp = (p_fair - poly_px) * 100.0
        ev_pct = ((p_fair / poly_px) - 1.0) * 100.0
        ev_taker_pct = ((p_fair / taker_px) - 1.0) * 100.0 if taker_px > 0 else -100.0

        # Require >= +1.5% Maker EV vs Pinnacle no-vig (and <= +25% news/stale-line sanity cap)
        if 1.5 <= ev_pct <= 25.0:
            mid_str = str(r.get("market_id", "")).strip()
            ep_key = f"{ev_name}|{r.get('pick', '')}"
            if (mid_str and mid_str in existing_mids) or ep_key in existing_ep:
                continue
            if mid_str:
                existing_mids.add(mid_str)
            existing_ep.add(ep_key)
            if not g_start and p_ev.get("startTime"):
                g_start = str(p_ev.get("startTime"))
            new_rows.append([
                today_str, g_start, sp, ev_name, r.get("pick", ""), r.get("market_kind", ""), r.get("line", 0.0),
                round(entry_bid, 4), round(entry_mid, 4), round(entry_ask, 4),
                round(poly_px, 4), round(taker_px, 4),
                round(odd_fair, 3), round(p_fair * 100.0, 2),
                round(edge_pp, 2), round(ev_pct, 2), round(ev_taker_pct, 2),
                r.get("depth_2c_usd", 0.0), r.get("spread", 0.0), mid_str, r.get("token_id", ""), 0,
                round(entry_mid, 4), 0.0, round((entry_mid - poly_px) * 100.0, 2),
                "PINN_ORDER", "", "", "",
            ])

    if new_rows:
        with open(PINN_SHADOW_PATH, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(new_rows)
    return True, matched, len(new_rows)


def _fetch_clob_top(token_id: str):
    try:
        r = requests.get("https://clob.polymarket.com/book", params={"token_id": token_id}, headers=HEADERS, timeout=7)
        if r.status_code != 200:
            return None
        b = r.json()
        bids = b.get("bids") or []
        asks = b.get("asks") or []
        if not bids or not asks:
            return None
        bb = max(float(x["price"]) for x in bids)
        ba = min(float(x["price"]) for x in asks)
        return {"bid": bb, "ask": ba, "mid": 0.5 * (bb + ba)}
    except Exception:
        return None


def update_and_settle_pinn_shadow(clv_mids: dict | None = None, live_books: dict | None = None) -> tuple[int, int, int]:
    """Realistic pre-kickoff Maker fill check + GTD kickoff cancel + honest CLV + resolution."""
    ensure_pinn_shadow(allow_v2_reset=True)
    df = pd.read_csv(PINN_SHADOW_PATH)
    if df.empty:
        return 0, 0, 0

    changed = 0
    live_books = live_books or {}

    # 1. Pre-kickoff CLOB fill check & GTD kickoff cancel for resting PINN_ORDER rows
    order_mask = df["status"].astype(str) == "PINN_ORDER"
    missing_tids = []
    for idx, row in df[order_mask].iterrows():
        g_start = str(row.get("game_start_utc", "") or "")
        if not _is_pre_kickoff(g_start, buffer_minutes=2.0):
            # Strict GTD cancel at kickoff: never allow in-play fills!
            df.at[idx, "status"] = "PINN_EXPIRED"
            df.at[idx, "pnl_per_usd"] = 0.0
            changed += 1
        else:
            tid = str(row.get("token_id", "")).strip()
            if tid and tid.lower() != "nan" and tid not in live_books:
                missing_tids.append(tid)

    fetched_books = dict(live_books)
    if missing_tids:
        uniq_tids = sorted(set(missing_tids))
        with ThreadPoolExecutor(max_workers=12) as ex:
            for tid, bk in zip(uniq_tids, ex.map(_fetch_clob_top, uniq_tids)):
                if bk:
                    fetched_books[tid] = bk

    # Re-evaluate remaining pre-kickoff PINN_ORDER and update pre-kickoff CLV on ORDER + FILLED
    pre_mask = df["status"].astype(str).isin(["PINN_ORDER", "PINN_FILLED"])
    for idx, row in df[pre_mask].iterrows():
        g_start = str(row.get("game_start_utc", "") or "")
        if not _is_pre_kickoff(g_start, buffer_minutes=2.0):
            if str(row["status"]) == "PINN_ORDER":
                df.at[idx, "status"] = "PINN_EXPIRED"
                df.at[idx, "pnl_per_usd"] = 0.0
                changed += 1
            continue
        tid = str(row.get("token_id", "")).strip()
        bk = fetched_books.get(tid)
        mid = bk["mid"] if bk else (clv_mids.get(tid) if clv_mids else None)
        ex_px = float(row["poly_exec_px"])
        e_mid = float(row["entry_mid"]) if pd.notna(row.get("entry_mid")) and str(row.get("entry_mid")) != "" else ex_px
        if mid is not None and 0.0 < float(mid) < 1.0:
            df.at[idx, "closing_price"] = round(float(mid), 4)
            df.at[idx, "clv_pp"] = round((float(mid) - e_mid) * 100.0, 2)
            df.at[idx, "clv_exec_pp"] = round((float(mid) - ex_px) * 100.0, 2)
            changed += 1
        if str(row["status"]) == "PINN_ORDER" and bk is not None:
            if bk["ask"] <= ex_px + 1e-9 or bk["bid"] < ex_px - 1e-9:
                df.at[idx, "status"] = "PINN_FILLED"
                if bk["ask"] <= ex_px - ADVERSE_DROP_THRESHOLD:
                    df.at[idx, "adverse_flag"] = 1
                changed += 1

    # 2. Settle closed markets for PINN_FILLED (real Maker PnL) and PINN_EXPIRED / PINN_ORDER (if closed early)
    resolvable_mask = df["status"].astype(str).isin(["PINN_FILLED", "PINN_EXPIRED", "PINN_ORDER"])
    unique_mids = sorted({
        str(m).strip() for m in df.loc[resolvable_mask, "market_id"].tolist()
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

        for idx, row in df[resolvable_mask].iterrows():
            mid = str(row.get("market_id", "")).strip()
            res = res_map.get(mid)
            if res is None:
                continue
            p_yes, p_no = res
            if not ((p_yes >= 0.99 and p_no <= 0.01) or (p_yes <= 0.01 and p_no >= 0.99)):
                continue
            won = 1 if p_yes >= 0.99 else 0
            px = float(row["poly_exec_px"])
            tk_px = float(row["taker_eff_px"]) if pd.notna(row.get("taker_eff_px")) and str(row.get("taker_eff_px")) != "" else px
            tk_pnl = round(((1.0 / tk_px) - 1.0), 4) if (won and tk_px > 0) else -1.0
            df.at[idx, "outcome_win"] = won
            df.at[idx, "taker_pnl_per_usd"] = tk_pnl

            cur_st = str(row["status"])
            if cur_st == "PINN_FILLED":
                df.at[idx, "status"] = "PINN_WIN" if won else "PINN_LOSS"
                df.at[idx, "pnl_per_usd"] = round((1.0 / px) - 1.0, 4) if (won and px > 0) else -1.0
                settled_now += 1
            else:
                # Never filled pre-kickoff -> $0 Maker PnL (unfilled!), outcome recorded for Taker & Brier only
                df.at[idx, "status"] = "PINN_EXPIRED_DONE"
                df.at[idx, "pnl_per_usd"] = 0.0
            changed += 1

    if changed > 0:
        df.to_csv(PINN_SHADOW_PATH, index=False)
    n_active = int(df["status"].isin(["PINN_ORDER", "PINN_FILLED"]).sum())
    n_setl = int(df["status"].isin(["PINN_WIN", "PINN_LOSS"]).sum())
    return settled_now, n_active, n_setl


def print_pinn_summary():
    """Print realistic Pinnacle no-vig vs Polymarket summary (Maker fills vs Taker VWAP)."""
    ensure_pinn_shadow(allow_v2_reset=False)
    df = pd.read_csv(PINN_SHADOW_PATH)
    has_key = bool(load_pinnfeed_key())
    print(f"\n=== Pinnacle (PinnFeed) vs Polymarket — Paper Realista ({PINN_SHADOW_PATH.name}) ===")
    if not has_key and df.empty:
        print("Chave PINNFEED_API_KEY / pinnfeed_key.txt ainda não configurada localmente.")
        return
    if df.empty:
        print("Ledger zerado (v2 realista) — aguardando novas divergências >= +1.5% vs Pinnacle no-vig.")
        return
    if "game_start_utc" not in df.columns:
        print(f"Aguardando próxima rodada do PC para arquivar v1 ({len(df)} linhas antigas) e iniciar v2 realista.")
        return

    n_ord = int((df["status"] == "PINN_ORDER").sum())
    n_fil = int((df["status"] == "PINN_FILLED").sum())
    n_exp = int(df["status"].isin(["PINN_EXPIRED", "PINN_EXPIRED_DONE"]).sum())
    setl_m = df[df["status"].isin(["PINN_WIN", "PINN_LOSS"])].copy()
    done_all = df[df["status"].isin(["PINN_WIN", "PINN_LOSS", "PINN_EXPIRED_DONE"])].copy()
    denom = len(setl_m) + n_fil + n_exp
    fill_rate = ((len(setl_m) + n_fil) / denom * 100.0) if denom > 0 else 0.0
    n_adv = int(pd.to_numeric(df.get("adverse_flag", 0), errors="coerce").fillna(0).sum())

    print(
        f"Sinais: {len(df)} ({df['event'].nunique()} jogos) | Ordens: {n_ord} aguardando | "
        f"{n_fil} preenchidas | {len(setl_m)} liquidadas Maker | {n_exp} expiradas s/ fill "
        f"(FillRate: {fill_rate:.1f}% | Adverse: {n_adv})"
    )
    if not setl_m.empty:
        y = pd.to_numeric(setl_m["outcome_win"], errors="coerce").fillna(0.0)
        pnl_m = pd.to_numeric(setl_m["pnl_per_usd"], errors="coerce").fillna(0.0)
        clv = pd.to_numeric(setl_m["clv_pp"], errors="coerce").dropna()
        clv_s = f"{clv.mean():>+6.2f}" if not clv.empty else "  --"
        print(f"  [Maker Preenchidas N={len(setl_m)}] Win%: {y.mean()*100:.1f}% | CLV(mid): {clv_s} pp | ROI/$1: {pnl_m.mean()*100:+.1f}%")
    if not done_all.empty:
        y_all = pd.to_numeric(done_all["outcome_win"], errors="coerce").fillna(0.0)
        p_poly = pd.to_numeric(done_all["entry_mid"], errors="coerce").fillna(0.5)
        p_pinn = pd.to_numeric(done_all["pinn_fair_p_pct"], errors="coerce").fillna(50.0) / 100.0
        pnl_t = pd.to_numeric(done_all["taker_pnl_per_usd"], errors="coerce").fillna(0.0)
        print(
            f"  [Todos Resolvidos  N={len(done_all)}] ROI Taker(VWAP+fee): {pnl_t.mean()*100:+.1f}% | "
            f"BrierPinn: {((p_pinn-y_all)**2).mean():.4f} vs BrierPoly: {((p_poly-y_all)**2).mean():.4f}"
        )
