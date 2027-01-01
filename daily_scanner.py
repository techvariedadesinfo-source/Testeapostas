"""Sports EV Lab — Unified Real-World Daily Scanner (Production Paper/Live Tool).

Built strictly from empirical findings across:
  - 5,525 real football matches vs Pinnacle closing odds
  - 159 real Polymarket CLOB order books across 13 sports & esports
  - 17,900 real NBA player boxscores

Real-world safeguards enforced automatically:
  1. Futebol (Polymarket Dixon-Coles Poisson Inversion, rho = -0.08):
       - Requires >= 6 liquid full-match anchors (blocks live/in-progress games).
       - Excludes 1st/2nd half, corners, cards, exact scores, and single-team totals.
       - CLOB spread <= 0.03 and ask depth >= $50 within 2c.
       - Balanced price band 0.22 - 0.78 (avoids longshot DD explosions).
       - Conservative 1.0 pp model-error haircut subtracted BEFORE computing EV.
       - Maker 0% fee pricing (or Taker VWAP + exact C * 0.05 * p * (1 - p) fee).
       - Blocks EV > +25% as FLAG_NEWS_CHECK (injury/adverse-selection guard).
  2. Bankroll & Risk Engine ($100 default):
       - 1/4 Kelly on haircutted probability, capped at 2.5% ($2.50) per order.
       - Daily exposure cap: 7.5% ($7.50, max 3 orders/day).
       - Automatic Stop-Drawdown pause at -20% ($80.00).
  3. Idempotent paper-trade logging to data/paper_trades.csv.
  4. NBA Player Rebounds watchlist (v2 Ridge+Poisson) for manual .bet.br odds check.

Usage:
  python daily_scanner.py           # Run live scan & append new signals to ledger
  python daily_scanner.py --status  # Print bankroll, PnL, ROI, DD & stop status
"""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
import argparse
import csv
import json
import math
import re
import shutil
import threading
import time
import warnings

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from scipy.optimize import minimize
from scipy.stats import nbinom, norm, poisson, t as student_t
from sklearn.linear_model import PoissonRegressor, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pinnacle_bridge import (
    PINN_SHADOW_PATH,
    compute_taker_eff_px,
    ensure_pinn_shadow,
    print_pinn_summary,
    scan_pinnacle_shadow,
    update_and_settle_pinn_shadow,
)

warnings.filterwarnings("ignore")

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
ARCHIVE_DIR = DATA_DIR / "archive_v1"
OUT_DIR = ROOT / "results"
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)
LEDGER_PATH = DATA_DIR / "paper_trades_v3.csv"
SHADOW_PATH = DATA_DIR / "shadow_log.csv"

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; SportsEVLab/3.6)"}

_THREAD_LOCAL = threading.local()


def _http_session() -> requests.Session:
    """Thread-local keep-alive Session so TLS connections are reused across calls (no quality loss)."""
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update(HEADERS)
        adapter = HTTPAdapter(pool_connections=32, pool_maxsize=32)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        _THREAD_LOCAL.session = sess
    return sess


# === REAL-WORLD RISK PARAMETERS ===
GROSS_DEPOSIT_USD = 100.0
FX_ONRAMP_DRAG_PCT = 4.0      # Realistic BRL -> USDC + network/swap drag (4% on $100)
START_BANKROLL = round(GROSS_DEPOSIT_USD * (1.0 - FX_ONRAMP_DRAG_PCT / 100.0), 2)  # $96.00 net
STOP_DD_PCT = 20.0            # Pause new entries if net bankroll drops >= 20% from peak
MAX_BET_PCT = 0.025           # Max 2.5% per order
MAX_DAILY_PCT = 0.075         # Max 7.5% total exposure per day (open + filled)
MAX_DAILY_ORDERS = 3
MAX_TOTAL_EXPOSURE_PCT = 0.15 # Global cap across ALL days (OPEN_ORDER + PENDING)
MAX_TOTAL_OPEN_ORDERS = 6     # Max simultaneous active positions across ALL days
MAX_ORDERS_PER_EVENT = 1      # Never stack correlated spreads on the same match (protects DD)
KELLY_FRACTION = 0.25
SPORTS_TAKER_COEFF = 0.05

MIN_ANCHORS = 6
MAX_SPREAD = 0.03
MIN_DEPTH_2C_USD = 50.0
MIN_PRICE = 0.32              # Blocks high-variance lottery longshot tail bias
MAX_PRICE = 0.78
MAX_ABS_SPREAD_LINE = 1.5     # Blocks stretched spreads (-2.5, -3.5) where Poisson tail error spikes
PROB_HAIRCUT = 0.010          # Subtract 1.0 pp from model fair prob before EV calc!
MIN_EV_MAKER_ADJ = 0.03       # >= +3% AFTER 1.0 pp haircut
MIN_EV_TAKER_ADJ = 0.02       # >= +2% AFTER 1.0 pp haircut + exact fee
MAX_SANITY_EV = 0.25          # > +25% flagged as FLAG_NEWS_CHECK
ADVERSE_DROP_THRESHOLD = 0.04 # Pre-kickoff ask dropping >= 4c past limit signals lineup/news adverse selection

DIXON_COLES_RHO = -0.08
MAX_GOALS = 9

LEDGER_COLS = [
    "date_utc", "game_start_utc", "venue", "sport", "event", "pick", "mode",
    "entry_mid", "exec_price", "eff_odd", "fair_p_pct", "adj_p_pct", "ev_adj_pct",
    "stake_usd", "shares", "depth_2c_usd", "spread", "market_id", "token_id",
    "closing_price", "clv_pp", "adverse_flag", "status", "pnl_usd",
]

SHADOW_COLS = [
    "date_utc", "game_start_utc", "sport", "event", "pick", "market_kind", "line",
    "entry_bid", "entry_mid", "entry_ask", "exec_price", "taker_eff_px",
    "fair_p_pct", "adj_p_pct", "ev_adj_pct", "ev_taker_pct", "blocked_by",
    "depth_2c_usd", "spread", "market_id", "token_id", "adverse_flag",
    "status", "outcome_win", "pnl_per_usd", "taker_pnl_per_usd",
    "closing_price", "clv_pp", "clv_exec_pp",
    "p_model_b_pct", "p_model_c_pct", "p_model_d_pct",
    "model_b_name", "model_c_name", "model_d_name",
]


def _extract_game_start(m: dict, ev: dict | None = None) -> str:
    """Extract true match kickoff UTC timestamp (never event creation startDate)."""
    return str(m.get("gameStartTime") or (ev.get("startTime") if ev else "") or m.get("endDate") or "")


def _is_pre_kickoff_str(game_start_utc: str, buffer_minutes: float = 2.0) -> bool:
    """Return True strictly before kickoff - buffer_minutes (enforces GTD order cancel before in-play)."""
    if not game_start_utc or str(game_start_utc).strip().lower() in ("", "nan", "none"):
        return True
    try:
        ts = pd.to_datetime(game_start_utc, utc=True)
        now = pd.Timestamp.now(tz="UTC")
        return bool(ts > now + pd.Timedelta(minutes=buffer_minutes))
    except Exception:
        return True


def ensure_ledger(allow_v2_reset: bool = False):
    if not LEDGER_PATH.exists():
        with open(LEDGER_PATH, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(LEDGER_COLS)
        return
    if allow_v2_reset:
        try:
            cols = list(pd.read_csv(LEDGER_PATH, nrows=0).columns)
        except Exception:
            cols = []
        if "game_start_utc" not in cols:
            ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
            shutil.copy2(LEDGER_PATH, ARCHIVE_DIR / "paper_trades_v3_v1.csv")
            with open(LEDGER_PATH, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(LEDGER_COLS)


def ensure_shadow_log(allow_v2_reset: bool = False):
    if not SHADOW_PATH.exists():
        with open(SHADOW_PATH, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(SHADOW_COLS)
        return
    if allow_v2_reset:
        try:
            cols = list(pd.read_csv(SHADOW_PATH, nrows=0).columns)
        except Exception:
            cols = []
        if "game_start_utc" not in cols:
            ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
            shutil.copy2(SHADOW_PATH, ARCHIVE_DIR / "shadow_log_v1.csv")
            with open(SHADOW_PATH, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(SHADOW_COLS)


def ensure_v2_realistic_reset():
    """One-time archive of v1 logs to data/archive_v1/ and clean reset to v2 realistic schema."""
    ensure_ledger(allow_v2_reset=True)
    ensure_shadow_log(allow_v2_reset=True)
    ensure_pinn_shadow(allow_v2_reset=True)


def send_telegram(msg: str):
    """Optional Telegram notification (enabled automatically if GitHub Secrets are set)."""
    import os
    tok = os.environ.get("TELEGRAM_TOKEN", "").strip()
    cid = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not tok or not cid:
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{tok}/sendMessage",
            json={"chat_id": cid, "text": msg, "disable_web_page_preview": True},
            timeout=8,
        )
    except Exception:
        pass


def check_open_maker_orders(live_books: dict | None = None) -> tuple[int, int, int]:
    """Queue-conservative pre-kickoff Maker fill check with strict GTD cancel at kickoff - 2 min.

    Rules:
      - NEVER fill in-play: once now >= game_start_utc - 2 min, cancel any remaining OPEN_ORDER as EXPIRED_UNFILLED.
      - Strictly pre-kickoff: fill OPEN_ORDER -> PENDING only if live_ask <= exec_price OR live_bid < exec_price.
      - If filled while live_ask <= exec_price - 0.04, mark adverse_flag = 1 (pre-match lineup/injury news).
      - Update honest mid-to-mid CLV (closing_mid - entry_mid) while pre-kickoff.
    """
    ensure_ledger(allow_v2_reset=True)
    df = pd.read_csv(LEDGER_PATH)
    if df.empty or "status" not in df.columns:
        return 0, 0, 0

    live_books = live_books or {}
    filled = 0
    expired = 0
    adverse = 0
    changed = 0

    # Collect tokens for pre-kickoff active orders not yet in live_books
    active_mask = df["status"].astype(str).isin(["OPEN_ORDER", "PENDING"])
    missing_tids = []
    for idx, row in df[active_mask].iterrows():
        g_start = str(row.get("game_start_utc", "") or "")
        if _is_pre_kickoff_str(g_start, buffer_minutes=2.0):
            tid = str(row.get("token_id", "")).strip()
            if tid and tid.lower() != "nan" and tid not in live_books:
                missing_tids.append(tid)

    books = dict(live_books)
    if missing_tids:
        uniq = sorted(set(missing_tids))
        with ThreadPoolExecutor(max_workers=12) as ex:
            for tid, bk in zip(uniq, ex.map(fetch_book, uniq)):
                if bk:
                    books[tid] = bk

    for idx, row in df[active_mask].iterrows():
        st_cur = str(row.get("status", ""))
        g_start = str(row.get("game_start_utc", "") or "")
        exec_px = float(row["exec_price"])
        e_mid = float(row["entry_mid"]) if pd.notna(row.get("entry_mid")) and str(row.get("entry_mid")) != "" else exec_px

        if not _is_pre_kickoff_str(g_start, buffer_minutes=2.0):
            if st_cur == "OPEN_ORDER":
                df.at[idx, "status"] = "EXPIRED_UNFILLED"
                df.at[idx, "pnl_usd"] = 0.0
                expired += 1
                changed += 1
            continue

        # Pre-kickoff: check if market closed early
        mid_id = str(row.get("market_id", "")).strip()
        if st_cur == "OPEN_ORDER" and mid_id and mid_id.lower() != "nan":
            try:
                rm = _http_session().get(f"https://gamma-api.polymarket.com/markets/{mid_id}", timeout=6)
                if rm.status_code == 200 and rm.json().get("closed"):
                    df.at[idx, "status"] = "EXPIRED_UNFILLED"
                    df.at[idx, "pnl_usd"] = 0.0
                    expired += 1
                    changed += 1
                    continue
            except Exception:
                pass

        tid = str(row.get("token_id", "")).strip()
        bk = books.get(tid)
        if not bk:
            continue
        df.at[idx, "closing_price"] = round(float(bk["mid"]), 4)
        df.at[idx, "clv_pp"] = round((float(bk["mid"]) - e_mid) * 100.0, 2)
        changed += 1

        if st_cur == "OPEN_ORDER":
            if bk["ask"] <= exec_px + 1e-9 or bk["bid"] < exec_px - 1e-9:
                df.at[idx, "status"] = "PENDING"
                filled += 1
                if bk["ask"] <= exec_px - ADVERSE_DROP_THRESHOLD:
                    df.at[idx, "adverse_flag"] = 1
                    adverse += 1
                    send_telegram(f"FILLED (ADVERSE ⚠️) {row['event']} | {row['pick']} @ {exec_px:.2f} (ask pré-jogo caiu p/ {bk['ask']:.2f})")
                else:
                    send_telegram(f"FILLED ✅ {row['event']} | {row['pick']} @ {exec_px:.2f}")

    if changed > 0:
        df.to_csv(LEDGER_PATH, index=False)
    return filled, expired, adverse


def auto_settle_pending() -> int:
    """Query Polymarket Gamma API concurrently to settle closed PENDING (filled) markets."""
    ensure_ledger(allow_v2_reset=True)
    df = pd.read_csv(LEDGER_PATH)
    if df.empty or "market_id" not in df.columns:
        return 0
    pend_mask = df["status"].astype(str) == "PENDING"
    uniq_mids = sorted({
        str(m).strip() for m in df.loc[pend_mask, "market_id"].tolist()
        if str(m).strip() and str(m).strip().lower() != "nan"
    })
    if not uniq_mids:
        return 0

    def _res(mid: str):
        try:
            r = _http_session().get(f"https://gamma-api.polymarket.com/markets/{mid}", timeout=8)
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
        for mid, res in ex.map(_res, uniq_mids):
            if res is not None:
                res_map[mid] = res

    changed = 0
    for idx, row in df[pend_mask].iterrows():
        mid = str(row.get("market_id", "")).strip()
        res = res_map.get(mid)
        if res is None:
            continue
        p_yes, p_no = res
        exec_px = float(row["exec_price"])
        shares = float(row["shares"])
        stake = float(row["stake_usd"])
        if p_yes >= 0.99 and p_no <= 0.01:
            df.at[idx, "status"] = "WIN"
            pnl = round(shares * (1.0 - exec_px), 2)
            df.at[idx, "pnl_usd"] = pnl
            changed += 1
            send_telegram(f"WIN ✅ {row['event']} | {row['pick']} | PnL: +${pnl:.2f}")
        elif p_yes <= 0.01 and p_no >= 0.99:
            df.at[idx, "status"] = "LOSS"
            pnl = round(-stake, 2)
            df.at[idx, "pnl_usd"] = pnl
            changed += 1
            send_telegram(f"LOSS ❌ {row['event']} | {row['pick']} | PnL: -${abs(pnl):.2f}")

    if changed > 0:
        df.to_csv(LEDGER_PATH, index=False)
    return changed


def update_and_settle_shadow(clv_mids: dict | None = None, live_books: dict | None = None) -> tuple[int, int, int, int]:
    """Realistic shadow lifecycle:
      1. SHADOW_ORDER -> SHADOW_FILLED strictly pre-kickoff when CLOB crosses our Maker limit.
      2. SHADOW_ORDER -> SHADOW_EXPIRED at kickoff - 2 min (GTD cancel, zero in-play fills, Maker PnL = $0).
      3. Honest mid-to-mid CLV (closing_mid - entry_mid) updated strictly pre-kickoff.
      4. Closed markets resolve SHADOW_FILLED -> SHADOW_WIN/LOSS (Maker PnL) and SHADOW_EXPIRED -> SHADOW_EXPIRED_DONE
         (Maker PnL = $0, while recording outcome_win and taker_pnl_per_usd for unbiased Brier & Taker comparison).
    Returns (newly_settled_maker, active_orders_or_filled, settled_maker_total, clv_updated_count)."""
    ensure_shadow_log(allow_v2_reset=True)
    df = pd.read_csv(SHADOW_PATH)
    if df.empty or "market_id" not in df.columns:
        return 0, 0, 0, 0

    live_books = live_books or {}
    changed = 0
    clv_updated = 0

    # 1. Pre-kickoff CLOB fill check & GTD kickoff cancel
    pre_mask = df["status"].astype(str).isin(["SHADOW_ORDER", "SHADOW_FILLED"])
    missing_tids = []
    for idx, row in df[pre_mask].iterrows():
        g_start = str(row.get("game_start_utc", "") or "")
        if not _is_pre_kickoff_str(g_start, buffer_minutes=2.0):
            if str(row["status"]) == "SHADOW_ORDER":
                df.at[idx, "status"] = "SHADOW_EXPIRED"
                df.at[idx, "pnl_per_usd"] = 0.0
                changed += 1
        else:
            tid = str(row.get("token_id", "")).strip()
            if tid and tid.lower() != "nan" and tid not in live_books:
                missing_tids.append(tid)

    books = dict(live_books)
    if missing_tids:
        uniq_tids = sorted(set(missing_tids))
        with ThreadPoolExecutor(max_workers=20) as ex:
            for tid, bk in zip(uniq_tids, ex.map(fetch_book, uniq_tids)):
                if bk:
                    books[tid] = bk

    for idx, row in df[df["status"].astype(str).isin(["SHADOW_ORDER", "SHADOW_FILLED"])].iterrows():
        g_start = str(row.get("game_start_utc", "") or "")
        if not _is_pre_kickoff_str(g_start, buffer_minutes=2.0):
            if str(row["status"]) == "SHADOW_ORDER":
                df.at[idx, "status"] = "SHADOW_EXPIRED"
                df.at[idx, "pnl_per_usd"] = 0.0
                changed += 1
            continue
        tid = str(row.get("token_id", "")).strip()
        bk = books.get(tid)
        mid_px = bk["mid"] if bk else (clv_mids.get(tid) if clv_mids else None)
        exec_px = float(row["exec_price"])
        e_mid = float(row["entry_mid"]) if pd.notna(row.get("entry_mid")) and str(row.get("entry_mid")) != "" else exec_px
        if mid_px is not None and 0.0 < float(mid_px) < 1.0:
            df.at[idx, "closing_price"] = round(float(mid_px), 4)
            df.at[idx, "clv_pp"] = round((float(mid_px) - e_mid) * 100.0, 2)
            df.at[idx, "clv_exec_pp"] = round((float(mid_px) - exec_px) * 100.0, 2)
            clv_updated += 1
            changed += 1
        if str(row["status"]) == "SHADOW_ORDER" and bk is not None:
            if bk["ask"] <= exec_px + 1e-9 or bk["bid"] < exec_px - 1e-9:
                df.at[idx, "status"] = "SHADOW_FILLED"
                if bk["ask"] <= exec_px - ADVERSE_DROP_THRESHOLD:
                    df.at[idx, "adverse_flag"] = 1
                changed += 1

    # 2. Settle closed markets (both SHADOW_FILLED and SHADOW_EXPIRED / early-closed SHADOW_ORDER)
    res_mask = df["status"].astype(str).isin(["SHADOW_FILLED", "SHADOW_EXPIRED", "SHADOW_ORDER"])
    unique_mids = sorted({
        str(m).strip() for m in df.loc[res_mask, "market_id"].tolist()
        if str(m).strip() and str(m).strip().lower() != "nan"
    })
    settled_maker_now = 0
    if unique_mids:
        def _fetch_market_resolution(mid: str):
            try:
                r = _http_session().get(f"https://gamma-api.polymarket.com/markets/{mid}", timeout=8)
                if r.status_code != 200:
                    return mid, None
                m = r.json()
                if not m.get("closed"):
                    return mid, None
                prices_raw = m.get("outcomePrices")
                prices = json.loads(prices_raw) if isinstance(prices_raw, str) else (prices_raw or [])
                if len(prices) < 2:
                    return mid, None
                return mid, (float(prices[0]), float(prices[1]))
            except Exception:
                return mid, None

        resolutions = {}
        with ThreadPoolExecutor(max_workers=20) as ex:
            for mid, res in ex.map(_fetch_market_resolution, unique_mids):
                if res is not None:
                    resolutions[mid] = res

        for idx, row in df[res_mask].iterrows():
            mid = str(row.get("market_id", "")).strip()
            res = resolutions.get(mid)
            if res is None:
                continue
            p_yes, p_no = res
            if not ((p_yes >= 0.99 and p_no <= 0.01) or (p_yes <= 0.01 and p_no >= 0.99)):
                continue
            won = 1 if p_yes >= 0.99 else 0
            exec_px = float(row["exec_price"])
            tk_px = float(row["taker_eff_px"]) if pd.notna(row.get("taker_eff_px")) and str(row.get("taker_eff_px")) != "" else exec_px
            tk_pnl = round((1.0 / tk_px) - 1.0, 4) if (won and tk_px > 0) else -1.0
            df.at[idx, "outcome_win"] = won
            df.at[idx, "taker_pnl_per_usd"] = tk_pnl

            cur_st = str(row["status"])
            if cur_st == "SHADOW_FILLED":
                df.at[idx, "status"] = "SHADOW_WIN" if won else "SHADOW_LOSS"
                df.at[idx, "pnl_per_usd"] = round((1.0 / exec_px) - 1.0, 4) if (won and exec_px > 0) else -1.0
                settled_maker_now += 1
            else:
                df.at[idx, "status"] = "SHADOW_EXPIRED_DONE"
                df.at[idx, "pnl_per_usd"] = 0.0
            changed += 1

    if changed > 0:
        df.to_csv(SHADOW_PATH, index=False)
    n_active = int(df["status"].isin(["SHADOW_ORDER", "SHADOW_FILLED"]).sum())
    n_setl = int(df["status"].isin(["SHADOW_WIN", "SHADOW_LOSS"]).sum())
    return settled_maker_now, n_active, n_setl, clv_updated


def append_shadow_candidates(candidates: list[dict]) -> int:
    """Append unique EV>0% shadow candidates (deduplicated across ALL days by market_id & event|pick)."""
    ensure_shadow_log(allow_v2_reset=True)
    df = pd.read_csv(SHADOW_PATH)
    existing_mids = set()
    existing_ep = set()
    if not df.empty:
        if "market_id" in df.columns:
            existing_mids = {str(x).strip() for x in df["market_id"].tolist() if str(x).strip() and str(x).strip().lower() != "nan"}
        existing_ep = set((df["event"].astype(str) + "|" + df["pick"].astype(str)).tolist())
    added = 0
    rows_to_add = []
    for c in candidates:
        mid_str = str(c.get("market_id", "")).strip()
        ep_key = f"{c['event']}|{c['pick']}"
        if (mid_str and mid_str in existing_mids) or ep_key in existing_ep:
            continue
        if mid_str:
            existing_mids.add(mid_str)
        existing_ep.add(ep_key)
        rows_to_add.append([c.get(col, "") for col in SHADOW_COLS])
        added += 1
    if rows_to_add:
        with open(SHADOW_PATH, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(rows_to_add)
    return added


def _simulate_single_100_portfolio(
    rows_df: pd.DataFrame,
    name: str,
    px_col: str = "exec_price",
    p_adj_col: str = "adj_p_pct",
    ev_col: str = "ev_adj_pct",
    min_ev_pct: float = 3.0,
    win_status: str = "SHADOW_WIN",
    loss_status: str = "SHADOW_LOSS",
    filled_status: str = "SHADOW_FILLED",
    order_status: str = "SHADOW_ORDER",
    exp_statuses: tuple[str, ...] = ("SHADOW_EXPIRED", "SHADOW_EXPIRED_DONE"),
    is_football: bool = False,
    execution_mode: str = "MAKER",
) -> dict:
    """Simulate a dedicated $100 gross ($96.00 net -4% FX) realistic paper bankroll:
      - Band 0.32 <= px <= 0.78, EV >= min_ev_pct, |spread| <= 1.5 (football), max 1 order per fixture
      - 1/4 Kelly capped at 2.5% ($2.40), >= 5.0 shares minimum, Stop-DD 20%
      - MAKER mode: counts ONLY real pre-kickoff CLOB fills; unfilled expire at kickoff ($0 PnL)
      - TAKER mode: instant 100% fill at real CLOB ask VWAP + Polymarket 5%*p*(1-p) sports fee
    """
    res = {
        "test": name, "mode": execution_mode, "start_net": START_BANKROLL, "bankroll": START_BANKROLL,
        "pnl_maker_usd": 0.0, "pnl_taker_usd": 0.0, "staked_filled_usd": 0.0,
        "roi_maker_pct": 0.0, "max_dd_pct": 0.0,
        "orders_total": 0, "open_orders": 0, "filled_pending": 0,
        "settled_fills": 0, "wins": 0, "losses": 0, "expired_unfilled": 0,
        "fill_rate_pct": 0.0, "adverse_fills": 0,
    }
    if rows_df.empty or "game_start_utc" not in rows_df.columns:
        return res

    d = rows_df.copy()
    d["_px"] = pd.to_numeric(d[px_col], errors="coerce").fillna(0.0)
    d["_ev"] = pd.to_numeric(d[ev_col], errors="coerce").fillna(0.0)
    d["_padj"] = pd.to_numeric(d[p_adj_col], errors="coerce").fillna(0.0) / 100.0
    d["_line"] = pd.to_numeric(d.get("line", 0.0), errors="coerce").fillna(0.0)

    mask = (d["_px"] >= MIN_PRICE) & (d["_px"] <= MAX_PRICE) & (d["_ev"] >= min_ev_pct) & (d["_ev"] <= MAX_SANITY_EV * 100.0)
    if is_football and "market_kind" in d.columns:
        sp_mask = d["market_kind"].astype(str).isin(["home_spread", "away_spread"])
        mask = mask & (~sp_mask | (d["_line"].abs() <= MAX_ABS_SPREAD_LINE))
    d = d[mask].copy()
    if d.empty:
        return res

    # Strict max 1 bet per fixture (kickoff_day|event), picking highest EV signal on that fixture
    d["_kday"] = d["game_start_utc"].astype(str).str.slice(0, 10)
    d["_fix"] = np.where(d["_kday"].str.len() == 10, d["_kday"] + "|" + d["event"].astype(str), d["date_utc"].astype(str) + "|" + d["event"].astype(str))
    d = d.sort_values("_ev", ascending=False).drop_duplicates(subset=["_fix"], keep="first").sort_values("date_utc")

    bank = START_BANKROLL
    peak = START_BANKROLL
    max_dd = 0.0

    for _, r in d.iterrows():
        cur_dd = ((peak - bank) / peak * 100.0) if peak > 0 else 0.0
        if cur_dd >= STOP_DD_PCT:
            break
        px = float(r["_px"])
        padj = float(r["_padj"])
        b_net = (1.0 / px) - 1.0
        fk = (b_net * padj - (1.0 - padj)) / b_net if b_net > 0 else 0.0
        raw_stake = min(bank * MAX_BET_PCT, max(0.0, bank * fk * KELLY_FRACTION))
        if (5.0 * px) > bank * 0.035 or raw_stake <= 0:
            continue
        shares = max(5.0, round(raw_stake / px, 1))
        stake = round(shares * px, 2)

        st_val = str(r.get("status", ""))
        res["orders_total"] += 1
        adv = 1 if str(r.get("adverse_flag", "0")) in ("1", "1.0") else 0

        tk_mult = pd.to_numeric(r.get("taker_pnl_per_usd"), errors="coerce")
        if pd.notna(tk_mult):
            res["pnl_taker_usd"] = round(res["pnl_taker_usd"] + stake * float(tk_mult), 2)

        if execution_mode == "TAKER":
            # Taker fills 100% instantly at entry ask VWAP + fee; resolves whenever outcome_win is known
            y_val = pd.to_numeric(r.get("outcome_win"), errors="coerce")
            if pd.isna(y_val):
                res["filled_pending"] += 1
            else:
                res["settled_fills"] += 1
                res["staked_filled_usd"] = round(res["staked_filled_usd"] + stake, 2)
                if int(y_val) == 1:
                    pnl = round(shares * (1.0 - px), 2)
                    res["wins"] += 1
                else:
                    pnl = round(-stake, 2)
                    res["losses"] += 1
                bank = round(bank + pnl, 2)
                if bank > peak:
                    peak = bank
                dd = ((peak - bank) / peak * 100.0) if peak > 0 else 0.0
                if dd > max_dd:
                    max_dd = dd
            continue

        if st_val == order_status:
            res["open_orders"] += 1
        elif st_val == filled_status:
            res["filled_pending"] += 1
            res["adverse_fills"] += adv
        elif st_val in exp_statuses:
            res["expired_unfilled"] += 1
        elif st_val in (win_status, loss_status):
            res["settled_fills"] += 1
            res["adverse_fills"] += adv
            res["staked_filled_usd"] = round(res["staked_filled_usd"] + stake, 2)
            if st_val == win_status:
                pnl = round(shares * (1.0 - px), 2)
                res["wins"] += 1
            else:
                pnl = round(-stake, 2)
                res["losses"] += 1
            bank = round(bank + pnl, 2)
            if bank > peak:
                peak = bank
            dd = ((peak - bank) / peak * 100.0) if peak > 0 else 0.0
            if dd > max_dd:
                max_dd = dd

    res["bankroll"] = round(bank, 2)
    res["pnl_maker_usd"] = round(bank - START_BANKROLL, 2)
    res["max_dd_pct"] = round(max_dd, 2)
    if res["staked_filled_usd"] > 0:
        res["roi_maker_pct"] = round(res["pnl_maker_usd"] / res["staked_filled_usd"] * 100.0, 2)
    if execution_mode == "TAKER":
        res["fill_rate_pct"] = 100.0 if (res["settled_fills"] + res["filled_pending"]) > 0 else 0.0
    else:
        denom = res["settled_fills"] + res["filled_pending"] + res["expired_unfilled"]
        if denom > 0:
            res["fill_rate_pct"] = round((res["settled_fills"] + res["filled_pending"]) / denom * 100.0, 1)
    return res


def simulate_and_print_ab_portfolios(print_out: bool = True) -> list[dict]:
    """Simulate unbiased $100 ($96.00 net) realistic paper bankrolls for ALL 6 model variants per sport:
      A (base), B, C, D, E:Consenso (min(A..D)), and F:Shrinkage Bayesiano (65% mean(A..D) + 35% entry_mid).
    """
    ensure_shadow_log(allow_v2_reset=False)
    sh = pd.read_csv(SHADOW_PATH)
    if sh.empty or "game_start_utc" not in sh.columns or "p_model_b_pct" not in sh.columns:
        return []

    sport_groups = [
        ("Futebol", "Football", True),
        ("NBA", "NBA", False),
        ("NCAAB", "NCAAB", False),
        ("NHL", "NHL", False),
        ("NFL", "NFL", False),
        ("CFB", "CFB", False),
        ("MLB", "MLB", False),
    ]
    all_ab_ports = []
    for sp_lbl, prefix, is_fb in sport_groups:
        sub = sh[sh["sport"].astype(str).str.startswith(prefix)].copy()
        if sub.empty:
            continue
        pa = pd.to_numeric(sub["fair_p_pct"], errors="coerce")
        pb = pd.to_numeric(sub["p_model_b_pct"], errors="coerce")
        pc = pd.to_numeric(sub["p_model_c_pct"], errors="coerce")
        pd_s = pd.to_numeric(sub["p_model_d_pct"], errors="coerce")
        pmid = pd.to_numeric(sub["entry_mid"], errors="coerce").fillna(0.5) * 100.0
        px = pd.to_numeric(sub["exec_price"], errors="coerce").replace(0, np.nan)

        nb = str(sub["model_b_name"].dropna().iloc[0]) if sub["model_b_name"].dropna().any() else "B"
        nc = str(sub["model_c_name"].dropna().iloc[0]) if sub["model_c_name"].dropna().any() else "C"
        nd = str(sub["model_d_name"].dropna().iloc[0]) if sub["model_d_name"].dropna().any() else "D"

        p_cons = pd.concat([pa, pb, pc, pd_s], axis=1).min(axis=1)
        p_mean = pd.concat([pa, pb, pc, pd_s], axis=1).mean(axis=1)
        p_shrk = 0.65 * p_mean + 0.35 * pmid

        variants = [
            (f"{sp_lbl} | A(base)", pa, True),
            (f"{sp_lbl} | B:{nb}", pb, True),
            (f"{sp_lbl} | C:{nc}", pc, True),
            (f"{sp_lbl} | D:{nd}", pd_s, True),
            (f"{sp_lbl} | E:Consenso", p_cons, True),
            (f"{sp_lbl} | F:Shrink65", p_shrk, False),  # Already shrunk 35% toward market mid prior
        ]
        for v_name, p_series, apply_hc in variants:
            v_df = sub.copy()
            hc = (PROB_HAIRCUT * 100.0) if apply_hc else 0.0
            v_df["_v_padj"] = (p_series - hc).clip(lower=1.0)
            v_df["_v_ev"] = ((v_df["_v_padj"] / 100.0) / px - 1.0) * 100.0
            p_res = _simulate_single_100_portfolio(
                v_df, v_name, px_col="exec_price", p_adj_col="_v_padj", ev_col="_v_ev",
                min_ev_pct=3.0, is_football=is_fb,
            )
            p_res["sport"] = sp_lbl
            all_ab_ports.append(p_res)

    if print_out and all_ab_ports:
        print("\n=== Matriz Sem Viés: Bancas de $100 ($96 líq.) por Variante A/B/C/D/Consenso/Shrinkage ===")
        print(f"  {'Esporte | Variante':<25} {'Ord':>3} {'Fill':>4} {'Exp':>3} {'Fill%':>6} {'W/L':>5} {'Giro($)':>8} {'PnL($)':>8} {'Banca($)':>9} {'Taker($)':>9}")
        for p in all_ab_ports:
            if p["orders_total"] == 0:
                continue
            wl = f"{p['wins']}/{p['losses']}"
            filled_tot = p["settled_fills"] + p["filled_pending"]
            print(
                f"  {p['test']:<25} {p['orders_total']:>3} {filled_tot:>4} {p['expired_unfilled']:>3} "
                f"{p['fill_rate_pct']:>5.1f}% {wl:>5} ${p['staked_filled_usd']:>7.2f} "
                f"${p['pnl_maker_usd']:>+7.2f} ${p['bankroll']:>8.2f} ${p['pnl_taker_usd']:>+7.2f}"
            )
    return all_ab_ports


def simulate_and_print_paper_portfolios(print_out: bool = True) -> list[dict]:
    """Build 11 isolated $100 ($96.00 net -4% FX) realistic paper portfolios (7 sports + 4 Pinnacle tests)."""
    ensure_ledger(allow_v2_reset=False)
    ensure_shadow_log(allow_v2_reset=False)
    ensure_pinn_shadow(allow_v2_reset=False)

    sh = pd.read_csv(SHADOW_PATH)
    pinn = pd.read_csv(PINN_SHADOW_PATH)
    st_main = read_bankroll_state()
    led = pd.read_csv(LEDGER_PATH)

    fb_staked = 0.0
    fb_wins, fb_losses = 0, 0
    if not led.empty and "status" in led.columns:
        ls = led[led["status"].isin(["WIN", "LOSS"])]
        fb_staked = round(float(pd.to_numeric(ls["stake_usd"], errors="coerce").fillna(0.0).sum()), 2)
        fb_wins = int((ls["status"] == "WIN").sum())
        fb_losses = int((ls["status"] == "LOSS").sum())

    portfolios = [{
        "test": "1. Futebol (Dixon-Coles)",
        "mode": "MAKER",
        "start_net": START_BANKROLL,
        "bankroll": st_main["bankroll"],
        "pnl_maker_usd": round(st_main["bankroll"] - START_BANKROLL, 2),
        "pnl_taker_usd": None,
        "staked_filled_usd": fb_staked,
        "roi_maker_pct": st_main["roi_pct"],
        "max_dd_pct": st_main["max_dd_pct"],
        "orders_total": st_main["n_open"] + st_main["n_pending"] + st_main["n_settled"] + st_main["n_expired"],
        "open_orders": st_main["n_open"],
        "filled_pending": st_main["n_pending"],
        "settled_fills": st_main["n_settled"],
        "wins": fb_wins,
        "losses": fb_losses,
        "expired_unfilled": st_main["n_expired"],
        "fill_rate_pct": st_main["fill_rate_pct"],
        "adverse_fills": st_main["n_adverse"],
    }]

    sport_specs = [
        ("2. NBA (Student-t)", "NBA"),
        ("3. NCAAB (Student-t 40m)", "NCAAB"),
        ("4. NHL (OT-Shift)", "NHL"),
        ("5. NFL (Key-Numbers)", "NFL"),
        ("6. CFB (Key-Numbers)", "CFB"),
        ("7. MLB (NegBin)", "MLB"),
    ]
    for label, prefix in sport_specs:
        sub = sh[sh["sport"].astype(str).str.startswith(prefix)] if (not sh.empty and "sport" in sh.columns) else pd.DataFrame()
        portfolios.append(_simulate_single_100_portfolio(sub, label, min_ev_pct=3.0))

    pinn_fb = pinn[pinn["sport"].astype(str).str.startswith("Football")] if (not pinn.empty and "sport" in pinn.columns) else pd.DataFrame()
    pinn_bk = pinn[pinn["sport"].astype(str).str.startswith(("NBA", "NCAAB"))] if (not pinn.empty and "sport" in pinn.columns) else pd.DataFrame()
    pinn_kw = dict(
        px_col="poly_exec_px", p_adj_col="pinn_fair_p_pct", ev_col="ev_pct",
        win_status="PINN_WIN", loss_status="PINN_LOSS", filled_status="PINN_FILLED",
        order_status="PINN_ORDER", exp_statuses=("PINN_EXPIRED", "PINN_EXPIRED_DONE"),
    )
    portfolios.append(_simulate_single_100_portfolio(pinn_fb, "8. Pinnacle Futebol (EV>=2%)", min_ev_pct=2.0, is_football=True, **pinn_kw))
    portfolios.append(_simulate_single_100_portfolio(pinn_bk, "9. Pinnacle Basquete (EV>=2%)", min_ev_pct=2.0, **pinn_kw))
    portfolios.append(_simulate_single_100_portfolio(pinn, "10. Pinnacle Seletivo (EV>=4%)", min_ev_pct=4.0, **pinn_kw))
    portfolios.append(
        _simulate_single_100_portfolio(
            pinn, "11. Pinnacle Taker (EV>=1.5%)",
            px_col="taker_eff_px", p_adj_col="pinn_fair_p_pct", ev_col="ev_taker_pct",
            min_ev_pct=1.5, win_status="PINN_WIN", loss_status="PINN_LOSS",
            filled_status="PINN_FILLED", order_status="PINN_ORDER",
            exp_statuses=("PINN_EXPIRED", "PINN_EXPIRED_DONE"), execution_mode="TAKER",
        )
    )

    if print_out:
        print("\n=== Bancas Paper Realistas Isoladas ($100 bruto -> $96.00 líq. -4% FX cada | 1/jogo | Fill real) ===")
        print(f"  {'Teste ($100 cada)':<31} {'Ord':>3} {'Fill':>4} {'Exp':>3} {'Fill%':>6} {'W/L':>5} {'Adv':>3} {'Giro($)':>8} {'PnL($)':>8} {'Banca($)':>9} {'MaxDD':>6} {'Taker($)':>9}")
        for p in portfolios:
            wl = f"{p['wins']}/{p['losses']}"
            filled_tot = p["settled_fills"] + p["filled_pending"]
            tk_s = f"${p['pnl_taker_usd']:>+7.2f}" if p["pnl_taker_usd"] is not None else f"{'--':>8}"
            print(
                f"  {p['test']:<31} {p['orders_total']:>3} {filled_tot:>4} {p['expired_unfilled']:>3} "
                f"{p['fill_rate_pct']:>5.1f}% {wl:>5} {p['adverse_fills']:>3} "
                f"${p['staked_filled_usd']:>7.2f} ${p['pnl_maker_usd']:>+7.2f} "
                f"${p['bankroll']:>8.2f} {p['max_dd_pct']:>5.1f}% {tk_s:>9}"
            )
    return portfolios


def print_shadow_summary():
    """Print realistic calibration breakdown of shadow_log.csv (separating real Maker fills vs Taker/Brier)."""
    ensure_shadow_log(allow_v2_reset=False)
    df = pd.read_csv(SHADOW_PATH)
    print(f"\n=== Shadow Calibration Log — Paper Realista ({SHADOW_PATH.name}) ===")
    if df.empty:
        print("Ledger zerado (v2 realista) — aguardando novos sinais pré-jogo.")
        return
    if "game_start_utc" not in df.columns:
        print(f"Aguardando próxima rodada do PC para arquivar v1 ({len(df)} linhas antigas) e iniciar v2 realista.")
        return

    n_ord = int((df["status"] == "SHADOW_ORDER").sum())
    n_fil = int((df["status"] == "SHADOW_FILLED").sum())
    n_exp = int(df["status"].isin(["SHADOW_EXPIRED", "SHADOW_EXPIRED_DONE"]).sum())
    setl_m = df[df["status"].isin(["SHADOW_WIN", "SHADOW_LOSS"])].copy()
    done_all = df[df["status"].isin(["SHADOW_WIN", "SHADOW_LOSS", "SHADOW_EXPIRED_DONE"])].copy()
    n_games_all = int(df["event"].nunique()) if "event" in df.columns else 0
    n_games_done = int(done_all["event"].nunique()) if not done_all.empty and "event" in done_all.columns else 0
    denom = len(setl_m) + n_fil + n_exp
    fill_rate = ((len(setl_m) + n_fil) / denom * 100.0) if denom > 0 else 0.0

    print(
        f"Total: {len(df)} sinais ({n_games_all} jogos únicos) | {n_ord} ordens | {n_fil} preenchidas | "
        f"{len(setl_m)} liquidadas Maker | {n_exp} expiradas s/ fill (FillRate: {fill_rate:.1f}% | Resolvidos: {n_games_done} jogos)"
    )
    if done_all.empty:
        buckets = df["blocked_by"].fillna("PASS").value_counts().head(10)
        print("Por filtro (aguardando encerramento dos jogos):")
        for b, cnt in buckets.items():
            print(f"  {str(b):<26} {cnt:>4} sinais")
        return

    done_all["y"] = pd.to_numeric(done_all["outcome_win"], errors="coerce").fillna(0.0)
    done_all["mid"] = pd.to_numeric(done_all["entry_mid"], errors="coerce").fillna(0.5)
    done_all["fair_p"] = pd.to_numeric(done_all["fair_p_pct"], errors="coerce").fillna(50.0) / 100.0
    done_all["pnl_m"] = pd.to_numeric(done_all["pnl_per_usd"], errors="coerce").fillna(0.0)
    done_all["pnl_t"] = pd.to_numeric(done_all["taker_pnl_per_usd"], errors="coerce").fillna(0.0)
    done_all["clv_num"] = pd.to_numeric(done_all.get("clv_pp"), errors="coerce")
    done_all["is_fill"] = done_all["status"].isin(["SHADOW_WIN", "SHADOW_LOSS"])

    print(f"  {'Filtro':<24} {'N':>4} {'Fil':>4} {'G':>3} {'CLVpp':>7} {'ROIMkr':>8} {'ROITkr':>8} {'BrierM':>7} {'BrierK':>7}")
    for b, g in done_all.groupby(done_all["blocked_by"].fillna("PASS")):
        gf = g[g["is_fill"]]
        roi_m = (gf["pnl_m"].mean() * 100.0) if not gf.empty else 0.0
        roi_m_s = f"{roi_m:>+7.1f}%" if not gf.empty else f"{'--':>8}"
        roi_t = g["pnl_t"].mean() * 100.0
        bm = ((g["fair_p"] - g["y"]) ** 2).mean()
        bk = ((g["mid"] - g["y"]) ** 2).mean()
        ng = int(g["event"].nunique())
        clv_valid = g["clv_num"].dropna()
        clv_str = f"{clv_valid.mean():>+6.2f}" if not clv_valid.empty else f"{'--':>6}"
        print(f"  {str(b)[:24]:<24} {len(g):>4} {len(gf):>4} {ng:>3} {clv_str:>7} {roi_m_s:>8} {roi_t:>+7.1f}% {bm:>7.4f} {bk:>7.4f}")


def print_ab_scoreboard():
    """Unbiased paired A/B/C/D/E/F scoreboard with game-clustered paired t-stat & p-value vs Market Mid."""
    ensure_shadow_log(allow_v2_reset=False)
    df = pd.read_csv(SHADOW_PATH)
    print(f"\n=== Torneio Estatístico A/B/C/D/E/F Sem Viés ({SHADOW_PATH.name}) ===")
    if df.empty or "p_model_b_pct" not in df.columns or "game_start_utc" not in df.columns:
        print("Aguardando jogos da fase v2 realista liquidarem.")
        return

    def _grp(s: str) -> str:
        s = str(s)
        if s.startswith("Football"):
            return "Futebol"
        for k in ("NCAAB", "NBA", "NHL", "NFL", "CFB", "MLB"):
            if s.startswith(k):
                return k
        return s

    setl = df[df["status"].isin(["SHADOW_WIN", "SHADOW_LOSS", "SHADOW_EXPIRED_DONE"])].copy()
    if setl.empty:
        n_open_ab = int(pd.to_numeric(df["p_model_b_pct"], errors="coerce").notna().sum())
        print(f"Aguardando liquidação ({n_open_ab} sinais abertos possuem previsões A..F).")
        simulate_and_print_ab_portfolios(print_out=True)
        return
    setl["p_b"] = pd.to_numeric(setl["p_model_b_pct"], errors="coerce") / 100.0
    setl["p_c"] = pd.to_numeric(setl["p_model_c_pct"], errors="coerce") / 100.0
    setl["p_d"] = pd.to_numeric(setl["p_model_d_pct"], errors="coerce") / 100.0
    setl = setl.dropna(subset=["p_b", "p_c", "p_d"])
    if setl.empty:
        print("Nenhum jogo liquidado ainda com probabilidades A..F.")
        return

    setl["y"] = pd.to_numeric(setl["outcome_win"], errors="coerce").fillna(0.0)
    setl["p_mkt"] = pd.to_numeric(setl["entry_mid"], errors="coerce").fillna(0.5)
    setl["p_a"] = pd.to_numeric(setl["fair_p_pct"], errors="coerce").fillna(50.0) / 100.0
    setl["p_e"] = setl[["p_a", "p_b", "p_c", "p_d"]].mean(axis=1)
    setl["p_f"] = 0.65 * setl["p_e"] + 0.35 * setl["p_mkt"]
    setl["sp"] = setl["sport"].apply(_grp)

    print(f"  {'Esporte':<8} {'N':>4} {'G':>3} {'MktMid':>7} {'A':>7} {'B':>7} {'C':>7} {'D':>7} {'E:Ens':>7} {'F:Shrk':>7}  {'Melhor':<11} {'t(G)':>6} {'p-val':>6}")
    for sp, g in setl.groupby("sp"):
        b_mkt = float(((g["p_mkt"] - g["y"]) ** 2).mean())
        b_a = float(((g["p_a"] - g["y"]) ** 2).mean())
        b_b = float(((g["p_b"] - g["y"]) ** 2).mean())
        b_c = float(((g["p_c"] - g["y"]) ** 2).mean())
        b_d = float(((g["p_d"] - g["y"]) ** 2).mean())
        b_e = float(((g["p_e"] - g["y"]) ** 2).mean())
        b_f = float(((g["p_f"] - g["y"]) ** 2).mean())
        nb = str(g["model_b_name"].dropna().iloc[0]) if g["model_b_name"].dropna().any() else "B"
        nc = str(g["model_c_name"].dropna().iloc[0]) if g["model_c_name"].dropna().any() else "C"
        nd = str(g["model_d_name"].dropna().iloc[0]) if g["model_d_name"].dropna().any() else "D"
        scores = [
            ("A(base)", b_a, "p_a"), (f"B:{nb}", b_b, "p_b"), (f"C:{nc}", b_c, "p_c"),
            (f"D:{nd}", b_d, "p_d"), ("E:Ens", b_e, "p_e"), ("F:Shrk", b_f, "p_f"),
        ]
        best_lbl, best_val, best_col = min(scores, key=lambda kv: kv[1])
        beat = "*" if best_val < b_mkt else ""
        ng = int(g["event"].nunique())

        # Game-clustered paired t-test on Brier loss diff: d_game = mean((p_best - y)^2 - (p_mkt - y)^2)
        g = g.copy()
        g["_diff"] = ((g[best_col] - g["y"]) ** 2) - ((g["p_mkt"] - g["y"]) ** 2)
        d_by_game = g.groupby("event")["_diff"].mean().values
        if len(d_by_game) >= 3 and float(np.std(d_by_game, ddof=1)) > 1e-12:
            t_stat = float(np.mean(d_by_game) / (np.std(d_by_game, ddof=1) / math.sqrt(len(d_by_game))))
            p_val = float(2.0 * student_t.sf(abs(t_stat), df=len(d_by_game) - 1))
            t_str, p_str = f"{t_stat:>+6.2f}", f"{p_val:>6.3f}"
        else:
            t_str, p_str = "    --", "    --"

        print(
            f"  {sp:<8} {len(g):>4} {ng:>3} {b_mkt:>7.4f} {b_a:>7.4f} {b_b:>7.4f} {b_c:>7.4f} "
            f"{b_d:>7.4f} {b_e:>7.4f} {b_f:>7.4f}  {(best_lbl+beat):<11} {t_str} {p_str}"
        )
    print("  (* = Brier < MktMid | t(G) < -1.96 e p-val < 0.05 = vantagem estatisticamente significativa clusterizada por jogo)")
    simulate_and_print_ab_portfolios(print_out=True)


def read_bankroll_state():
    ensure_ledger(allow_v2_reset=False)
    df = pd.read_csv(LEDGER_PATH)
    if df.empty or "game_start_utc" not in df.columns and df.empty:
        return {
            "bankroll": START_BANKROLL, "peak": START_BANKROLL, "dd_pct": 0.0, "max_dd_pct": 0.0,
            "n_settled": 0, "n_pending": 0, "n_open": 0, "n_expired": 0, "n_adverse": 0,
            "fill_rate_pct": 0.0, "roi_pct": 0.0, "paused": False,
            "existing_keys": set(), "existing_mids": set(), "existing_fixtures": set(),
            "today_exposure": 0.0, "today_orders": 0,
            "open_exposure": 0.0, "open_orders_total": 0,
        }
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    settled = df[df["status"].isin(["WIN", "LOSS"])].copy()
    settled["pnl_usd"] = pd.to_numeric(settled["pnl_usd"], errors="coerce").fillna(0.0)
    settled["stake_usd"] = pd.to_numeric(settled["stake_usd"], errors="coerce").fillna(0.0)

    bank = START_BANKROLL
    peak = START_BANKROLL
    max_dd = 0.0
    for pnl in settled["pnl_usd"].tolist():
        bank += pnl
        if bank > peak:
            peak = bank
        dd = ((peak - bank) / peak * 100.0) if peak > 0 else 0.0
        if dd > max_dd:
            max_dd = dd

    cur_dd = ((peak - bank) / peak * 100.0) if peak > 0 else 0.0
    total_staked = float(settled["stake_usd"].sum())
    roi = ((bank - START_BANKROLL) / total_staked * 100.0) if total_staked > 0 else 0.0

    n_pending = int((df["status"] == "PENDING").sum())
    n_open = int((df["status"] == "OPEN_ORDER").sum())
    n_expired = int((df["status"] == "EXPIRED_UNFILLED").sum())
    n_filled_total = int(len(settled)) + n_pending
    denom = n_filled_total + n_expired
    fill_rate = round((n_filled_total / denom) * 100.0, 1) if denom > 0 else 0.0
    n_adverse = int(pd.to_numeric(df.get("adverse_flag", 0), errors="coerce").fillna(0).sum()) if "adverse_flag" in df.columns else 0

    keys = set((df["event"].astype(str) + "|" + df["pick"].astype(str)).tolist())
    mids = (
        {str(x).strip() for x in df["market_id"].tolist() if str(x).strip() and str(x).strip().lower() != "nan"}
        if "market_id" in df.columns
        else set()
    )
    if "game_start_utc" in df.columns:
        kdays = df["game_start_utc"].astype(str).str.slice(0, 10)
        fixtures = set(
            np.where(kdays.str.len() == 10, kdays + "|" + df["event"].astype(str), df["date_utc"].astype(str) + "|" + df["event"].astype(str))
        )
    else:
        fixtures = set((df["date_utc"].astype(str) + "|" + df["event"].astype(str)).tolist())

    today_df = df[(df["date_utc"].astype(str) == today_str) & (df["status"].isin(["OPEN_ORDER", "PENDING", "WIN", "LOSS"]))]
    today_exp = float(pd.to_numeric(today_df["stake_usd"], errors="coerce").fillna(0.0).sum())
    active_df = df[df["status"].isin(["OPEN_ORDER", "PENDING"])]
    open_exp = float(pd.to_numeric(active_df["stake_usd"], errors="coerce").fillna(0.0).sum())

    return {
        "bankroll": round(bank, 2),
        "peak": round(peak, 2),
        "dd_pct": round(cur_dd, 2),
        "max_dd_pct": round(max_dd, 2),
        "n_settled": int(len(settled)),
        "n_pending": n_pending,
        "n_open": n_open,
        "n_expired": n_expired,
        "n_adverse": n_adverse,
        "fill_rate_pct": fill_rate,
        "roi_pct": round(roi, 2),
        "paused": bool(cur_dd >= STOP_DD_PCT or bank <= START_BANKROLL * (1.0 - STOP_DD_PCT / 100.0)),
        "existing_keys": keys,
        "existing_mids": mids,
        "existing_fixtures": fixtures,
        "today_exposure": round(today_exp, 2),
        "today_orders": int(len(today_df)),
        "open_exposure": round(open_exp, 2),
        "open_orders_total": int(n_open + n_pending),
    }


def dixon_coles_grid(lh: float, la: float, rho: float = DIXON_COLES_RHO) -> np.ndarray:
    ph = np.array([poisson.pmf(i, lh) for i in range(MAX_GOALS + 1)])
    pa = np.array([poisson.pmf(j, la) for j in range(MAX_GOALS + 1)])
    grid = np.outer(ph, pa)
    grid[0, 0] *= max(0.01, 1.0 - lh * la * rho)
    grid[1, 0] *= max(0.01, 1.0 + la * rho)
    grid[0, 1] *= max(0.01, 1.0 + lh * rho)
    grid[1, 1] *= max(0.01, 1.0 - rho)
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
        return float(sum(grid[i, j] for i in range(n) for j in range(n) if i + j > param))
    if kind == "home_spread":
        return float(sum(grid[i, j] for i in range(n) for j in range(n) if i + param > j))
    if kind == "away_spread":
        return float(sum(grid[i, j] for i in range(n) for j in range(n) if j + param > i))
    if kind == "btts":
        return float(grid[1:, 1:].sum())
    return 0.5


def _match_team_side(team_text: str, home_hint: str, away_hint: str):
    """Match a parsed team name to 'home' or 'away' without city-name collisions
    (e.g. 'FC Barcelona' must never match 'RCD Espanyol de Barcelona')."""
    from difflib import SequenceMatcher

    t = re.sub(r"\s+", " ", team_text.lower().strip())
    h = re.sub(r"\s+", " ", home_hint.lower().strip())
    a = re.sub(r"\s+", " ", away_hint.lower().strip())

    # 1. Exact match always wins
    if t == h and t != a:
        return "home"
    if t == a and t != h:
        return "away"

    # 2. Score by Jaccard overlap on meaningful words + SequenceMatcher ratio
    stop = {"fc", "cf", "cd", "sc", "ac", "rcd", "afc", "de", "da", "do", "del", "the", "and", "club", "e"}
    tw = {w for w in re.findall(r"[a-z0-9]+", t) if w not in stop and len(w) > 1}
    hw = {w for w in re.findall(r"[a-z0-9]+", h) if w not in stop and len(w) > 1}
    aw = {w for w in re.findall(r"[a-z0-9]+", a) if w not in stop and len(w) > 1}

    def score(cw):
        if not tw or not cw:
            return 0.0
        # Reward tokens unique to one team over shared city names
        return len(tw & cw) / len(tw | cw)

    hs = score(hw) + 0.3 * SequenceMatcher(None, t, h).ratio()
    as_ = score(aw) + 0.3 * SequenceMatcher(None, t, a).ratio()
    if abs(hs - as_) < 0.05 or max(hs, as_) < 0.35:
        return None
    return "home" if hs > as_ else "away"


def parse_football_market(question: str, home_hint: str, away_hint: str):
    ql = question.lower().strip()
    if any(k in ql for k in ["1st half", "2nd half", "first half", "second half", "corner", "card", "ht/ft", "halftime", "exact score"]):
        return None
    if "end in a draw" in ql:
        return ("draw", 0.0)
    m_ou = re.search(r"vs\.?.+?:\s*o/u\s*([0-9]+(?:\.[0-9]+)?)$", ql)
    if m_ou:
        return ("over", float(m_ou.group(1)))
    if "both teams to score" in ql:
        return ("btts", 0.0)
    m_sp = re.search(r"spread:\s*(.+?)\s*\(([+-]?[0-9]+(?:\.[0-9]+)?)\)$", ql)
    if m_sp:
        side = _match_team_side(m_sp.group(1), home_hint, away_hint)
        if side:
            return (f"{side}_spread", float(m_sp.group(2)))
    m_win = re.search(r"will\s+(.+?)\s+win\s+on\s+", ql)
    if m_win:
        side = _match_team_side(m_win.group(1), home_hint, away_hint)
        if side:
            return (f"{side}_win", 0.0)
    return None


def fetch_book(token_id: str):
    try:
        r = _http_session().get("https://clob.polymarket.com/book", params={"token_id": token_id}, timeout=7)
        if r.status_code != 200:
            return None
        b = r.json()
        bids = sorted([(float(x["price"]), float(x["size"])) for x in b.get("bids", [])], key=lambda x: x[0], reverse=True)
        asks = sorted([(float(x["price"]), float(x["size"])) for x in b.get("asks", [])], key=lambda x: x[0])
        if not bids or not asks:
            return None
        bb, ba = bids[0][0], asks[0][0]
        depth_2c = sum(p * s for p, s in asks if p <= ba + 0.02 + 1e-9)
        return {"bid": bb, "ask": ba, "mid": 0.5 * (bb + ba), "spread": round(ba - bb, 4), "depth_2c": round(depth_2c, 1), "asks": asks[:6]}
    except Exception:
        return None


def _is_future_game(m: dict, min_minutes_before: int = 10) -> bool:
    """Return True only if the match has not kicked off yet (blocks live/abandoned/postponed 50-50 markets)."""
    raw = m.get("gameStartTime") or m.get("endDate")
    if not raw:
        return True
    try:
        ts = pd.to_datetime(raw, utc=True)
        now = pd.Timestamp.now(tz="UTC")
        return bool(ts > now + pd.Timedelta(minutes=min_minutes_before))
    except Exception:
        return True


def _build_shadow_dict(
    today_str: str,
    sport: str,
    event: str,
    x: dict,
    maker_px: float,
    fair_p: float,
    adj_p: float,
    ev_m: float,
    blocked_by: str,
    p_b: float,
    p_c: float,
    p_d: float,
    nb: str,
    nc: str,
    nd: str,
) -> dict:
    taker_px = compute_taker_eff_px(x.get("asks") or [], float(x["ask"]))
    ev_tk = ((adj_p / taker_px) - 1.0) if taker_px > 0 else -1.0
    e_mid = round(float(x["mid"]), 4)
    return {
        "date_utc": today_str,
        "game_start_utc": x.get("game_start_utc", ""),
        "sport": sport,
        "event": event,
        "pick": x["question"],
        "market_kind": x["kind"],
        "line": x["param"],
        "entry_bid": round(float(x["bid"]), 4),
        "entry_mid": e_mid,
        "entry_ask": round(float(x["ask"]), 4),
        "exec_price": maker_px,
        "taker_eff_px": taker_px,
        "fair_p_pct": round(fair_p * 100.0, 1),
        "adj_p_pct": round(adj_p * 100.0, 1),
        "ev_adj_pct": round(ev_m * 100.0, 2),
        "ev_taker_pct": round(ev_tk * 100.0, 2),
        "blocked_by": blocked_by,
        "depth_2c_usd": x["depth_2c"],
        "spread": x["spread"],
        "market_id": x.get("market_id", ""),
        "token_id": x.get("token", ""),
        "adverse_flag": 0,
        "status": "SHADOW_ORDER",
        "outcome_win": "",
        "pnl_per_usd": "",
        "taker_pnl_per_usd": "",
        "closing_price": e_mid,
        "clv_pp": 0.0,
        "clv_exec_pp": round((e_mid - maker_px) * 100.0, 2),
        "p_model_b_pct": round(p_b * 100.0, 1),
        "p_model_c_pct": round(p_c * 100.0, 1),
        "p_model_d_pct": round(p_d * 100.0, 1),
        "model_b_name": nb,
        "model_c_name": nc,
        "model_d_name": nd,
    }


def _max_ev_across_models(maker_px: float, probs: list[float]) -> float:
    """Unbiased inclusion check: return max haircutted Maker EV across all 4 challenger models (A..D)."""
    if maker_px <= 0:
        return -1.0
    best_p = max(max(0.01, p - PROB_HAIRCUT) for p in probs)
    return (best_p / maker_px) - 1.0


def scan_football_polymarket(state, clv_mids=None, live_books=None, pinn_pool=None):
    tags = [
        "premier-league", "la-liga", "serie-a", "sea", "bundesliga",
        "ligue-1", "champions-league", "ucl", "europa-league", "uel", "primeira-liga",
        "efl-championship", "scottish-premiership", "ere", "la-liga-2", "ligue-2",
        "australian-a-league", "mls", "copa-del-rey",
        "fa-cup", "brazil-serie-a", "brazil-serie-b", "lib", "sud",
    ]
    raw_matches = {}

    def _fetch_tag_events(tag: str):
        try:
            r = _http_session().get(
                "https://gamma-api.polymarket.com/events",
                params={"active": "true", "closed": "false", "tag_slug": tag, "limit": 15, "order": "volume24hr", "ascending": "false"},
                timeout=8,
            )
            return tag, (r.json() if r.status_code == 200 and isinstance(r.json(), list) else [])
        except Exception:
            return tag, []

    with ThreadPoolExecutor(max_workers=10) as ex:
        tag_results = list(ex.map(_fetch_tag_events, tags))

    for tag, evs in tag_results:
        for e in evs:
            title = e.get("title", "")
            tl = title.lower()
            if " vs. " not in title or any(k in tl for k in ["corner", "card", "halftime", "1st half", "player prop", "exact score", "(uae)"]):
                continue
            base = title.replace(" - More Markets", "").strip()
            parts = base.split(" vs. ")
            if len(parts) != 2:
                continue
            home, away = parts[0].strip(), parts[1].strip()
            if base not in raw_matches:
                raw_matches[base] = {"tag": tag, "home": home, "away": away, "markets": [], "seen_mids": set()}
            for m in (e.get("markets") or []):
                if not _is_future_game(m):
                    continue
                mid_id = str(m.get("id", "")).strip()
                if mid_id and mid_id in raw_matches[base]["seen_mids"]:
                    continue
                parsed = parse_football_market(m.get("question", ""), home, away)
                if not parsed:
                    continue
                try:
                    toks = json.loads(m.get("clobTokenIds") or "[]")
                except Exception:
                    continue
                if toks:
                    if mid_id:
                        raw_matches[base]["seen_mids"].add(mid_id)
                    raw_matches[base]["markets"].append({
                        "question": m.get("question", ""),
                        "kind": parsed[0],
                        "param": parsed[1],
                        "token": toks[0],
                        "market_id": mid_id,
                        "game_start_utc": _extract_game_start(m, e),
                    })

    matches = sorted(raw_matches.values(), key=lambda x: len(x["markets"]), reverse=True)[:24]
    all_toks = list({m["token"] for mt in matches for m in mt["markets"]})
    books = {}
    with ThreadPoolExecutor(max_workers=24) as ex:
        futs = {ex.submit(fetch_book, t): t for t in all_toks}
        for fut in as_completed(futs):
            v = fut.result()
            if v:
                books[futs[fut]] = v
                if clv_mids is not None:
                    clv_mids[futs[fut]] = v["mid"]
                if live_books is not None:
                    live_books[futs[fut]] = v

    approved = []
    flagged = []
    shadow_candidates = []
    modeled_summary = []
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    _rho_lg_map = {
        "serie-a": -0.11, "sea": -0.11, "la-liga": -0.11, "la-liga-2": -0.12,
        "ligue-2": -0.12, "primeira-liga": -0.11,
        "brazil-serie-a": -0.11, "brazil-serie-b": -0.12, "lib": -0.11, "sud": -0.11,
        "premier-league": -0.05, "bundesliga": -0.05, "ere": -0.04,
        "australian-a-league": -0.04, "mls": -0.05, "efl-championship": -0.05,
    }

    for match in matches:
        linked = [{**m, **books[m["token"]]} for m in match["markets"] if m["token"] in books]
        ev_name = f"{match['home']} vs. {match['away']}"
        sport_lbl = f"Football ({match['tag']})"

        if pinn_pool is not None:
            for x in linked:
                if x["spread"] <= MAX_SPREAD and x["depth_2c"] >= MIN_DEPTH_2C_USD:
                    m_px = round(min(x["bid"] + 0.01, x["ask"] - 0.01), 3) if x["spread"] >= 0.02 else x["bid"]
                    if m_px > 0:
                        pinn_pool.append({
                            "sport": sport_lbl, "event": ev_name, "pick": x["question"],
                            "market_kind": x["kind"], "line": x["param"],
                            "entry_bid": x["bid"], "entry_mid": x["mid"], "entry_ask": x["ask"],
                            "exec_price": m_px, "asks": x.get("asks") or [],
                            "depth_2c_usd": x["depth_2c"], "spread": x["spread"],
                            "market_id": x.get("market_id", ""), "token_id": x.get("token", ""),
                            "game_start_utc": x.get("game_start_utc", ""),
                        })

        anchors = [x for x in linked if x["spread"] <= 0.04 and x["depth_2c"] >= 100.0 and 0.08 <= x["mid"] <= 0.92]
        if len(anchors) < MIN_ANCHORS:
            continue

        def loss(params):
            lh, la = params
            g = dixon_coles_grid(lh, la)
            return sum((math.log1p(a["depth_2c"]) / max(a["spread"], 0.01)) * (grid_prob(g, a["kind"], a["param"]) - a["mid"]) ** 2 for a in anchors)

        res = minimize(loss, x0=[1.45, 1.15], bounds=[(0.25, 4.5), (0.20, 4.2)], method="L-BFGS-B")
        lh, la = float(res.x[0]), float(res.x[1])
        grid_a = dixon_coles_grid(lh, la)
        grid_b = dixon_coles_grid(lh, la, rho=0.0)
        grid_c = dixon_coles_grid(lh, la, rho=_rho_lg_map.get(match["tag"], DIXON_COLES_RHO))
        grid_d = dixon_coles_grid(lh, la, rho=-0.14)
        modeled_summary.append({"event": ev_name, "tag": match["tag"], "lh": round(lh, 2), "la": round(la, 2), "n_anchors": len(anchors)})

        for x in linked:
            if x["spread"] > MAX_SPREAD or x["depth_2c"] < MIN_DEPTH_2C_USD:
                continue
            fair_p = grid_prob(grid_a, x["kind"], x["param"])
            p_b = grid_prob(grid_b, x["kind"], x["param"])
            p_c = grid_prob(grid_c, x["kind"], x["param"])
            p_d = grid_prob(grid_d, x["kind"], x["param"])
            adj_p = max(0.01, fair_p - PROB_HAIRCUT)

            maker_px = round(min(x["bid"] + 0.01, x["ask"] - 0.01), 3) if x["spread"] >= 0.02 else x["bid"]
            if maker_px <= 0:
                continue
            eff_odd_m = 1.0 / maker_px
            ev_m = adj_p * eff_odd_m - 1.0
            max_ev_any = _max_ev_across_models(maker_px, [fair_p, p_b, p_c, p_d])

            blocked = []
            if x["kind"] in ("home_spread", "away_spread") and abs(float(x["param"])) > MAX_ABS_SPREAD_LINE:
                blocked.append(f"spread>{MAX_ABS_SPREAD_LINE}")
            if maker_px < MIN_PRICE:
                blocked.append(f"px<{MIN_PRICE}")
            elif maker_px > MAX_PRICE:
                blocked.append(f"px>{MAX_PRICE}")
            if ev_m < MIN_EV_MAKER_ADJ:
                blocked.append(f"ev<{MIN_EV_MAKER_ADJ*100:.0f}%")

            if 0.15 <= maker_px <= 0.85 and 0.0 < max_ev_any <= MAX_SANITY_EV:
                shadow_candidates.append(
                    _build_shadow_dict(
                        today_str, sport_lbl, ev_name, x, maker_px, fair_p, adj_p, ev_m,
                        ",".join(blocked) if blocked else "PASS",
                        p_b, p_c, p_d, "Pois0", "DC_lg", "DC_14",
                    )
                )

            if not blocked:
                b_net = eff_odd_m - 1.0
                fk = (b_net * adj_p - (1.0 - adj_p)) / b_net
                stake = min(state["bankroll"] * MAX_BET_PCT, max(0.0, state["bankroll"] * fk * KELLY_FRACTION))
                shares = max(5.0, round(stake / maker_px, 1)) if (5.0 * maker_px) <= state["bankroll"] * 0.035 else 0.0
                stake_final = round(shares * maker_px, 2)
                e_mid = round(float(x["mid"]), 4)
                rec = {
                    "date_utc": today_str,
                    "game_start_utc": x.get("game_start_utc", ""),
                    "venue": "Polymarket",
                    "sport": sport_lbl,
                    "event": ev_name,
                    "pick": x["question"],
                    "mode": "MAKER_0%",
                    "entry_mid": e_mid,
                    "exec_price": maker_px,
                    "eff_odd": round(eff_odd_m, 3),
                    "fair_p_pct": round(fair_p * 100.0, 1),
                    "adj_p_pct": round(adj_p * 100.0, 1),
                    "ev_adj_pct": round(ev_m * 100.0, 2),
                    "stake_usd": stake_final,
                    "shares": shares,
                    "depth_2c_usd": x["depth_2c"],
                    "spread": x["spread"],
                    "market_id": x.get("market_id", ""),
                    "token_id": x.get("token", ""),
                    "closing_price": e_mid,
                    "clv_pp": 0.0,
                    "adverse_flag": 0,
                }
                if ev_m > MAX_SANITY_EV:
                    flagged.append(rec)
                elif stake_final > 0:
                    approved.append(rec)

    approved.sort(key=lambda r: r["ev_adj_pct"], reverse=True)
    return modeled_summary, approved, flagged, shadow_candidates


def _nhl_prob(lh: float, la: float, kind: str, param: float) -> float:
    """OT/SO-shifted independent Poisson (regulation ties i==j gain +1 goal -> odd total 2*i+1)."""
    ph = np.array([poisson.pmf(i, lh) for i in range(13)])
    pa = np.array([poisson.pmf(j, la) for j in range(13)])
    g = np.outer(ph, pa)
    if kind == "team0_ml":
        return float(np.triu(g, 1).sum() + 0.5 * np.trace(g))
    if kind == "over":
        return float(
            sum(
                g[i, j]
                for i in range(13)
                for j in range(13)
                if (i + j + (1 if i == j else 0)) > param
            )
        )
    if kind == "away_spread":
        return float(
            sum(
                (0.5 * (1.0 if (j + 1 + param > i) else 0.0) + 0.5 * (1.0 if (j + param > i + 1) else 0.0)) * g[i, j]
                if i == j
                else (g[i, j] if j + param > i else 0.0)
                for i in range(13)
                for j in range(13)
            )
        )
    if kind == "home_spread":
        return float(
            sum(
                (0.5 * (1.0 if (i + 1 + param > j) else 0.0) + 0.5 * (1.0 if (i + param > j + 1) else 0.0)) * g[i, j]
                if i == j
                else (g[i, j] if i + param > j else 0.0)
                for i in range(13)
                for j in range(13)
            )
        )
    return 0.5


def scan_nhl_polymarket(state, clv_mids=None, live_books=None):
    """Scan ultra-liquid NHL games ($1.2M+ 24h volume) via Poisson inversion with OT tie-split."""
    try:
        r = _http_session().get(
            "https://gamma-api.polymarket.com/events",
            params={"active": "true", "closed": "false", "tag_slug": "nhl", "limit": 15, "order": "volume24hr", "ascending": "false"},
            timeout=8,
        )
        evs = r.json() if r.status_code == 200 and isinstance(r.json(), list) else []
    except Exception:
        evs = []

    games = []
    for e in evs:
        title = e.get("title", "")
        if " vs. " not in title:
            continue
        parts = title.split(" vs. ")
        if len(parts) != 2:
            continue
        t0, t1 = parts[0].strip(), parts[1].strip()
        mkts = []
        for m in (e.get("markets") or []):
            if not _is_future_game(m):
                continue
            q = m.get("question", "")
            ql = q.lower().strip()
            if any(k in ql for k in ["1p", "2p", "3p", "period", "goal scorer", "shot", "point"]):
                continue
            parsed = None
            if ql == f"{t0.lower()} vs. {t1.lower()}":
                parsed = ("team0_ml", 0.0)
            else:
                mo = re.search(r"vs\.?.+?:\s*o/u\s*([0-9]+(?:\.[0-9]+)?)$", ql)
                if mo:
                    parsed = ("over", float(mo.group(1)))
                else:
                    ms = re.search(r"spread:\s*(.+?)\s*\(([+-]?[0-9]+(?:\.[0-9]+)?)\)$", ql)
                    if ms:
                        side = _match_team_side(ms.group(1), t0, t1)
                        if side == "home":
                            parsed = ("away_spread", float(ms.group(2)))
                        elif side == "away":
                            parsed = ("home_spread", float(ms.group(2)))
            if not parsed:
                continue
            try:
                toks = json.loads(m.get("clobTokenIds") or "[]")
            except Exception:
                continue
            if toks:
                mkts.append({
                    "question": q,
                    "kind": parsed[0],
                    "param": parsed[1],
                    "token": toks[0],
                    "market_id": str(m.get("id", "")),
                    "game_start_utc": _extract_game_start(m, e),
                })
        if len(mkts) >= 4:
            games.append({"event": title, "mkts": mkts})

    all_toks = list({m["token"] for g in games for m in g["mkts"]})
    books = {}
    with ThreadPoolExecutor(max_workers=18) as ex:
        futs = {ex.submit(fetch_book, t): t for t in all_toks}
        for fut in as_completed(futs):
            v = fut.result()
            if v:
                books[futs[fut]] = v
                if clv_mids is not None:
                    clv_mids[futs[fut]] = v["mid"]
                if live_books is not None:
                    live_books[futs[fut]] = v

    modeled, approved, flagged, nhl_shadow = [], [], [], []
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    for g in games:
        linked = [{**m, **books[m["token"]]} for m in g["mkts"] if m["token"] in books]
        anchors = [x for x in linked if x["spread"] <= 0.03 and x["depth_2c"] >= 100.0 and 0.10 <= x["mid"] <= 0.90]
        if len(anchors) < 4:
            continue

        def loss(params):
            lh, la = params
            return sum((math.log1p(a["depth_2c"]) / max(a["spread"], 0.01)) * (_nhl_prob(lh, la, a["kind"], a["param"]) - a["mid"]) ** 2 for a in anchors)

        res = minimize(loss, x0=[3.1, 2.9], bounds=[(1.0, 5.5), (1.0, 5.5)], method="L-BFGS-B")
        lh, la = float(res.x[0]), float(res.x[1])
        modeled.append({"event": g["event"], "tag": "nhl", "lh": round(lh, 2), "la": round(la, 2), "n_anchors": len(anchors)})
        ph_arr = np.array([poisson.pmf(i, lh) for i in range(13)])
        pa_arr = np.array([poisson.pmf(j, la) for j in range(13)])
        gg_mat = np.outer(ph_arr, pa_arr)

        for x in linked:
            if x["spread"] > MAX_SPREAD or x["depth_2c"] < MIN_DEPTH_2C_USD:
                continue
            fair_p = _nhl_prob(lh, la, x["kind"], x["param"])
            adj_p = max(0.01, fair_p - PROB_HAIRCUT)
            maker_px = round(min(x["bid"] + 0.01, x["ask"] - 0.01), 3) if x["spread"] >= 0.02 else x["bid"]
            if maker_px <= 0:
                continue
            eff_odd = 1.0 / maker_px
            ev_m = adj_p * eff_odd - 1.0

            def _nhl_alt(mode: str) -> float:
                en = 0.08 if mode == "en8" else (0.16 if mode == "en16" else 0.0)
                use_ot = mode != "pois"
                tot = 0.0
                for ii in range(13):
                    for jj in range(13):
                        w = gg_mat[ii, jj]
                        if not use_ot:
                            if x["kind"] == "team0_ml":
                                tot += w if jj > ii else (0.5 * w if ii == jj else 0.0)
                            elif x["kind"] == "over":
                                tot += w if (ii + jj) > x["param"] else 0.0
                            elif x["kind"] == "away_spread":
                                tot += w if (jj + x["param"]) > ii else 0.0
                            elif x["kind"] == "home_spread":
                                tot += w if (ii + x["param"]) > jj else 0.0
                        else:
                            if ii == jj:
                                outcomes = [(ii + 1, jj, 0.5 * w), (ii, jj + 1, 0.5 * w)]
                            elif abs(ii - jj) == 1 and en > 0:
                                if ii > jj:
                                    outcomes = [(ii, jj, (1.0 - en) * w), (ii + 1, jj, en * w)]
                                else:
                                    outcomes = [(ii, jj, (1.0 - en) * w), (ii, jj + 1, en * w)]
                            else:
                                outcomes = [(ii, jj, w)]
                            for hi, aj, pw in outcomes:
                                if x["kind"] == "team0_ml":
                                    tot += pw if aj > hi else 0.0
                                elif x["kind"] == "over":
                                    tot += pw if (hi + aj) > x["param"] else 0.0
                                elif x["kind"] == "away_spread":
                                    tot += pw if (aj + x["param"]) > hi else 0.0
                                elif x["kind"] == "home_spread":
                                    tot += pw if (hi + x["param"]) > aj else 0.0
                return float(tot)

            p_b = _nhl_alt("pois")
            p_c = _nhl_alt("en8")
            p_d = _nhl_alt("en16")
            max_ev_any = _max_ev_across_models(maker_px, [fair_p, p_b, p_c, p_d])

            if 0.15 <= maker_px <= 0.85 and 0.0 < max_ev_any <= MAX_SANITY_EV:
                tags = ["SHADOW_NHL"]
                if maker_px < MIN_PRICE:
                    tags.append(f"px<{MIN_PRICE}")
                elif maker_px > MAX_PRICE:
                    tags.append(f"px>{MAX_PRICE}")
                if ev_m < MIN_EV_MAKER_ADJ:
                    tags.append(f"ev<{MIN_EV_MAKER_ADJ*100:.0f}%")
                nhl_shadow.append(
                    _build_shadow_dict(
                        today_str, "NHL (shadow)", g["event"], x, maker_px, fair_p, adj_p, ev_m,
                        ",".join(tags), p_b, p_c, p_d, "PoisP", "EN8", "EN16",
                    )
                )

            if MIN_PRICE <= maker_px <= MAX_PRICE and ev_m >= MIN_EV_MAKER_ADJ:
                b_net = eff_odd - 1.0
                fk = (b_net * adj_p - (1.0 - adj_p)) / b_net
                stake = min(state["bankroll"] * MAX_BET_PCT, max(0.0, state["bankroll"] * fk * KELLY_FRACTION))
                shares = max(5.0, round(stake / maker_px, 1)) if (5.0 * maker_px) <= state["bankroll"] * 0.035 else 0.0
                stake_final = round(shares * maker_px, 2)
                rec = {
                    "date_utc": today_str, "venue": "Polymarket", "sport": "NHL",
                    "event": g["event"], "pick": x["question"], "mode": "MAKER_0%",
                    "exec_price": maker_px, "eff_odd": round(eff_odd, 3),
                    "fair_p_pct": round(fair_p * 100.0, 1), "adj_p_pct": round(adj_p * 100.0, 1),
                    "ev_adj_pct": round(ev_m * 100.0, 2), "stake_usd": stake_final,
                    "shares": shares, "depth_2c_usd": x["depth_2c"], "spread": x["spread"],
                }
                if ev_m > MAX_SANITY_EV:
                    flagged.append(rec)
                elif stake_final > 0:
                    approved.append(rec)

    approved.sort(key=lambda r: r["ev_adj_pct"], reverse=True)
    return modeled, approved, flagged, nhl_shadow


NBA_MARGIN_DF = 8.0   # Heavy-tail Student-t for basketball point margins (captures OT & blowouts vs Normal)
NBA_TOTAL_DF = 12.0   # Slightly heavy-tail Student-t for basketball full-game totals


def _nba_prob(kind: str, param: float, mu_margin: float, mu_total: float, sm: float = 11.8, st: float = 18.5) -> float:
    """Student-t basketball probability model where margin = home - away."""
    if kind == "team0_ml":
        return float(student_t.cdf(0.0, df=NBA_MARGIN_DF, loc=mu_margin, scale=sm))
    if kind == "home_spread":
        return float(1.0 - student_t.cdf(-param, df=NBA_MARGIN_DF, loc=mu_margin, scale=sm))
    if kind == "away_spread":
        return float(student_t.cdf(param, df=NBA_MARGIN_DF, loc=mu_margin, scale=sm))
    if kind == "over":
        return float(1.0 - student_t.cdf(param, df=NBA_TOTAL_DF, loc=mu_total, scale=st))
    return 0.5


def _parse_nba_market(question: str, team0: str, team1: str):
    ql = question.lower().strip()
    if any(k in ql for k in ["1h", "1q", "2h", "2q", "3q", "4q", "half", "quarter", "rebound", "assist", "point", "three", "block", "steal", "odd", "even"]):
        return None
    if ql == f"{team0.lower()} vs. {team1.lower()}":
        return ("team0_ml", 0.0)
    m_ou = re.search(r"vs\.?.+?:\s*o/u\s*([0-9]+(?:\.[0-9]+)?)$", ql)
    if m_ou:
        return ("over", float(m_ou.group(1)))
    m_sp = re.search(r"spread:\s*(.+?)\s*\(([+-]?[0-9]+(?:\.[0-9]+)?)\)$", ql)
    if m_sp:
        side = _match_team_side(m_sp.group(1), team0, team1)
        if side == "home":
            return ("away_spread", float(m_sp.group(2)))
        if side == "away":
            return ("home_spread", float(m_sp.group(2)))
    return None


def scan_basketball_polymarket_shadow(league: str, state, clv_mids=None, live_books=None, pinn_pool=None):
    """Scan liquid NBA (48-min) or NCAAB (40-min college, $1M+ 24h vol) main lines via Student-t inversion."""
    is_ncaab = league == "ncaab"
    tag_slug = "ncaa-basketball" if is_ncaab else "nba"
    sport_label = "NCAAB (shadow)" if is_ncaab else "NBA (shadow)"
    tag_label = "SHADOW_NCAAB" if is_ncaab else "SHADOW_NBA"
    ev_limit = 18 if is_ncaab else 15

    tot_init = 144.0 if is_ncaab else 225.0
    tot_bounds = (105.0, 195.0) if is_ncaab else (185.0, 265.0)
    st_init = 14.5 if is_ncaab else 17.5
    st_bounds = (9.5, 21.0) if is_ncaab else (12.0, 24.0)
    sm_init = 10.5 if is_ncaab else 11.0
    sm_bounds = (6.5, 15.5) if is_ncaab else (7.5, 16.0)

    try:
        r = _http_session().get(
            "https://gamma-api.polymarket.com/events",
            params={"active": "true", "closed": "false", "tag_slug": tag_slug, "limit": ev_limit, "order": "volume24hr", "ascending": "false"},
            timeout=8,
        )
        evs = r.json() if r.status_code == 200 and isinstance(r.json(), list) else []
    except Exception:
        evs = []

    games = []
    for ev in evs:
        title = ev.get("title", "")
        if " vs. " not in title or "(w)" in title.lower():
            continue
        parts = title.split(" vs. ")
        if len(parts) != 2:
            continue
        t0, t1 = parts[0].strip(), parts[1].strip()
        mkts = []
        n_sp, n_ou = 0, 0
        for m in (ev.get("markets") or []):
            if not _is_future_game(m):
                continue
            parsed = _parse_nba_market(m.get("question", ""), t0, t1)
            if not parsed:
                continue
            # Balanced cap so O/U totals after index 24 are never cut off by 30+ alternate spreads!
            if parsed[0] in ("home_spread", "away_spread"):
                if n_sp >= 14:
                    continue
            elif parsed[0] == "over":
                if n_ou >= 12:
                    continue
            try:
                toks = json.loads(m.get("clobTokenIds") or "[]")
            except Exception:
                continue
            if toks:
                if parsed[0] in ("home_spread", "away_spread"):
                    n_sp += 1
                elif parsed[0] == "over":
                    n_ou += 1
                mkts.append({
                    "question": m.get("question", ""),
                    "kind": parsed[0],
                    "param": parsed[1],
                    "token": toks[0],
                    "market_id": str(m.get("id", "")),
                    "game_start_utc": _extract_game_start(m, ev),
                })
        if len(mkts) >= 4:
            games.append({"event": title, "mkts": mkts})

    if not games:
        return [], []

    all_toks = list({m["token"] for g in games for m in g["mkts"]})
    books = {}
    with ThreadPoolExecutor(max_workers=20) as ex:
        futs = {ex.submit(fetch_book, t): t for t in all_toks}
        for fut in as_completed(futs):
            v = fut.result()
            if v:
                books[futs[fut]] = v
                if clv_mids is not None:
                    clv_mids[futs[fut]] = v["mid"]
                if live_books is not None:
                    live_books[futs[fut]] = v

    modeled = []
    shadow_candidates = []
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    for g in games:
        linked = [{**m, **books[m["token"]]} for m in g["mkts"] if m["token"] in books]
        if pinn_pool is not None:
            for x in linked:
                if x["spread"] <= MAX_SPREAD and x["depth_2c"] >= MIN_DEPTH_2C_USD:
                    m_px = round(min(x["bid"] + 0.01, x["ask"] - 0.01), 3) if x["spread"] >= 0.02 else x["bid"]
                    if m_px > 0:
                        pinn_pool.append({
                            "sport": sport_label, "event": g["event"], "pick": x["question"],
                            "market_kind": x["kind"], "line": x["param"],
                            "entry_bid": x["bid"], "entry_mid": x["mid"], "entry_ask": x["ask"],
                            "exec_price": m_px, "asks": x.get("asks") or [],
                            "depth_2c_usd": x["depth_2c"], "spread": x["spread"],
                            "market_id": x.get("market_id", ""), "token_id": x.get("token", ""),
                            "game_start_utc": x.get("game_start_utc", ""),
                        })

        anchors = [x for x in linked if x["spread"] <= 0.04 and x["depth_2c"] >= 100.0 and 0.10 <= x["mid"] <= 0.90]
        margin_anchors = [x for x in anchors if x["kind"] in ("team0_ml", "home_spread", "away_spread")]
        total_anchors = [x for x in anchors if x["kind"] == "over"]
        if len(margin_anchors) < 2:
            continue

        def loss_m(params):
            mm, sm = params
            return sum(
                (math.log1p(a["depth_2c"]) / max(a["spread"], 0.01))
                * (_nba_prob(a["kind"], a["param"], mm, tot_init, sm=sm) - a["mid"]) ** 2
                for a in margin_anchors
            )

        res_m = minimize(loss_m, x0=[0.0, sm_init], bounds=[(-32.0, 32.0), sm_bounds], method="L-BFGS-B")
        mu_margin, sigma_margin = float(res_m.x[0]), float(res_m.x[1])

        mu_total, sigma_total = tot_init, st_init
        has_totals = len(total_anchors) >= 1
        if has_totals:
            def loss_t(params):
                mt, st = params
                return sum(
                    (math.log1p(a["depth_2c"]) / max(a["spread"], 0.01))
                    * (_nba_prob(a["kind"], a["param"], mu_margin, mt, st=st) - a["mid"]) ** 2
                    for a in total_anchors
                )
            res_t = minimize(loss_t, x0=[tot_init, st_init], bounds=[tot_bounds, st_bounds], method="L-BFGS-B")
            mu_total, sigma_total = float(res_t.x[0]), float(res_t.x[1])

        modeled.append({
            "event": g["event"],
            "tag": league,
            "mu_margin_home": round(mu_margin, 2),
            "sigma_margin": round(sigma_margin, 2),
            "mu_total": round(mu_total, 2),
            "sigma_total": round(sigma_total, 2),
            "n_anchors": len(anchors),
        })

        for x in linked:
            if x["kind"] == "over" and not has_totals:
                continue
            if x["spread"] > MAX_SPREAD or x["depth_2c"] < MIN_DEPTH_2C_USD:
                continue
            fair_p = _nba_prob(x["kind"], x["param"], mu_margin, mu_total, sigma_margin, sigma_total)
            adj_p = max(0.01, fair_p - PROB_HAIRCUT)
            maker_px = round(min(x["bid"] + 0.01, x["ask"] - 0.01), 3) if x["spread"] >= 0.02 else x["bid"]
            if not (0.15 <= maker_px <= 0.85):
                continue
            ev_m = (adj_p / maker_px) - 1.0

            def _nba_alt(use_norm: bool, df_m: float, df_t: float) -> float:
                if use_norm:
                    if x["kind"] == "team0_ml":
                        return float(norm.cdf(0.0, loc=mu_margin, scale=sigma_margin))
                    if x["kind"] == "home_spread":
                        return float(1.0 - norm.cdf(-x["param"], loc=mu_margin, scale=sigma_margin))
                    if x["kind"] == "away_spread":
                        return float(norm.cdf(x["param"], loc=mu_margin, scale=sigma_margin))
                    if x["kind"] == "over":
                        return float(1.0 - norm.cdf(x["param"], loc=mu_total, scale=sigma_total))
                    return 0.5
                if x["kind"] == "team0_ml":
                    return float(student_t.cdf(0.0, df=df_m, loc=mu_margin, scale=sigma_margin))
                if x["kind"] == "home_spread":
                    return float(1.0 - student_t.cdf(-x["param"], df=df_m, loc=mu_margin, scale=sigma_margin))
                if x["kind"] == "away_spread":
                    return float(student_t.cdf(x["param"], df=df_m, loc=mu_margin, scale=sigma_margin))
                if x["kind"] == "over":
                    return float(1.0 - student_t.cdf(x["param"], df=df_t, loc=mu_total, scale=sigma_total))
                return 0.5

            p_b = _nba_alt(True, 0.0, 0.0)
            p_c = _nba_alt(False, 5.0, 8.0)
            p_d = _nba_alt(False, 15.0, 20.0)
            max_ev_any = _max_ev_across_models(maker_px, [fair_p, p_b, p_c, p_d])

            if 0.0 < max_ev_any <= MAX_SANITY_EV:
                tags = [tag_label]
                if maker_px < MIN_PRICE:
                    tags.append(f"px<{MIN_PRICE}")
                elif maker_px > MAX_PRICE:
                    tags.append(f"px>{MAX_PRICE}")
                if ev_m < MIN_EV_MAKER_ADJ:
                    tags.append(f"ev<{MIN_EV_MAKER_ADJ*100:.0f}%")
                shadow_candidates.append(
                    _build_shadow_dict(
                        today_str, sport_label, g["event"], x, maker_px, fair_p, adj_p, ev_m,
                        ",".join(tags), p_b, p_c, p_d, "Norm", "T5_8", "T15",
                    )
                )

    return modeled, shadow_candidates


def scan_nba_polymarket_shadow(state, clv_mids=None, live_books=None, pinn_pool=None):
    return scan_basketball_polymarket_shadow("nba", state, clv_mids=clv_mids, live_books=live_books, pinn_pool=pinn_pool)


_FB_US_KEY_MULT = {
    "nfl": {3: 2.6, 7: 2.0, 10: 1.4, 14: 1.3, 1: 0.7, 2: 0.7, 5: 0.75},
    "cfb": {3: 1.7, 7: 1.5, 10: 1.25, 14: 1.2},
}
_FB_US_GRID = np.arange(-60, 61, dtype=float)


def _fb_us_margin_pmf(mu_margin: float, sigma_margin: float, league: str = "nfl") -> np.ndarray:
    """Discrete American Football margin PMF (home - away) with key-number spikes (3, 7, 10, 14)."""
    w = norm.pdf(_FB_US_GRID, loc=mu_margin, scale=max(sigma_margin, 6.0))
    mults = _FB_US_KEY_MULT.get(league, _FB_US_KEY_MULT["nfl"])
    for idx, val in enumerate(_FB_US_GRID):
        aval = int(abs(val))
        if aval == 0:
            w[idx] = 0.0
        elif aval in mults:
            w[idx] *= mults[aval]
    s = w.sum()
    return (w / s) if s > 0 else np.full_like(w, 1.0 / len(w))


def _fb_us_prob(kind: str, param: float, pmf: np.ndarray, mu_total: float, st: float) -> float:
    if kind == "team0_ml":
        return float(pmf[_FB_US_GRID < 0].sum())
    if kind == "home_spread":
        return float(pmf[_FB_US_GRID + param > 0].sum())
    if kind == "away_spread":
        return float(pmf[_FB_US_GRID < param].sum())
    if kind == "over":
        return float(1.0 - student_t.cdf(param, df=12.0, loc=mu_total, scale=st))
    return 0.5


def _parse_fb_us_market(question: str, team0: str, team1: str):
    ql = question.lower().strip()
    if any(k in ql for k in ["exact margin", "1h", "2h", "1q", "2q", "3q", "4q", "half", "quarter", "touchdown", "yard", "pass", "rush", "recept", "field goal", "kick", "odd", "even"]):
        return None
    if ql == f"{team0.lower()} vs. {team1.lower()}":
        return ("team0_ml", 0.0)
    m_ou = re.search(r"vs\.?.+?:\s*o/u\s*([0-9]+(?:\.[0-9]+)?)$", ql)
    if m_ou:
        return ("over", float(m_ou.group(1)))
    m_sp = re.search(r"spread:\s*(.+?)\s*\(([+-]?[0-9]+(?:\.[0-9]+)?)\)$", ql)
    if m_sp:
        side = _match_team_side(m_sp.group(1), team0, team1)
        if side == "home":
            return ("away_spread", float(m_sp.group(2)))
        if side == "away":
            return ("home_spread", float(m_sp.group(2)))
    return None


def scan_football_us_shadow(tag: str, state, clv_mids=None, live_books=None):
    """Scan liquid NFL/CFB main lines via key-number-adjusted margin PMF in SHADOW MODE only."""
    try:
        r = _http_session().get(
            "https://gamma-api.polymarket.com/events",
            params={"active": "true", "closed": "false", "tag_slug": tag, "limit": 12, "order": "volume24hr", "ascending": "false"},
            timeout=8,
        )
        evs = r.json() if r.status_code == 200 and isinstance(r.json(), list) else []
    except Exception:
        evs = []

    games = []
    for ev in evs:
        title = ev.get("title", "")
        if " vs. " not in title:
            continue
        parts = title.split(" vs. ")
        if len(parts) != 2:
            continue
        t0, t1 = parts[0].strip(), parts[1].strip()
        mkts = []
        n_sp, n_ou = 0, 0
        for m in (ev.get("markets") or []):
            if not _is_future_game(m):
                continue
            parsed = _parse_fb_us_market(m.get("question", ""), t0, t1)
            if not parsed:
                continue
            if parsed[0] in ("home_spread", "away_spread") and n_sp >= 14:
                continue
            if parsed[0] == "over" and n_ou >= 10:
                continue
            try:
                toks = json.loads(m.get("clobTokenIds") or "[]")
            except Exception:
                continue
            if toks:
                if parsed[0] in ("home_spread", "away_spread"):
                    n_sp += 1
                elif parsed[0] == "over":
                    n_ou += 1
                mkts.append({
                    "question": m.get("question", ""),
                    "kind": parsed[0],
                    "param": parsed[1],
                    "token": toks[0],
                    "market_id": str(m.get("id", "")),
                    "game_start_utc": _extract_game_start(m, ev),
                })
        if len(mkts) >= 4:
            games.append({"event": title, "mkts": mkts})

    if not games:
        return [], []

    all_toks = list({m["token"] for g in games for m in g["mkts"]})
    books = {}
    with ThreadPoolExecutor(max_workers=18) as ex:
        futs = {ex.submit(fetch_book, t): t for t in all_toks}
        for fut in as_completed(futs):
            v = fut.result()
            if v:
                books[futs[fut]] = v
                if clv_mids is not None:
                    clv_mids[futs[fut]] = v["mid"]
                if live_books is not None:
                    live_books[futs[fut]] = v

    modeled, shadow_cands = [], []
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    label = f"SHADOW_{tag.upper()}"
    sport_name = f"{tag.upper()} (shadow)"
    default_total = 45.0 if tag == "nfl" else 52.0
    default_sm = 13.5 if tag == "nfl" else 16.5

    for g in games:
        linked = [{**m, **books[m["token"]]} for m in g["mkts"] if m["token"] in books]
        anchors = [x for x in linked if x["spread"] <= 0.04 and x["depth_2c"] >= 100.0 and 0.10 <= x["mid"] <= 0.90]
        margin_anchors = [x for x in anchors if x["kind"] in ("team0_ml", "home_spread", "away_spread")]
        total_anchors = [x for x in anchors if x["kind"] == "over"]
        if len(margin_anchors) < 2:
            continue

        def loss_m(params):
            mm, sm = params
            pmf = _fb_us_margin_pmf(mm, sm, tag)
            return sum(
                (math.log1p(a["depth_2c"]) / max(a["spread"], 0.01))
                * (_fb_us_prob(a["kind"], a["param"], pmf, default_total, 13.0) - a["mid"]) ** 2
                for a in margin_anchors
            )

        res_m = minimize(loss_m, x0=[0.0, default_sm], bounds=[(-30.0, 30.0), (8.0, 24.0)], method="L-BFGS-B")
        mu_margin, sigma_margin = float(res_m.x[0]), float(res_m.x[1])
        pmf = _fb_us_margin_pmf(mu_margin, sigma_margin, tag)

        mu_total, sigma_total = default_total, 13.0
        has_totals = len(total_anchors) >= 1
        if has_totals:
            def loss_t(params):
                mt, st = params
                return sum(
                    (math.log1p(a["depth_2c"]) / max(a["spread"], 0.01))
                    * (_fb_us_prob(a["kind"], a["param"], pmf, mt, st) - a["mid"]) ** 2
                    for a in total_anchors
                )
            res_t = minimize(loss_t, x0=[default_total, 13.0], bounds=[(25.0, 80.0), (8.0, 22.0)], method="L-BFGS-B")
            mu_total, sigma_total = float(res_t.x[0]), float(res_t.x[1])

        w_hi = norm.pdf(_FB_US_GRID, loc=mu_margin, scale=max(sigma_margin, 6.0))
        hi_mult = {3: 3.2, 7: 2.4, 10: 1.6, 14: 1.4} if tag == "nfl" else {3: 2.1, 7: 1.8, 10: 1.4, 14: 1.3}
        for _i, _v in enumerate(_FB_US_GRID):
            _av = int(abs(_v))
            if _av == 0:
                w_hi[_i] = 0.0
            elif _av in hi_mult:
                w_hi[_i] *= hi_mult[_av]
        pmf_hi = (w_hi / w_hi.sum()) if w_hi.sum() > 0 else pmf

        modeled.append({
            "event": g["event"],
            "tag": tag,
            "mu_margin_home": round(mu_margin, 2),
            "sigma_margin": round(sigma_margin, 2),
            "mu_total": round(mu_total, 2),
            "n_anchors": len(anchors),
        })

        for x in linked:
            if x["kind"] == "over" and not has_totals:
                continue
            if x["spread"] > MAX_SPREAD or x["depth_2c"] < MIN_DEPTH_2C_USD:
                continue
            fair_p = _fb_us_prob(x["kind"], x["param"], pmf, mu_total, sigma_total)
            adj_p = max(0.01, fair_p - PROB_HAIRCUT)
            maker_px = round(min(x["bid"] + 0.01, x["ask"] - 0.01), 3) if x["spread"] >= 0.02 else x["bid"]
            if not (0.15 <= maker_px <= 0.85):
                continue
            ev_m = (adj_p / maker_px) - 1.0

            def _fbus_norm() -> float:
                if x["kind"] == "team0_ml":
                    return float(norm.cdf(0.0, loc=mu_margin, scale=sigma_margin))
                if x["kind"] == "home_spread":
                    return float(1.0 - norm.cdf(-x["param"], loc=mu_margin, scale=sigma_margin))
                if x["kind"] == "away_spread":
                    return float(norm.cdf(x["param"], loc=mu_margin, scale=sigma_margin))
                if x["kind"] == "over":
                    return float(1.0 - norm.cdf(x["param"], loc=mu_total, scale=sigma_total))
                return 0.5

            def _fbus_t8() -> float:
                if x["kind"] == "team0_ml":
                    return float(student_t.cdf(0.0, df=8.0, loc=mu_margin, scale=sigma_margin))
                if x["kind"] == "home_spread":
                    return float(1.0 - student_t.cdf(-x["param"], df=8.0, loc=mu_margin, scale=sigma_margin))
                if x["kind"] == "away_spread":
                    return float(student_t.cdf(x["param"], df=8.0, loc=mu_margin, scale=sigma_margin))
                if x["kind"] == "over":
                    return float(1.0 - student_t.cdf(x["param"], df=8.0, loc=mu_total, scale=sigma_total))
                return 0.5

            p_b = _fbus_norm()
            p_c = _fb_us_prob(x["kind"], x["param"], pmf_hi, mu_total, sigma_total)
            p_d = _fbus_t8()
            max_ev_any = _max_ev_across_models(maker_px, [fair_p, p_b, p_c, p_d])

            if 0.0 < max_ev_any <= MAX_SANITY_EV:
                tags = [label]
                if maker_px < MIN_PRICE:
                    tags.append(f"px<{MIN_PRICE}")
                elif maker_px > MAX_PRICE:
                    tags.append(f"px>{MAX_PRICE}")
                if ev_m < MIN_EV_MAKER_ADJ:
                    tags.append(f"ev<{MIN_EV_MAKER_ADJ*100:.0f}%")
                shadow_cands.append(
                    _build_shadow_dict(
                        today_str, sport_name, g["event"], x, maker_px, fair_p, adj_p, ev_m,
                        ",".join(tags), p_b, p_c, p_d, "Norm", "KeyHi", "T8",
                    )
                )

    return modeled, shadow_cands


MLB_RUNS_NB_R = 4.2   # Overdispersed runs per team (Var/Mean ~ 1 + mu/4.2)


def _mlb_prob(lh: float, la: float, kind: str, param: float) -> float:
    """Negative Binomial MLB runs model with extra-innings tie shift (i==j -> +1 run, 50/50)."""
    ks = np.arange(0, 19)
    ph = nbinom.pmf(ks, MLB_RUNS_NB_R, MLB_RUNS_NB_R / (MLB_RUNS_NB_R + max(lh, 0.5)))
    pa = nbinom.pmf(ks, MLB_RUNS_NB_R, MLB_RUNS_NB_R / (MLB_RUNS_NB_R + max(la, 0.5)))
    ph /= ph.sum()
    pa /= pa.sum()
    g = np.outer(ph, pa)
    if kind == "team0_ml":
        return float(np.triu(g, 1).sum() + 0.5 * np.trace(g))
    if kind == "over":
        return float(
            sum(
                g[i, j]
                for i in range(19)
                for j in range(19)
                if (i + j + (1 if i == j else 0)) > param
            )
        )
    if kind == "away_spread":
        return float(
            sum(
                (0.5 * (1.0 if (j + 1 + param > i) else 0.0) + 0.5 * (1.0 if (j + param > i + 1) else 0.0)) * g[i, j]
                if i == j
                else (g[i, j] if j + param > i else 0.0)
                for i in range(19)
                for j in range(19)
            )
        )
    if kind == "home_spread":
        return float(
            sum(
                (0.5 * (1.0 if (i + 1 + param > j) else 0.0) + 0.5 * (1.0 if (i + param > j + 1) else 0.0)) * g[i, j]
                if i == j
                else (g[i, j] if i + param > j else 0.0)
                for i in range(19)
                for j in range(19)
            )
        )
    return 0.5


def _parse_mlb_market(question: str, team0: str, team1: str):
    ql = question.lower().strip()
    if any(k in ql for k in ["1st", "inning", "f5", "first 5", "nrfi", "yrfi", "strikeout", "home run", "total base", "pitcher", "player", "hit", "series", "champion"]):
        return None
    if ql == f"{team0.lower()} vs. {team1.lower()}":
        return ("team0_ml", 0.0)
    m_ou = re.search(r"vs\.?.+?:\s*o/u\s*([0-9]+(?:\.[0-9]+)?)$", ql)
    if m_ou:
        return ("over", float(m_ou.group(1)))
    m_sp = re.search(r"spread:\s*(.+?)\s*\(([+-]?[0-9]+(?:\.[0-9]+)?)\)$", ql)
    if m_sp:
        side = _match_team_side(m_sp.group(1), team0, team1)
        if side == "home":
            return ("away_spread", float(m_sp.group(2)))
        if side == "away":
            return ("home_spread", float(m_sp.group(2)))
    return None


def scan_mlb_shadow(state, clv_mids=None, live_books=None):
    """Scan MLB games (when in season) via overdispersed Negative Binomial + extra-innings shift in SHADOW MODE."""
    try:
        r = _http_session().get(
            "https://gamma-api.polymarket.com/events",
            params={"active": "true", "closed": "false", "tag_slug": "mlb", "limit": 20, "order": "volume24hr", "ascending": "false"},
            timeout=8,
        )
        evs = r.json() if r.status_code == 200 and isinstance(r.json(), list) else []
    except Exception:
        evs = []

    games = []
    for ev in evs:
        title = ev.get("title", "")
        if " vs. " not in title:
            continue
        parts = title.split(" vs. ")
        if len(parts) != 2:
            continue
        t0, t1 = parts[0].strip(), parts[1].strip()
        mkts = []
        for m in (ev.get("markets") or []):
            if not _is_future_game(m):
                continue
            parsed = _parse_mlb_market(m.get("question", ""), t0, t1)
            if not parsed:
                continue
            try:
                toks = json.loads(m.get("clobTokenIds") or "[]")
            except Exception:
                continue
            if toks:
                mkts.append({
                    "question": m.get("question", ""),
                    "kind": parsed[0],
                    "param": parsed[1],
                    "token": toks[0],
                    "market_id": str(m.get("id", "")),
                    "game_start_utc": _extract_game_start(m, ev),
                })
            if len(mkts) >= 20:
                break
        if len(mkts) >= 3:
            games.append({"event": title, "mkts": mkts})

    if not games:
        return [], []

    all_toks = list({m["token"] for g in games for m in g["mkts"]})
    books = {}
    with ThreadPoolExecutor(max_workers=18) as ex:
        futs = {ex.submit(fetch_book, t): t for t in all_toks}
        for fut in as_completed(futs):
            v = fut.result()
            if v:
                books[futs[fut]] = v
                if clv_mids is not None:
                    clv_mids[futs[fut]] = v["mid"]
                if live_books is not None:
                    live_books[futs[fut]] = v

    modeled, shadow_cands = [], []
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    for g in games:
        linked = [{**m, **books[m["token"]]} for m in g["mkts"] if m["token"] in books]
        anchors = [x for x in linked if x["spread"] <= 0.04 and x["depth_2c"] >= 100.0 and 0.10 <= x["mid"] <= 0.90]
        if len(anchors) < 3:
            continue

        def loss(params):
            lh, la = params
            return sum(
                (math.log1p(a["depth_2c"]) / max(a["spread"], 0.01))
                * (_mlb_prob(lh, la, a["kind"], a["param"]) - a["mid"]) ** 2
                for a in anchors
            )

        res = minimize(loss, x0=[4.3, 4.1], bounds=[(1.5, 8.5), (1.5, 8.5)], method="L-BFGS-B")
        lh, la = float(res.x[0]), float(res.x[1])
        modeled.append({"event": g["event"], "tag": "mlb", "lh": round(lh, 2), "la": round(la, 2), "n_anchors": len(anchors)})

        for x in linked:
            if x["spread"] > MAX_SPREAD or x["depth_2c"] < MIN_DEPTH_2C_USD:
                continue
            fair_p = _mlb_prob(lh, la, x["kind"], x["param"])
            adj_p = max(0.01, fair_p - PROB_HAIRCUT)
            maker_px = round(min(x["bid"] + 0.01, x["ask"] - 0.01), 3) if x["spread"] >= 0.02 else x["bid"]
            if not (0.15 <= maker_px <= 0.85):
                continue
            ev_m = (adj_p / maker_px) - 1.0

            def _mlb_alt(mode: str) -> float:
                ks = np.arange(0, 19)
                if mode == "nb28":
                    r_nb = 2.8
                    ph = nbinom.pmf(ks, r_nb, r_nb / (r_nb + max(lh, 0.5)))
                    pa = nbinom.pmf(ks, r_nb, r_nb / (r_nb + max(la, 0.5)))
                else:
                    ph = poisson.pmf(ks, max(lh, 0.5))
                    pa = poisson.pmf(ks, max(la, 0.5))
                ph /= ph.sum()
                pa /= pa.sum()
                gg = np.outer(ph, pa)
                use_ei = mode != "pois"
                if x["kind"] == "team0_ml":
                    return float(np.triu(gg, 1).sum() + 0.5 * np.trace(gg))
                if x["kind"] == "over":
                    return float(sum(gg[i, j] for i in range(19) for j in range(19) if (i + j + (1 if (use_ei and i == j) else 0)) > x["param"]))
                if x["kind"] == "away_spread":
                    return float(sum((0.5 * (1.0 if (j + 1 + x["param"] > i) else 0.0) + 0.5 * (1.0 if (j + x["param"] > i + 1) else 0.0)) * gg[i, j] if (use_ei and i == j) else (gg[i, j] if j + x["param"] > i else 0.0) for i in range(19) for j in range(19)))
                if x["kind"] == "home_spread":
                    return float(sum((0.5 * (1.0 if (i + 1 + x["param"] > j) else 0.0) + 0.5 * (1.0 if (i + x["param"] > j + 1) else 0.0)) * gg[i, j] if (use_ei and i == j) else (gg[i, j] if i + x["param"] > j else 0.0) for i in range(19) for j in range(19)))
                return 0.5

            p_b = _mlb_alt("pois_ei")
            p_c = _mlb_alt("nb28")
            p_d = _mlb_alt("pois")
            max_ev_any = _max_ev_across_models(maker_px, [fair_p, p_b, p_c, p_d])

            if 0.0 < max_ev_any <= MAX_SANITY_EV:
                tags = ["SHADOW_MLB"]
                if maker_px < MIN_PRICE:
                    tags.append(f"px<{MIN_PRICE}")
                elif maker_px > MAX_PRICE:
                    tags.append(f"px>{MAX_PRICE}")
                if ev_m < MIN_EV_MAKER_ADJ:
                    tags.append(f"ev<{MIN_EV_MAKER_ADJ*100:.0f}%")
                shadow_cands.append(
                    _build_shadow_dict(
                        today_str, "MLB (shadow)", g["event"], x, maker_px, fair_p, adj_p, ev_m,
                        ",".join(tags), p_b, p_c, p_d, "PoisEI", "NB28", "PoisP",
                    )
                )

    return modeled, shadow_cands


def scan_nba_rebounds_watchlist(bankroll: float):
    """Return top 6 NBA player rebound reference lines for manual .bet.br checking."""
    p_csv = DATA_DIR / "nba_player_rebounds.csv"
    if not p_csv.exists():
        return []
    today_utc = datetime.now(timezone.utc).strftime("%Y%m%d")
    try:
        r = requests.get(f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={today_utc}", headers=HEADERS, timeout=8)
        evs = r.json().get("events", []) if r.status_code == 200 else []
    except Exception:
        evs = []
    team_match = {}
    for ev in evs:
        comp = (ev.get("competitions") or [{}])[0]
        comps = comp.get("competitors", [])
        if len(comps) != 2:
            continue
        home = next((c for c in comps if c.get("homeAway") == "home"), comps[0]).get("team", {}).get("abbreviation", "")
        away = next((c for c in comps if c.get("homeAway") == "away"), comps[1]).get("team", {}).get("abbreviation", "")
        team_match[home] = (away, 1, f"{away} @ {home}")
        team_match[away] = (home, 0, f"{away} @ {home}")
    if not team_match:
        return []

    df_p = pd.read_csv(p_csv)
    df_p["date_dt"] = pd.to_datetime(df_p["date"])
    df_p = df_p.sort_values(["date_dt", "event_id", "player_id"]).reset_index(drop=True)
    p_rebs, p_mins, p_meta, p_last = defaultdict(list), defaultdict(list), {}, {}
    opp_allowed = defaultdict(list)
    global_rebs = []
    opp_idx = {gd: grp for gd, grp in df_p.groupby(["date_dt", "event_id", "opponent"])["rebounds"].sum().reset_index().groupby("date_dt", sort=True)}
    X_tr, y_tr = [], []
    for gd, day_df in df_p.groupby("date_dt", sort=True):
        all_opp = [x for lst in opp_allowed.values() for x in lst[-25:]]
        lg_opp = float(np.mean(all_opp)) if all_opp else 43.5
        for row in day_df.itertuples(index=False):
            pid = row.player_id
            if len(p_rebs[pid]) >= 6 and np.mean(p_mins[pid][-10:]) >= 24.0 and np.mean(p_rebs[pid][-10:]) >= 3.5:
                m10 = float(np.mean(p_rebs[pid][-10:]))
                r5, r15 = float(np.mean(p_rebs[pid][-5:])), float(np.mean(p_rebs[pid][-15:]))
                rstd = float(np.std(p_rebs[pid][-15:], ddof=1)) if len(p_rebs[pid]) >= 3 else 2.5
                mn10, mn5, mn15 = float(np.mean(p_mins[pid][-10:])), float(np.mean(p_mins[pid][-5:])), float(np.mean(p_mins[pid][-15:]))
                rpm15 = sum(p_rebs[pid][-15:]) / max(sum(p_mins[pid][-15:]), 1.0)
                rpm5 = sum(p_rebs[pid][-5:]) / max(sum(p_mins[pid][-5:]), 1.0)
                oh = opp_allowed[row.opponent][-20:]
                oratio = ((sum(oh) + 12.0 * lg_opp) / (len(oh) + 12.0)) / max(lg_opp, 1.0)
                rest = min(7.0, float((gd - p_last[pid]).days)) if pid in p_last else 2.0
                X_tr.append([m10, r5, r15, rstd, mn10, mn5, mn15, rpm15, rpm5, (0.65*rpm15+0.35*rpm5)*(0.55*mn15+0.45*mn5), oratio, float(row.is_home), float(row.starter), rest])
                y_tr.append(float(row.rebounds))
        for row in day_df.itertuples(index=False):
            p_rebs[row.player_id].append(float(row.rebounds))
            p_mins[row.player_id].append(float(row.minutes))
            p_meta[row.player_id] = {"name": row.player_name, "team": row.team, "starter": int(row.starter)}
            p_last[row.player_id] = gd
            global_rebs.append(float(row.rebounds))
        if gd in opp_idx:
            for r in opp_idx[gd].itertuples(index=False):
                opp_allowed[r.opponent].append(float(r.rebounds))

    X, y = np.asarray(X_tr, float), np.asarray(y_tr, float)
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=80.0)).fit(X, y)
    pois = make_pipeline(StandardScaler(), PoissonRegressor(alpha=0.3, max_iter=300)).fit(X, np.clip(y, 0.0, None))
    arr = np.asarray(global_rebs[-3500:], float)
    alpha = float(np.clip((arr.var(ddof=1) - arr.mean()) / max(arr.mean() ** 2, 1e-6), 0.0, 0.25))
    all_opp = [x for lst in opp_allowed.values() for x in lst[-25:]]
    lg_opp = float(np.mean(all_opp)) if all_opp else 43.5
    today_dt = pd.Timestamp.utcnow().tz_localize(None)

    out = []
    for pid, meta in p_meta.items():
        if meta["team"] not in team_match or len(p_rebs[pid]) < 6 or np.mean(p_mins[pid][-10:]) < 24.0:
            continue
        m10 = float(np.mean(p_rebs[pid][-10:]))
        if m10 < 3.5:
            continue
        opp, is_home, mstr = team_match[meta["team"]]
        r5, r15 = float(np.mean(p_rebs[pid][-5:])), float(np.mean(p_rebs[pid][-15:]))
        rstd = float(np.std(p_rebs[pid][-15:], ddof=1)) if len(p_rebs[pid]) >= 3 else 2.5
        mn10, mn5, mn15 = float(np.mean(p_mins[pid][-10:])), float(np.mean(p_mins[pid][-5:])), float(np.mean(p_mins[pid][-15:]))
        rpm15 = sum(p_rebs[pid][-15:]) / max(sum(p_mins[pid][-15:]), 1.0)
        rpm5 = sum(p_rebs[pid][-5:]) / max(sum(p_mins[pid][-5:]), 1.0)
        oh = opp_allowed[opp][-20:]
        oratio = ((sum(oh) + 12.0 * lg_opp) / (len(oh) + 12.0)) / max(lg_opp, 1.0)
        rest = min(7.0, max(1.0, float((today_dt - p_last[pid]).days)))
        xr = np.asarray([[m10, r5, r15, rstd, mn10, mn5, mn15, rpm15, rpm5, (0.65*rpm15+0.35*rpm5)*(0.55*mn15+0.45*mn5), oratio, float(is_home), float(meta["starter"]), rest]])
        mu = float(np.clip(0.55 * float(ridge.predict(xr)[0]) + 0.45 * float(pois.predict(xr)[0]), 0.5, 25.0))
        line = math.floor(m10) + 0.5
        p_over = 1.0 - float(nbinom.cdf(int(math.floor(line)), 1.0 / alpha, (1.0 / alpha) / ((1.0 / alpha) + mu))) if alpha > 1e-6 else 1.0 - float(poisson.cdf(int(math.floor(line)), mu))
        p_under = 1.0 - p_over
        side = "Over" if p_over >= p_under else "Under"
        best_p = max(0.05, max(p_over, p_under) - PROB_HAIRCUT)  # Haircutted prob!
        if 0.42 <= best_p <= 0.72:
            out.append({
                "player": meta["name"], "match": mstr, "lean": f"{side} {line}",
                "avg_l10": round(m10, 1), "proj_v2": round(mu, 1),
                "adj_p_pct": round(best_p * 100.0, 1),
                "min_odd_ev4": round(1.04 / best_p, 2),
                "stake_usd": round(min(bankroll * 0.02, 2.00), 2),
            })
    out.sort(key=lambda x: abs(x["proj_v2"] - x["avg_l10"]), reverse=True)
    return out[:6]


def print_status():
    st = read_bankroll_state()
    print("=== Sports EV Lab — Real-World Ledger Status (v2 Paper Realista) ===")
    print(f"Ledger:         {LEDGER_PATH}")
    print(f"Bankroll (net): ${st['bankroll']:.2f} (Depósito ${GROSS_DEPOSIT_USD:.2f} − {FX_ONRAMP_DRAG_PCT:.0f}% FX/rede = ${START_BANKROLL:.2f} | Peak: ${st['peak']:.2f})")
    print(f"Current DD:     {st['dd_pct']:.2f}% (Max DD: {st['max_dd_pct']:.2f}% | Stop-DD limit: {STOP_DD_PCT:.0f}%)")
    print(f"Open/Fill/Setl: {st['n_open']} open | {st['n_pending']} filled | {st['n_settled']} settled | {st['n_expired']} expired (GTD pré-jogo)")
    print(f"Fill Rate:      {st['fill_rate_pct']:.1f}% | Adverse Fills: {st['n_adverse']} | Realized ROI: {st['roi_pct']:+.2f}%")
    print(f"Today exposure: ${st['today_exposure']:.2f} / ${st['bankroll']*MAX_DAILY_PCT:.2f} ({st['today_orders']}/{MAX_DAILY_ORDERS} orders)")
    print(f"Open exposure:  ${st['open_exposure']:.2f} / ${st['bankroll']*MAX_TOTAL_EXPOSURE_PCT:.2f} ({st['open_orders_total']}/{MAX_TOTAL_OPEN_ORDERS} active across all days)")
    print(f"Status:         {'PAUSED (STOP-DD HIT)' if st['paused'] else 'ACTIVE'}")

    ensure_ledger(allow_v2_reset=False)
    df = pd.read_csv(LEDGER_PATH)
    if df.empty:
        print("\nNenhuma ordem registrada ainda na banca principal (fase v2 recém-iniciada).")
    else:
        sections = [
            ("ABERTAS (aguardando fill CLOB pré-jogo)", ["OPEN_ORDER"]),
            ("PREENCHIDAS PRÉ-JOGO (aguardando resultado)", ["PENDING"]),
            ("LIQUIDADAS (WIN / LOSS)", ["WIN", "LOSS"]),
            ("CANCELADAS NO KICKOFF SEM FILL (GTD)", ["EXPIRED_UNFILLED"]),
        ]
        for title, statuses in sections:
            sub = df[df["status"].isin(statuses)]
            if sub.empty:
                continue
            print(f"\n--- {title} ({len(sub)}) ---")
            for _, r in sub.iterrows():
                pnl = pd.to_numeric(r.get("pnl_usd", 0.0), errors="coerce")
                pnl = 0.0 if pd.isna(pnl) else float(pnl)
                ev = pd.to_numeric(r.get("ev_adj_pct", 0.0), errors="coerce")
                ev = 0.0 if pd.isna(ev) else float(ev)
                adv = " [ADVERSE]" if str(r.get("adverse_flag", "0")) in ("1", "1.0") else ""
                print(
                    f"  [{r['date_utc']}] {r['status']}{adv} | {r['event']} | {r['pick']} "
                    f"@ {float(r['exec_price']):.2f} | EV {ev:+.1f}% | Stake ${float(r['stake_usd']):.2f} | PnL ${pnl:+.2f}"
                )

    simulate_and_print_paper_portfolios(print_out=True)
    print_shadow_summary()
    print_ab_scoreboard()
    print_pinn_summary()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--status", action="store_true", help="Show paper-trade ledger, 7 isolated $100 portfolios & status")
    parser.add_argument("--ab", action="store_true", help="Show paired A/B/C/D model tournament scoreboard")
    args = parser.parse_args()
    if args.status:
        print_status()
        return
    if args.ab:
        print_ab_scoreboard()
        return

    t_start = time.time()
    # One-time archive of old v1 CSVs into data/archive_v1/ and clean reset to v2 realistic schema
    ensure_v2_realistic_reset()
    st_init = read_bankroll_state()

    clv_mids = {}
    live_books = {}
    pinn_pool = []

    # 1. Scan all live pre-kickoff Polymarket sports books first (populates live_books & clv_mids once!)
    modeled, approved, flagged, shadow_candidates = scan_football_polymarket(
        st_init, clv_mids=clv_mids, live_books=live_books, pinn_pool=pinn_pool
    )
    nhl_modeled, nhl_approved, nhl_flagged, nhl_shadow_cands = scan_nhl_polymarket(
        st_init, clv_mids=clv_mids, live_books=live_books
    )
    nba_modeled, nba_shadow_cands = scan_basketball_polymarket_shadow(
        "nba", st_init, clv_mids=clv_mids, live_books=live_books, pinn_pool=pinn_pool
    )
    ncaab_modeled, ncaab_shadow_cands = scan_basketball_polymarket_shadow(
        "ncaab", st_init, clv_mids=clv_mids, live_books=live_books, pinn_pool=pinn_pool
    )
    nfl_modeled, nfl_shadow_cands = scan_football_us_shadow(
        "nfl", st_init, clv_mids=clv_mids, live_books=live_books
    )
    cfb_modeled, cfb_shadow_cands = scan_football_us_shadow(
        "cfb", st_init, clv_mids=clv_mids, live_books=live_books
    )
    mlb_modeled, mlb_shadow_cands = scan_mlb_shadow(
        st_init, clv_mids=clv_mids, live_books=live_books
    )

    # 2. Check fills/GTD-expirations/resolutions on PREVIOUSLY resting orders BEFORE appending new orders
    #    (zero same-tick self-fills + zero duplicate CLOB requests for active pre-match tokens!)
    n_filled, n_expired, n_adverse = check_open_maker_orders(live_books=live_books)
    n_settled_now = auto_settle_pending()
    sh_settled_now, sh_active, sh_settled_total, clv_updated = update_and_settle_shadow(
        clv_mids=clv_mids, live_books=live_books
    )
    st = read_bankroll_state()

    print(f"=== Sports EV Lab — Daily Real-World Scanner v2 ({datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}) ===")
    if n_filled or n_expired or n_settled_now or sh_settled_now:
        print(
            f"Ciclo CLOB pré-jogo: {n_filled} filled ({n_adverse} adverse) | {n_expired} GTD expired | "
            f"{n_settled_now} liquidados | shadow Maker: {sh_settled_now} liquidados"
        )
    print(
        f"Bankroll (net -4% FX): ${st['bankroll']:.2f} | DD: {st['dd_pct']:.2f}% | Stop-DD: {STOP_DD_PCT:.0f}% | "
        f"FillRate: {st['fill_rate_pct']:.1f}% | Status: {'PAUSED' if st['paused'] else 'ACTIVE'}\n"
    )

    if st["paused"]:
        print("STOP-DRAWDOWN TRIGGERED — No new entries allowed until manual model review.")
        return

    # 3. Append new shadow resting orders (SHADOW_ORDER — must fill on CLOB in a future pre-kickoff cycle!)
    sh_added = append_shadow_candidates(shadow_candidates)
    print(f"[1] POLYMARKET FUTEBOL GLOBAL (Dixon-Coles, 24 ligas/copas verificadas, |spread| <= {MAX_ABS_SPREAD_LINE}, >= {MIN_ANCHORS} âncoras, spread <= {MAX_SPREAD}, haircut -{PROB_HAIRCUT*100:.1f}pp, band {MIN_PRICE}-{MAX_PRICE}):")
    print(f"    Jogos qualificados analisados: {len(modeled)}")
    print(f"    Shadow Realista (ordens GTD pré-jogo): +{sh_added} novas | {sh_active + sh_added} ativas | {sh_settled_total} fills liquidados")
    for m in modeled:
        print(f"      - {m['event']} [{m['tag']}] -> λ={m['lh']:.2f}/{m['la']:.2f} ({m['n_anchors']} âncoras)")

    nhl_sh_added = append_shadow_candidates(nhl_shadow_cands)
    print(f"\n[2] POLYMARKET NHL (OT-Shift Poisson) — PAPER SHADOW REALISTA:")
    print(f"    Jogos qualificados analisados: {len(nhl_modeled)} | Alertas >=3%: {len(nhl_approved)} | Ordens EV>0%: {len(nhl_shadow_cands)} (+{nhl_sh_added} novas)")
    for m in nhl_modeled:
        print(f"      - {m['event']} [nhl] -> λ={m['lh']:.2f}/{m['la']:.2f} ({m['n_anchors']} âncoras)")

    nba_sh_added = append_shadow_candidates(nba_shadow_cands)
    print(f"\n[2b] POLYMARKET NBA (Student-t df={NBA_MARGIN_DF:.0f}/{NBA_TOTAL_DF:.0f}) — PAPER SHADOW REALISTA:")
    print(f"    Jogos qualificados analisados: {len(nba_modeled)} | Ordens EV>0%: {len(nba_shadow_cands)} (+{nba_sh_added} novas)")
    for m in nba_modeled:
        print(f"      - {m['event']} [nba] -> margin_home={m['mu_margin_home']:+.1f} (σ={m['sigma_margin']:.1f}) | total={m['mu_total']:.1f} (σ={m['sigma_total']:.1f}) ({m['n_anchors']} âncoras)")

    ncaab_sh_added = append_shadow_candidates(ncaab_shadow_cands)
    print(f"\n[2b2] POLYMARKET NCAAB (40-min College Basketball, Student-t) — PAPER SHADOW REALISTA:")
    print(f"    Jogos qualificados analisados: {len(ncaab_modeled)} | Ordens EV>0%: {len(ncaab_shadow_cands)} (+{ncaab_sh_added} novas)")
    for m in ncaab_modeled:
        print(f"      - {m['event']} [ncaab] -> margin_home={m['mu_margin_home']:+.1f} (σ={m['sigma_margin']:.1f}) | total={m['mu_total']:.1f} (σ={m['sigma_total']:.1f}) ({m['n_anchors']} âncoras)")

    nfl_sh_added = append_shadow_candidates(nfl_shadow_cands)
    print(f"\n[2c] POLYMARKET NFL (key-numbers 3/7/10/14) — PAPER SHADOW REALISTA:")
    print(f"    Jogos qualificados analisados: {len(nfl_modeled)} | Ordens EV>0%: {len(nfl_shadow_cands)} (+{nfl_sh_added} novas)")
    for m in nfl_modeled:
        print(f"      - {m['event']} [nfl] -> margin_home={m['mu_margin_home']:+.1f} (σ={m['sigma_margin']:.1f}) | total={m['mu_total']:.1f} ({m['n_anchors']} âncoras)")

    cfb_sh_added = append_shadow_candidates(cfb_shadow_cands)
    print(f"\n[2d] POLYMARKET CFB (key-numbers 3/7/10/14) — PAPER SHADOW REALISTA:")
    print(f"    Jogos qualificados analisados: {len(cfb_modeled)} | Ordens EV>0%: {len(cfb_shadow_cands)} (+{cfb_sh_added} novas)")
    for m in cfb_modeled:
        print(f"      - {m['event']} [cfb] -> margin_home={m['mu_margin_home']:+.1f} (σ={m['sigma_margin']:.1f}) | total={m['mu_total']:.1f} ({m['n_anchors']} âncoras)")

    mlb_sh_added = append_shadow_candidates(mlb_shadow_cands)
    if mlb_modeled:
        print(f"\n[2e] POLYMARKET MLB (NegBin + extra-innings) — PAPER SHADOW REALISTA:")
        print(f"    Jogos qualificados analisados: {len(mlb_modeled)} | Ordens EV>0%: {len(mlb_shadow_cands)} (+{mlb_sh_added} novas)")
    else:
        print(f"\n[2e] POLYMARKET MLB — aguardando início da temporada (0 jogos futuros)")

    print(f"    CLV honesto (mid-to-mid) atualizado em {clv_updated} ordens pré-jogo no shadow_log.csv")

    # 2f. Pinnacle (PinnFeed) no-vig vs ALL liquid Football + NBA + NCAAB markets (0 extra API calls!)
    pinn_setl_now, pinn_active, pinn_setl_total = update_and_settle_pinn_shadow(
        clv_mids=clv_mids, live_books=live_books
    )
    pinn_enabled, pinn_matched, pinn_added = scan_pinnacle_shadow(pinn_pool, clv_mids=clv_mids)
    if pinn_enabled:
        print(
            f"\n[2f] PINNACLE (PinnFeed) vs POLYMARKET — PAPER SHADOW REALISTA (pinnacle_shadow.csv): "
            f"{pinn_matched} mercados líquidos casados (Futebol+NBA+NCAAB) | +{pinn_added} novas ordens | "
            f"{pinn_active + pinn_added} ativas | {pinn_setl_total} fills liquidados (+{pinn_setl_now} agora)"
        )
    else:
        print("\n[2f] PINNACLE (PinnFeed) — aguardando chave local (PINNFEED_API_KEY ou pinnfeed_key.txt)")

    all_flagged = flagged + nhl_flagged

    # 4. Log ONLY calibrated Global Football signals as OPEN_ORDER (strict GTD pre-kickoff, max 1 per fixture!)
    rem_exp = max(0.0, st["bankroll"] * MAX_DAILY_PCT - st["today_exposure"])
    rem_orders = max(0, MAX_DAILY_ORDERS - st["today_orders"])
    rem_total_exp = max(0.0, st["bankroll"] * MAX_TOTAL_EXPOSURE_PCT - st["open_exposure"])
    rem_total_orders = max(0, MAX_TOTAL_OPEN_ORDERS - st["open_orders_total"])
    logged = []
    for rec in approved:
        ep_key = f"{rec['event']}|{rec['pick']}"
        mid_id = str(rec.get("market_id", "")).strip()
        kday = str(rec.get("game_start_utc", ""))[:10]
        fix_key = f"{kday if len(kday) == 10 else rec['date_utc']}|{rec['event']}"
        if (
            ep_key in st["existing_keys"]
            or (mid_id and mid_id in st["existing_mids"])
            or fix_key in st["existing_fixtures"]
            or rem_orders <= 0
            or rem_total_orders <= 0
            or rec["stake_usd"] > rem_exp
            or rec["stake_usd"] > rem_total_exp
        ):
            continue
        with open(LEDGER_PATH, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([rec[c] for c in LEDGER_COLS[:-2]] + ["OPEN_ORDER", "0.00"])
        st["existing_keys"].add(ep_key)
        if mid_id:
            st["existing_mids"].add(mid_id)
        st["existing_fixtures"].add(fix_key)
        rem_exp -= rec["stake_usd"]
        rem_orders -= 1
        rem_total_exp -= rec["stake_usd"]
        rem_total_orders -= 1
        logged.append(rec)
        send_telegram(
            f"ORDEM ABERTA GTD PRÉ-JOGO (MAKER 0%) [{rec['sport']}]\n"
            f"{rec['event']}\n"
            f"{rec['pick']} @ {rec['exec_price']:.2f} (odd {rec['eff_odd']:.2f})\n"
            f"Fair {rec['fair_p_pct']:.1f}% -> Adj {rec['adj_p_pct']:.1f}% | EV {rec['ev_adj_pct']:+.2f}%\n"
            f"Stake: ${rec['stake_usd']:.2f} ({rec['shares']:.1f} sh) — cancela no kickoff se não pegar fill"
        )

    print(f"\n    SINAIS FUTEBOL APROVADOS (EV_Maker ajustado >= +{MIN_EV_MAKER_ADJ*100:.0f}%): {len(approved)} | Novos registrados: {len(logged)}")
    for r in approved:
        print(f"      [MAKER 0%] [{r['sport']}] {r['event']} | {r['pick']} @ {r['exec_price']:.2f} (odd {r['eff_odd']:.2f}) | Fair {r['fair_p_pct']:.1f}% -> Adj {r['adj_p_pct']:.1f}% | EV {r['ev_adj_pct']:+.2f}% | Stake ${r['stake_usd']:.2f} ({r['shares']:.1f} sh)")
    if all_flagged:
        print(f"    Bloqueados por FLAG_NEWS_CHECK (EV > +{MAX_SANITY_EV*100:.0f}%): {len(all_flagged)}")

    # 5. Print live table of 11 isolated $100 ($96.00 net) realistic paper portfolios + compute A..F matrix
    portfolios_100 = simulate_and_print_paper_portfolios(print_out=True)
    ab_portfolios_100 = simulate_and_print_ab_portfolios(print_out=False)

    # 6. NBA Player Rebounds watchlist for manual .bet.br odds check
    nba_watch = scan_nba_rebounds_watchlist(st["bankroll"])
    print(f"\n[3] WATCHLIST NBA REBOTES (PAPER TRADING em casas .bet.br — conferir odd real >= Min Odd):")
    for w in nba_watch:
        print(f"      {w['player'][:20]:<21} {w['match']:<11} {w['lean']:<10} (L10 {w['avg_l10']} | v2 {w['proj_v2']}) | AdjP {w['adj_p_pct']:.1f}% | MinOdd +4%: {w['min_odd_ev4']:.2f} | Stake ${w['stake_usd']:.2f}")

    out_path = OUT_DIR / "daily_scan_latest.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "schema_version": "v2_realistic_gtd",
            "bankroll_state": {k: v for k, v in st.items() if not isinstance(v, set)},
            "paper_portfolios_100usd": portfolios_100,
            "ab_portfolios_100usd": ab_portfolios_100,
            "football_modeled": modeled,
            "football_approved_maker": approved,
            "nhl_modeled": nhl_modeled,
            "nhl_approved_maker": nhl_approved,
            "nhl_shadow_count": len(nhl_shadow_cands),
            "nba_modeled": nba_modeled,
            "nba_shadow_count": len(nba_shadow_cands),
            "ncaab_modeled": ncaab_modeled,
            "ncaab_shadow_count": len(ncaab_shadow_cands),
            "nfl_modeled": nfl_modeled,
            "nfl_shadow_count": len(nfl_shadow_cands),
            "cfb_modeled": cfb_modeled,
            "cfb_shadow_count": len(cfb_shadow_cands),
            "mlb_modeled": mlb_modeled,
            "mlb_shadow_count": len(mlb_shadow_cands),
            "pinnacle_matched_count": pinn_matched,
            "flagged_news": all_flagged,
            "nba_betbr_watchlist": nba_watch,
        }, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {out_path}\nLedger: {LEDGER_PATH}\nTempo total da rodada: {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()

