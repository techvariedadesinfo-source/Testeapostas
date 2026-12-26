#!/usr/bin/env python3
"""
Sports EV Lab — NHL Totals Calibration (Poisson vs Negative Binomial)
Tests why plain Poisson produced O/U 7.5 tail bias in Polymarket shadow alerts.
Uses chronological 60/40 split on data/nhl_games.csv (no data leakage).
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import nbinom, poisson

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "nhl_games.csv"


def fit_nbinom_r(y: np.ndarray, mu: float) -> float:
    """MLE for Negative Binomial dispersion r given fixed mean mu."""
    def nll(r: float) -> float:
        p = r / (r + mu)
        return float(-nbinom.logpmf(y, r, p).sum())
    res = minimize_scalar(nll, bounds=(1.5, 200.0), method="bounded")
    return float(res.x)


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def main():
    df = pd.read_csv(DATA_PATH).sort_values("date").reset_index(drop=True)
    df["total_goals"] = pd.to_numeric(df["total_goals"], errors="coerce")
    df = df.dropna(subset=["total_goals"]).reset_index(drop=True)

    y_all = df["total_goals"].to_numpy(dtype=float)
    split = int(len(df) * 0.60)
    train = df.iloc[:split].copy()
    test = df.iloc[split:].copy()

    y_tr = train["total_goals"].to_numpy(dtype=float)
    y_te = test["total_goals"].to_numpy(dtype=float)

    mu_tr = float(y_tr.mean())
    var_tr = float(y_tr.var(ddof=1))
    disp_ratio = var_tr / mu_tr
    r_hat = fit_nbinom_r(y_tr, mu_tr)
    p_hat = r_hat / (r_hat + mu_tr)

    print("=== NHL Totals Distribution Diagnostics (1,808 games) ===")
    print(f"Train N={len(train)} ({train['date'].min()} -> {train['date'].max()}) | Test N={len(test)} ({test['date'].min()} -> {test['date'].max()})")
    print(f"Mean total goals (train): {mu_tr:.3f} | Variance: {var_tr:.3f} | Var/Mean: {disp_ratio:.3f}")
    if disp_ratio > 1.05:
        print(f"  -> OVERDISPERSION detected (var/mean={disp_ratio:.3f} > 1). Plain Poisson underestimates tails!")
    elif disp_ratio < 0.95:
        print(f"  -> UNDERDISPERSION detected (var/mean={disp_ratio:.3f} < 1). Plain Poisson OVERestimates tails!")
    else:
        print(f"  -> Near-equidispersion (var/mean={disp_ratio:.3f} ~ 1.0).")
    print(f"Fitted NegBin dispersion r={r_hat:.2f} (p={p_hat:.4f})")

    # Exact OT/SO-shifted independent Poisson:
    # Regulation ties (i == j) always resolve with +1 goal in OT/shootout -> odd total 2*i + 1
    mu_h = float(train["home_goals"].mean())
    mu_a = float(train["away_goals"].mean())
    # Note: raw home_goals/away_goals in data already include OT goals, so optimize reg lambda slightly below
    # Scale regulation mean so post-OT expected total matches observed mu_tr
    p_tie_approx = float(sum(poisson.pmf(i, mu_h * 0.96) * poisson.pmf(i, mu_a * 0.96) for i in range(13)))
    scale = max(0.80, (mu_tr - p_tie_approx) / mu_tr)
    lh_reg, la_reg = mu_h * scale, mu_a * scale
    g_reg = np.outer([poisson.pmf(i, lh_reg) for i in range(15)], [poisson.pmf(j, la_reg) for j in range(15)])
    ot_total_pmf = np.zeros(32)
    for i in range(15):
        for j in range(15):
            if i == j:
                ot_total_pmf[i + j + 1] += g_reg[i, j]
            else:
                ot_total_pmf[i + j] += g_reg[i, j]
    ot_total_pmf /= ot_total_pmf.sum()
    p_tie_reg = float(np.trace(g_reg))
    print(f"OT-Shift Poisson: lh_reg={lh_reg:.3f}, la_reg={la_reg:.3f}, implied P(OT/SO)={p_tie_reg*100:.1f}%")

    print("\n--- Out-of-Sample Calibration vs Empirical Test Rate ---")
    print(f"{'Line':<10} {'Empirical':>10} {'Poisson':>10} {'Pois Err':>10} {'OT-Shift':>10} {'OT Err':>10} {'Brier P':>10} {'Brier OT':>10} {'Brier NB':>10}")
    for line in [4.5, 5.5, 6.5, 7.5, 8.5]:
        k = int(np.floor(line))
        emp = float((y_te > line).mean())
        p_pois = float(1.0 - poisson.cdf(k, mu_tr))
        p_nb = float(1.0 - nbinom.cdf(k, r_hat, p_hat))
        p_ot = float(ot_total_pmf[k + 1:].sum())
        y_bin = (y_te > line).astype(float)
        bp = brier(np.full_like(y_bin, p_pois), y_bin)
        bot = brier(np.full_like(y_bin, p_ot), y_bin)
        bnb = brier(np.full_like(y_bin, p_nb), y_bin)
        print(f"Over {line:<4.1f} {emp*100:>9.2f}% {p_pois*100:>9.2f}% {(p_pois-emp)*100:>+9.2f}pp {p_ot*100:>9.2f}% {(p_ot-emp)*100:>+9.2f}pp {bp:>10.5f} {bot:>10.5f} {bnb:>10.5f}")

    # Score distribution comparison for exact tail check (2..11)
    print("\n--- Exact Total Goals Distribution (Test Set: Odd OT/SO Spikes) ---")
    print(f"{'Goals':<8} {'Empirical':>10} {'Poisson':>10} {'OT-Shift':>10} {'NegBin':>10}")
    for g in range(2, 12):
        emp = float((y_te == g).mean())
        pp = float(poisson.pmf(g, mu_tr))
        pot = float(ot_total_pmf[g])
        pn = float(nbinom.pmf(g, r_hat, p_hat))
        print(f"{g:<8} {emp*100:>9.2f}% {pp*100:>9.2f}% {pot*100:>9.2f}% {pn*100:>9.2f}%")


if __name__ == "__main__":
    main()
