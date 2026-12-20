# Sports EV Lab

Pipeline quantitativo realista focado em **EV líquido**, **Calmar Ratio** e **baixo Drawdown** usando dados reais da **Polymarket (CLOB)**, **ESPN API** e **football-data.co.uk (odds reais de fechamento)**.

## Estrutura dos arquivos

- `daily_scanner.py` — **scanner diário unificado** (produção / *paper trading*):
  - **Futebol (Polymarket `Dixon-Coles Poisson`, `ρ = -0,08`):** extrai `(λ_casa, λ_fora)` das linhas líquidas (`≥ 6` âncoras pré-jogo), aplica **desconto conservador (*haircut*) de `-1,0 p.p.`** na probabilidade, exige `spread ≤ 3¢`, profundidade `≥ $50`, faixa de preço `0,22–0,78`, `EV_Maker ≥ +3%` (`0%` taxa) e bloqueia `EV > +25%` (`FLAG_NEWS_CHECK`).
  - **Gestão de risco automática (`$100`):** `1/4 Kelly` (teto `2,5%` = `$2,50` por ordem), teto diário de `7,5%` (`$7,50` / máx. 3 ordens) e **Stop-Drawdown automático em `-20%` (`$80`)**.
  - **Watchlist NBA Rebotes (`.bet.br`):** modelo `Ridge + PoissonRegressor` com `Min Odd +4% EV` (já com haircut de `-1,0 p.p.`) para conferência manual em casas `.bet.br`.
- `data/paper_trades_v3.csv` — diário idempotente de *paper trading* (altere `status` para `WIN`/`LOSS` e preencha `pnl_usd` ao encerrar o jogo).
- `fetch_data.py` & `fetch_v3_data.py` — coleta de dados históricos reais (futebol com odds Pinnacle/Avg, NBA boxscores, NHL).
- `backtest.py`, `backtest_v2.py`, `backtest_v3_real_odds.py` — backtests *walk-forward* sem vazamento temporal.
- `audit_polymarket_liquidity.py` — auditoria de liquidez/spread CLOB em 13 categorias (esportes + e-sports).
- `polymarket_nba_inversion.py` & `polymarket_nfl_inversion.py` — scanners experimentais (mantidos fora da entrada automática devido a vieses de prorrogação/key numbers `3` e `7`).

## Como rodar

```bash
# 1. Instalar dependências (Python 3.10+)
pip install pandas numpy scipy scikit-learn requests

# 2. Rodar o scanner diário (recomendado: 45–60 min antes dos jogos)
python daily_scanner.py

# 3. Ver banca, ROI, drawdown e status do Stop-DD
python daily_scanner.py --status
```

No **Google Colab**, basta subir os arquivos e rodar `!pip install pandas numpy scipy scikit-learn requests` antes de `!python daily_scanner.py`.

> **Aviso:** Este projeto é uma ferramenta estatística e de *paper trading*, não é recomendação financeira ou de apostas. Todo resultado individual envolve risco de perda.
