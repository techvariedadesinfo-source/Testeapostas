# SPEC.md — Próxima Estrutura do Sports EV Lab

Rascunho orientado a especificação (Spec-Driven) para a revisão pós-rodada de `paper_trades_v3.csv`.

## 1. Objetivo
Decidir, com dados reais de forward test, a arquitetura final para escalar do paper trading (\$100 brutos / \$96 líquidos) para operação disciplinada com EV positivo e Drawdown controlado.

## 2. Hipóteses a Testar na Revisão
1. **Concentração de preço/handicap:** os primeiros sinais de futebol se concentraram em handicaps esticados (`-2.5`, `-3.5`) e preços baixos (`0.22–0.42`). Comparar Brier Score e ROI por faixa de preço (`0.22–0.35`, `0.35–0.55`, `0.55–0.78`) e por tipo de mercado (`Moneyline`, `Draw`, `Spread`, `O/U`).
2. **Teto global de exposição:** hoje há limite diário (`MAX_DAILY_PCT = 7.5%`, `MAX_DAILY_ORDERS = 3`), mas sem limite global somando dias anteriores. Definir `MAX_TOTAL_EXPOSURE_PCT` (ex.: `15%–20%` da banca líquida) e `MAX_TOTAL_OPEN_ORDERS`.
3. **NHL (shadow → produção):** recalibrar `data/nhl_games.csv` usando Negative Binomial + ajuste de overtime/empty-net para eliminar o viés observado em `O/U 7.5`.
4. **Triagem de notícias (`FLAG_NEWS_CHECK`):** criar checagem automática binária (`Sim/Não` + confiança) para sinais com `EV > 25%` ou grandes movimentos pré-jogo (ex.: `Benfica vs. Sporting CP`).

## 3. Critério Go / No-Go (Dinheiro Real)
- Amostra mínima: **30–50 trades liquidados** (idealmente ≥ 100 para confiança maior).
- **Brier Score** do modelo ≤ Brier implícito do fechamento / mercado.
- **Fill Rate** ≥ 50% com **adverse selection** baixa (`adverse_flag` controlado).
- **ROI realizado** positivo após fricção (spread + FX) e **Max DD** < 20%.

## 4. Fora de Escopo (por enquanto)
- Auto-execução com chave privada real dentro deste repositório público.
- Ativar mercados ilíquidos (player props na Polymarket, esports sem liquidez, NFL/NBA Normal sem correção de cauda).
- Upload automático para Google Drive sem pedido explícito.
