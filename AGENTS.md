# AGENTS.md — Sports EV Lab

Projeto quantitativo para testar e operar modelos +EV / baixo drawdown na Polymarket (Maker 0% fee) e watchlist NBA Rebotes (`.bet.br`).

- **Repo:** `techvariedadesinfo-source/Testeapostas`
- **Runner ativo:** PC Windows (`C:\Users\luizf\Documents\Testeapostas\iniciar_scanner.bat`, a cada 15 min com auto-push)
- **GitHub Actions:** desativado manualmente (não reativar sem pedido explícito)
- **Idioma das respostas:** Português do Brasil (direto, sem hype, escapar `\$` literal)

## Regras Inegociáveis
1. **Autonomia estatística:** implementar sem perguntar qualquer mudança comprovadamente favorável a EV e/ou redução de DD (nunca ativar modelo não calibrado no ledger real).
2. **Integridade do Git:** o PC dá auto-push em `data/paper_trades_v3.csv` e `results/daily_scan_latest.json`. **Nunca editar/commitar** esses 2 arquivos da VM; sempre rodar `git pull --ff-only origin main` antes de inspecionar ou alterar código.
3. **Google Drive:** não subir nem atualizar arquivos no Drive (`SportsEVLab`) até o usuário pedir explicitamente.
4. **Proteção de execução:** só avaliar jogos futuros (`gameStartTime > now + 10 min`), `MAX_ORDERS_PER_EVENT = 1`, `MAX_SANITY_EV = 0.25` (`FLAG_NEWS_CHECK`) e `STOP_DD_PCT = 20%`.
5. **Segurança:** nunca pedir nem versionar chaves privadas, tokens ou credenciais. Nunca misturar paper fills com resultados líquidos reais sem citar fricção (seleção adversa, fila, FX BRL→USDC).
6. **Evidence-backed:** toda recomendação de ajuste precisa citar métricas reais do ledger ou backtest (Brier Score, ROI, Fill Rate, Adverse Fills, DD, Calmar).

## Tabela de Roteamento (Modelo / Fluxo)
| Tarefa | Melhor abordagem | Por quê |
|---|---|---|
| Arquitetura, calibração Python (Poisson/NegBin/Normal), refatoração | `Gemini` (tier principal / raciocínio médio-alto) | Precisão estatística e código limpo |
| Leitura de arquivos, busca no repo, `--status`, checagens rápidas | Subagente leve / `research` (estilo *Hydrogen*) | Baixo custo e contexto principal limpo |
| Triagem binária de anomalias (`FLAG_NEWS_CHECK`, notícias/desfalques) | Rubrica binária rápida (Sim/Não + score 0–1) | Filtra armadilhas de book antes de entrar no ledger |
| Calibração paralela (NHL + NBA + NFL + Futebol ao mesmo tempo) | Subagentes paralelos ou `/swarm` | Isola cada esporte sem poluir o contexto |
| Verificação visual de dashboards HTML ou posts/páginas dinâmicas | Subagente `browser` | Inspeção real da tela, sem depender de curl |

## Comandos Essenciais
```bash
# Atualizar estado vindo do PC
git pull --ff-only origin main

# Status completo da banca, fill rate, abertas/liquidadas/expiradas
.venv/bin/python3 daily_scanner.py --status

# Rodada única do scanner (apenas para teste local; não commitar data/results da VM)
.venv/bin/python3 daily_scanner.py
```

## Skills Relacionadas
- `sports-ev-checkup`: puxa o último scan do PC, audita `paper_trades_v3.csv`, checa `FLAG_NEWS_CHECK` e aponta desvios estatísticos ou ajustes de EV/DD.
