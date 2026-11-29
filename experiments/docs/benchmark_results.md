# Relatório de Experimentos - Jogo Isolation

## Experimento 1: Comparativo Minimax Puro vs. Poda Alfa-Beta

| Profundidade (d) | Nós (Puro) | Nós (Alfa-Beta) | Redução de Nós (%) | Tempo (Puro) | Tempo (Alfa-Beta) |
|------------------|------------|-----------------|-------------------|--------------|-------------------|
| d=1 | 15 | 15 | 0.00% | 0.30 ms | 0.33 ms |
| d=2 | 199 | 174 | 12.56% | 3.11 ms | 2.80 ms |
| d=3 | 2735 | 1510 | 44.79% | 50.00 ms | 31.11 ms |
| d=4 | 35519 | 4739 | 86.66% | 550.92 ms | 85.58 ms |

## Experimento 2: Torneio de Agentes (Troca de Lances)

- **Partida 1 (P1: Alfa-Beta | P2: Puro):** Vencedor: Alfa-Beta (19 jogadas)
- **Partida 2 (P1: Puro | P2: Alfa-Beta):** Vencedor: Minimax Puro (19 jogadas)
