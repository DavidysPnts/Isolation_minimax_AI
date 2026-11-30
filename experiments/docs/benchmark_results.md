# Relatório de Experimentos - Jogo Isolation

## Experimento 1: Poda Alfa-Beta e Ordenação de Jogadas

| Prof. | Puro (Nós / ms) | Alfa-Beta (Nós / ms) | Redução AB | AB + Ordenação (Nós / ms) | Redução Total |
|-------|-----------------|----------------------|------------|---------------------------|---------------|
| d=1 | 15 (0.37 ms) | 15 (0.25 ms) | 0.00% | 15 (0.25 ms) | 0.00% |
| d=2 | 199 (2.95 ms) | 174 (2.48 ms) | 12.56% | 50 (0.81 ms) | 74.87% |
| d=3 | 2735 (55.21 ms) | 1510 (19.82 ms) | 44.79% | 357 (4.08 ms) | 86.95% |
| d=4 | 35519 (353.50 ms) | 4739 (39.06 ms) | 86.66% | 769 (7.21 ms) | 97.83% |

## Experimento 2: Torneio entre Heurísticas (d=3)

| Jogador 1 (P1) | Jogador 2 (P2) | Vencedor | Jogadas |
|----------------|----------------|----------|---------|
| simples | diferencial | diferencial | 20 |
| simples | agressiva | agressiva | 24 |
| diferencial | simples | diferencial | 27 |
| diferencial | agressiva | diferencial | 25 |
| agressiva | simples | agressiva | 27 |
| agressiva | diferencial | diferencial | 28 |

### Ranking de Vitórias

- **diferencial:** 4 vitórias
- **agressiva:** 2 vitórias
- **simples:** 0 vitórias
