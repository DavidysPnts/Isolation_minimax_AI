# Benchmark: Agente RL × Agente Minimax

## Configuração

- Partidas realizadas: 50
- Distribuição de posições: RL alternou entre P1 e P2.
- Profundidade do Minimax: 4.
- Modelo RL: `models/isolation_dqn.pt`.
- Avaliação em modo de inferência; os pesos do modelo não foram atualizados.

## Resultados

| Métrica | Resultado |
|---|---:|
| Vitórias RL | 0 (0.00%) |
| Vitórias Minimax | 50 (100.00%) |
| Empates | 0 |
| Tempo médio de inferência RL | 1.2200 ms/jogada |
| Tempo médio de inferência Minimax | 9.3861 ms/jogada |
| Jogadas RL medidas | 625 |
| Jogadas Minimax medidas | 650 |

O tempo de inferência representa o tempo de seleção de uma jogada, não a duração total da partida. As médias foram ponderadas pelo número de jogadas de cada agente.

## Gráficos

- `benchmark_rl_win_rate.png`
- `benchmark_rl_inference_time.png`
- `benchmark_rl_loss.png`

## Histórico de treinamento

- Registros válidos de perda: 998.
- Episódios sem atualização da rede e sem valor de perda foram ignorados na curva.

## Dados individuais

Os resultados de cada partida estão em `benchmark_rl_matches.csv`.
