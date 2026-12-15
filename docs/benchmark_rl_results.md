# Benchmark: Agente RL × Agente Minimax

## Configuração

- Partidas realizadas: 50
- Distribuição: RL inicia como P1 em metade das partidas e como P2 na outra metade.
- Profundidade do Minimax: 4
- Modelo RL: `models/isolation_dqn.pt`
- O agente neural foi avaliado em modo de inferência, sem atualização dos pesos.

## Resultados

| Métrica | Resultado |
|---|---:|
| Vitórias RL | 25 (50.00%) |
| Vitórias Minimax | 25 (50.00%) |
| Empates | 0 |
| Tempo médio de inferência RL | 1.0867 ms/jogada |
| Tempo médio de inferência Minimax | 6.5944 ms/jogada |
| Inferências RL medidas | 725 |
| Inferências Minimax medidas | 725 |

O tempo de inferência representa o tempo gasto para selecionar uma jogada; não representa a duração total da partida.

## Gráficos

- `benchmark_rl_win_rate.png`
- `benchmark_rl_inference_time.png`
- `benchmark_rl_loss.png`

## Histórico de treinamento

- Registros de perda lidos de `models/training_losses.csv`: 4995
- A curva de perda representa o histórico registrado durante o treinamento DQN.

## Dados por partida

Os resultados individuais estão em `benchmark_rl_matches.csv`.
