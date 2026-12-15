# Nova abordagem de treinamento do agente RL

A implementação anterior treinava o DQN por self-play e usava somente três canais de estado. Isso não expunha diretamente à rede a geometria das opções de fuga, um dado central para reconhecer corredores e posições sem saída.

A nova implementação:

- acrescenta dois canais ao estado: destinos legais do jogador e do adversário;
- usa uma atualização Double DQN, na qual a rede online seleciona a ação legal e a rede-alvo estima seu valor;
- troca MSE por Smooth L1 para reduzir a sensibilidade a alvos extremos;
- treina o agente diretamente contra Minimax, alternando P1/P2;
- aumenta gradualmente a profundidade do adversário (1, 2, 3 e 4);
- usa recompensa terminal e shaping moderado baseado na variação da mobilidade relativa;
- registra taxa de vitória recente, epsilon, profundidade, turnos e loss.

## Treinamento

Na raiz do projeto:

```bash
python -m src.train
```

O treinamento padrão executa 5.000 episódios e grava `models/isolation_dqn.pt` e `models/training_losses.csv`.

Depois do treinamento:

```bash
python -m experiments.benchmark_rl
```

O benchmark deve ser executado novamente; os resultados anteriores não representam esta nova arquitetura.

## Compatibilidade

O modelo anterior possui entrada de 3 canais e é incompatível com a nova entrada de 5 canais. É necessário treinar um novo checkpoint. O código informa isso explicitamente se o modelo antigo for carregado.

## Testes executados

```bash
python -m unittest tests.test_rl_pipeline -v
```

Foram verificados: formato dos cinco canais, dimensão de saída da rede, seleção exclusiva de movimentos legais e carregamento/salvamento do checkpoint.

> A alteração implementa uma hipótese experimental mais adequada ao problema de corredores, mas não garante vitória sobre Minimax. A eficácia só pode ser afirmada após o novo treinamento e o benchmark com os resultados reais.
