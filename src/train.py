import csv
import os
import time

import torch

from src.board import Board
from src.rl_agent import DQNAgent


def convert_state(board, current_player):
    """Converte o estado do tabuleiro para tensor PyTorch."""

    return torch.as_tensor(
        board.to_tensor(current_player),
        dtype=torch.float32
    )


def train_self_play(
    num_episodes=2000,
    batch_size=64,
    save_interval=200,
    model_dir="models"
):
    """Executa o treinamento DQN por self-play e registra as perdas."""

    if num_episodes <= 0:
        raise ValueError("O número de episódios deve ser positivo.")

    if batch_size <= 0:
        raise ValueError("batch_size deve ser positivo.")

    if save_interval <= 0:
        raise ValueError("save_interval deve ser positivo.")

    os.makedirs(model_dir, exist_ok=True)

    model_path = os.path.join(model_dir, "isolation_dqn.pt")
    losses_path = os.path.join(model_dir, "training_losses.csv")

    agent = DQNAgent(
        lr=0.0005,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=0.9995,
        batch_size=batch_size
    )

    print("\nIniciando treinamento DQN por Self-Play...")
    print(f"Total de episódios: {num_episodes}")
    print(f"Dispositivo: {agent.device}")
    print(f"Checkpoint: {model_path}")
    print(f"Histórico de perdas: {losses_path}\n")

    win_history = []
    start_time = time.time()

    # Inicia um novo histórico para esta execução de treinamento.
    with open(losses_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=["episode", "mean_loss", "loss_updates", "training_steps"]
        )
        writer.writeheader()

    for episode in range(1, num_episodes + 1):
        board = Board()
        current_player = 1
        last_turn = {1: None, 2: None}
        episode_losses = []
        game_over = False

        while not game_over:
            legal_moves = board.get_legal_moves(current_player)

            # O jogador sem movimentos legais perde.
            if not legal_moves:
                winner = 2 if current_player == 1 else 1
                loser = current_player

                # Registra a transição terminal do perdedor.
                if last_turn[loser] is not None:
                    previous_state, previous_action = last_turn[loser]
                    terminal_state = convert_state(board, loser)

                    agent.store_transition(
                        previous_state,
                        previous_action,
                        -1.0,
                        terminal_state,
                        True,
                        []
                    )

                # Registra a transição terminal do vencedor.
                if last_turn[winner] is not None:
                    previous_state, previous_action = last_turn[winner]
                    terminal_state = convert_state(board, winner)

                    agent.store_transition(
                        previous_state,
                        previous_action,
                        1.0,
                        terminal_state,
                        True,
                        []
                    )

                win_history.append(1 if winner == 1 else 0)
                game_over = True
                break

            state_tensor = convert_state(board, current_player)
            chosen_move = agent.select_action(state_tensor, legal_moves)

            # Finaliza a transição anterior do jogador atual.
            if last_turn[current_player] is not None:
                previous_state, previous_action = last_turn[current_player]

                agent.store_transition(
                    previous_state,
                    previous_action,
                    -0.01,
                    state_tensor,
                    False,
                    legal_moves
                )

            last_turn[current_player] = (state_tensor, chosen_move)
            board.make_move(current_player, chosen_move)

            # train_step retorna 0.0 quando ainda não há amostras suficientes.
            loss = agent.train_step(batch_size=batch_size)
            if loss > 0.0:
                episode_losses.append(loss)

            current_player = 2 if current_player == 1 else 1

        # Registra a média das perdas efetivamente calculadas neste episódio.
        mean_loss = (
            sum(episode_losses) / len(episode_losses)
            if episode_losses else ""
        )

        # Grava a cada episódio para preservar o histórico caso o processo pare.
        with open(losses_path, "a", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(
                csv_file,
                fieldnames=["episode", "mean_loss", "loss_updates", "training_steps"]
            )
            writer.writerow({
                "episode": episode,
                "mean_loss": mean_loss,
                "loss_updates": len(episode_losses),
                "training_steps": agent.training_steps
            })

        if episode % 100 == 0:
            recent_results = win_history[-100:]
            win_rate = (sum(recent_results) / len(recent_results)) * 100
            elapsed = time.time() - start_time

            loss_text = f"{mean_loss:.6f}" if mean_loss != "" else "N/A"
            print(
                f"Episódio {episode}/{num_episodes} | "
                f"Epsilon: {agent.epsilon:.4f} | "
                f"Vitórias P1: {win_rate:.1f}% | "
                f"Loss média: {loss_text} | "
                f"Memória: {len(agent.memory)} | "
                f"Tempo: {elapsed:.1f}s"
            )

        if episode % save_interval == 0:
            agent.save(model_path)
            print(f"Checkpoint salvo em '{model_path}' (episódio {episode})")

    agent.save(model_path)
    elapsed = time.time() - start_time

    print("\nTreinamento concluído!")
    print(f"Modelo final salvo em: {model_path}")
    print(f"Histórico de perdas salvo em: {losses_path}")
    print(f"Tempo total: {elapsed:.1f}s")


if __name__ == "__main__":
    train_self_play(num_episodes=1000)
