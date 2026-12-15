"""Treinamento do agente DQN contra Minimax, com currículo de dificuldade.

O agente RL controla um único lado por episódio. O adversário Minimax atua
como referência estratégica; os lados são alternados para remover viés de
posição inicial. As transições são armazenadas da perspectiva do RL e incluem
a resposta do adversário antes de calcular o próximo estado.
"""

import csv
import os
import random
import time

import torch

from src.ai_agent import get_best_move
from src.board import Board
from src.rl_agent import DQNAgent


def convert_state(board, player):
    return torch.as_tensor(board.to_tensor(player), dtype=torch.float32)


def mobility_potential(board, player):
    """Potencial estratégico simples: mobilidade própria versus rival."""
    opponent = 2 if player == 1 else 1
    own_moves = len(board.get_legal_moves(player))
    opp_moves = len(board.get_legal_moves(opponent))
    # Normalização limita a escala e reduz recompensas excessivas.
    return (own_moves - opp_moves) / max(1, board.size * 2)


def minimax_depth_for_episode(episode, total_episodes):
    """Currículo: começa com adversário mais simples e aumenta a dificuldade."""
    progress = episode / max(1, total_episodes)
    if progress < 0.25:
        return 1
    if progress < 0.60:
        return 2
    if progress < 0.85:
        return 3
    return 4


def play_training_episode(agent, episode, total_episodes, shaping_weight=0.15):
    board = Board(size=6)
    rl_player = 1 if episode % 2 else 2
    opponent = 2 if rl_player == 1 else 1
    current_player = 1
    depth = minimax_depth_for_episode(episode, total_episodes)
    losses = []
    turns = 0

    while True:
        legal_moves = board.get_legal_moves(current_player)
        if not legal_moves:
            winner = 2 if current_player == 1 else 1
            return winner == rl_player, losses, turns, depth

        if current_player == rl_player:
            state = convert_state(board, rl_player)
            old_potential = mobility_potential(board, rl_player)
            action = agent.select_action(state, legal_moves)
            board.make_move(rl_player, action)
            turns += 1

            # A vitória é verificada imediatamente após a jogada do RL.
            opponent_moves = board.get_legal_moves(opponent)
            if not opponent_moves:
                next_state = convert_state(board, rl_player)
                agent.store_transition(state, action, 1.0, next_state, True, [])
                loss = agent.train_step()
                if loss:
                    losses.append(loss)
                return True, losses, turns, depth

            # Resposta adversária: o próximo estado só é observado após ela.
            result = get_best_move(board, opponent, depth=depth)
            opponent_action = result["move"]
            if opponent_action is None:
                next_state = convert_state(board, rl_player)
                agent.store_transition(state, action, 1.0, next_state, True, [])
                loss = agent.train_step()
                if loss:
                    losses.append(loss)
                return True, losses, turns, depth

            board.make_move(opponent, opponent_action)
            next_legal = board.get_legal_moves(rl_player)
            next_state = convert_state(board, rl_player)
            done = not next_legal

            if done:
                reward = -1.0
            else:
                new_potential = mobility_potential(board, rl_player)
                reward = -0.02 + shaping_weight * (new_potential - old_potential)

            agent.store_transition(
                state, action, reward, next_state, done,
                [] if done else next_legal
            )
            loss = agent.train_step()
            if loss:
                losses.append(loss)
            if done:
                return False, losses, turns, depth

            current_player = rl_player
        else:
            # O Minimax sempre joga após a jogada inicial quando RL é P2.
            result = get_best_move(board, opponent, depth=depth)
            action = result["move"]
            if action is None:
                return True, losses, turns, depth
            board.make_move(opponent, action)
            current_player = rl_player


def train_self_play(
    num_episodes=5000,
    batch_size=64,
    save_interval=250,
    model_dir="models",
    seed=42,
):
    """Treina DQN contra Minimax com lados alternados e currículo de busca."""
    if num_episodes <= 0 or batch_size <= 0 or save_interval <= 0:
        raise ValueError("Episódios, batch_size e save_interval devem ser positivos.")

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, "isolation_dqn.pt")
    losses_path = os.path.join(model_dir, "training_losses.csv")

    agent = DQNAgent(
        lr=0.0003,
        gamma=0.995,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=0.9998,
        memory_capacity=50000,
        batch_size=batch_size,
        target_update=250,
    )

    print(f"Treinamento DQN contra Minimax: {num_episodes} episódios")
    print(f"Dispositivo: {agent.device}")
    print("Currículo Minimax: profundidades 1, 2, 3 e 4.")

    wins_window = []
    start = time.time()
    with open(losses_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=[
            "episode", "mean_loss", "loss_updates", "rl_win_rate_100",
            "epsilon", "minimax_depth", "turns"
        ])
        writer.writeheader()

    for episode in range(1, num_episodes + 1):
        won, losses, turns, depth = play_training_episode(
            agent, episode, num_episodes
        )
        wins_window.append(int(won))
        mean_loss = sum(losses) / len(losses) if losses else ""
        recent_rate = sum(wins_window[-100:]) / len(wins_window[-100:]) * 100

        with open(losses_path, "a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=[
                "episode", "mean_loss", "loss_updates", "rl_win_rate_100",
                "epsilon", "minimax_depth", "turns"
            ])
            writer.writerow({
                "episode": episode,
                "mean_loss": mean_loss,
                "loss_updates": len(losses),
                "rl_win_rate_100": f"{recent_rate:.2f}",
                "epsilon": f"{agent.epsilon:.5f}",
                "minimax_depth": depth,
                "turns": turns,
            })

        if episode % 25 == 0:
            loss_text = f"{mean_loss:.5f}" if mean_loss != "" else "N/A"
            print(
                f"Episódio {episode}/{num_episodes} | "
                f"Vitórias RL (janela 100): {recent_rate:.1f}% | "
                f"epsilon: {agent.epsilon:.3f} | loss: {loss_text} | "
                f"profundidade: {depth}"
            )

        if episode % save_interval == 0:
            agent.save(model_path)
            print(f"Checkpoint salvo: {model_path}")

    agent.save(model_path)
    print("\nTreinamento concluído.")
    print(f"Modelo: {model_path}")
    print(f"Histórico: {losses_path}")
    print(f"Tempo total: {time.time() - start:.1f}s")


if __name__ == "__main__":
    train_self_play()
