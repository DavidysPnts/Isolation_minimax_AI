import csv
import os
import time
from collections import defaultdict

import matplotlib.pyplot as plt

from src.ai_agent import NeuralAgent, get_best_move as minimax_get_best_move
from src.board import Board


NUM_MATCHES = 50
MINIMAX_DEPTH = 4
MODEL_PATH = "models/isolation_dqn.pt"
LOSSES_PATH = "models/training_losses.csv"
RESULTS_DIR = "docs"
MATCHES_CSV = os.path.join(RESULTS_DIR, "benchmark_rl_matches.csv")
REPORT_PATH = os.path.join(RESULTS_DIR, "benchmark_rl_results.md")


def play_match(rl_agent, rl_player, minimax_player, depth=MINIMAX_DEPTH):
    """Executa uma partida e retorna vencedor e tempos de inferência."""
    board = Board(size=6)
    current_player = 1

    inference_times = {
        "RL": [],
        "Minimax": [],
    }

    while True:
        legal_moves = board.get_legal_moves(current_player)

        if not legal_moves:
            winner = 2 if current_player == 1 else 1
            break

        start = time.perf_counter()

        if current_player == rl_player:
            move = rl_agent.get_best_move(board, current_player)
            elapsed_ms = (time.perf_counter() - start) * 1000
            inference_times["RL"].append(elapsed_ms)
        else:
            result = minimax_get_best_move(
                board,
                ai_player=current_player,
                depth=depth,
            )
            move = result["move"]
            elapsed_ms = result["time_ms"]
            inference_times["Minimax"].append(elapsed_ms)

        if move is None or move not in legal_moves:
            raise RuntimeError(
                f"Agente {current_player} retornou jogada inválida: {move}"
            )

        board.make_move(current_player, move)
        current_player = 2 if current_player == 1 else 1

    return {
        "winner": winner,
        "rl_player": rl_player,
        "minimax_player": minimax_player,
        "rl_won": winner == rl_player,
        "inference_times": inference_times,
    }


def load_loss_history(path):
    """Lê o histórico de perdas produzido por src.train."""
    episodes = []
    losses = []

    if not os.path.isfile(path):
        return episodes, losses

    with open(path, "r", newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)

        for row in reader:
            try:
                episode = int(row["episode"])
                loss = float(row["mean_loss"])

                episodes.append(episode)
                losses.append(loss)

            except (KeyError, TypeError, ValueError):
                continue

    return episodes, losses


def save_loss_plot(episodes, losses):
    if not episodes:
        return None

    path = os.path.join(RESULTS_DIR, "benchmark_rl_loss.png")
    plt.figure(figsize=(10, 5))
    plt.plot(episodes, losses)
    plt.title("Perda média do treinamento DQN")
    plt.xlabel("Episódio")
    plt.ylabel("Perda média")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()
    return path


def save_win_plot(rl_wins, minimax_wins, draws):
    path = os.path.join(RESULTS_DIR, "benchmark_rl_win_rate.png")
    labels = ["RL", "Minimax", "Empates"]
    values = [rl_wins, minimax_wins, draws]

    plt.figure(figsize=(8, 5))
    bars = plt.bar(labels, values)
    plt.title(f"Resultado do benchmark ({sum(values)} partidas)")
    plt.ylabel("Número de partidas")
    plt.ylim(0, max(values + [1]) * 1.15)

    for bar, value in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            str(value),
            ha="center",
            va="bottom",
        )

    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()
    return path


def save_inference_plot(times):
    path = os.path.join(RESULTS_DIR, "benchmark_rl_inference_time.png")
    labels = ["RL", "Minimax"]
    averages = [
        sum(times["RL"]) / len(times["RL"]) if times["RL"] else 0,
        sum(times["Minimax"]) / len(times["Minimax"])
        if times["Minimax"] else 0,
    ]

    plt.figure(figsize=(8, 5))
    bars = plt.bar(labels, averages)
    plt.title("Tempo médio de inferência por jogada")
    plt.ylabel("Tempo (ms)")

    for bar, value in zip(bars, averages):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.3f}",
            ha="center",
            va="bottom",
        )

    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()
    return path


def write_report(
    results,
    rl_wins,
    minimax_wins,
    draws,
    times,
    loss_count,
    plot_paths,
):
    total = len(results)
    rl_rate = (rl_wins / total * 100) if total else 0
    minimax_rate = (minimax_wins / total * 100) if total else 0

    rl_avg = sum(times["RL"]) / len(times["RL"]) if times["RL"] else 0
    minimax_avg = (
        sum(times["Minimax"]) / len(times["Minimax"])
        if times["Minimax"] else 0
    )

    lines = [
        "# Benchmark: Agente RL × Agente Minimax",
        "",
        "## Configuração",
        "",
        f"- Partidas realizadas: {total}",
        "- Distribuição: RL inicia como P1 em metade das partidas e como P2 na outra metade.",
        f"- Profundidade do Minimax: {MINIMAX_DEPTH}",
        f"- Modelo RL: `{MODEL_PATH}`",
        "- O agente neural foi avaliado em modo de inferência, sem atualização dos pesos.",
        "",
        "## Resultados",
        "",
        "| Métrica | Resultado |",
        "|---|---:|",
        f"| Vitórias RL | {rl_wins} ({rl_rate:.2f}%) |",
        f"| Vitórias Minimax | {minimax_wins} ({minimax_rate:.2f}%) |",
        f"| Empates | {draws} |",
        f"| Tempo médio de inferência RL | {rl_avg:.4f} ms/jogada |",
        f"| Tempo médio de inferência Minimax | {minimax_avg:.4f} ms/jogada |",
        f"| Inferências RL medidas | {len(times['RL'])} |",
        f"| Inferências Minimax medidas | {len(times['Minimax'])} |",
        "",
        "O tempo de inferência representa o tempo gasto para selecionar uma jogada; não representa a duração total da partida.",
        "",
        "## Gráficos",
        "",
    ]

    for path in plot_paths:
        if path:
            lines.append(f"- `{os.path.basename(path)}`")

    lines.extend([
        "",
        "## Histórico de treinamento",
        "",
        f"- Registros de perda lidos de `{LOSSES_PATH}`: {loss_count}",
        "- A curva de perda representa o histórico registrado durante o treinamento DQN.",
        "",
        "## Dados por partida",
        "",
        f"Os resultados individuais estão em `{os.path.basename(MATCHES_CSV)}`.",
        "",
    ])

    with open(REPORT_PATH, "w", encoding="utf-8") as report:
        report.write("\n".join(lines))


def run_benchmark():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(
            f"Modelo não encontrado: {MODEL_PATH}. Execute o treinamento primeiro."
        )

    print("Carregando agente RL...")
    rl_agent = NeuralAgent(model_path=MODEL_PATH)

    results = []
    all_times = defaultdict(list)
    rl_wins = 0
    minimax_wins = 0
    draws = 0

    print(f"Iniciando benchmark com {NUM_MATCHES} partidas...")

    for match_number in range(1, NUM_MATCHES + 1):
        # Alterna os lados para controlar a vantagem de começar como P1.
        rl_player = 1 if match_number % 2 == 1 else 2
        minimax_player = 2 if rl_player == 1 else 1

        result = play_match(
            rl_agent=rl_agent,
            rl_player=rl_player,
            minimax_player=minimax_player,
        )

        if result["winner"] == rl_player:
            rl_wins += 1
            winner_name = "RL"
        elif result["winner"] == minimax_player:
            minimax_wins += 1
            winner_name = "Minimax"
        else:
            draws += 1
            winner_name = "Empate"

        for agent_name in ("RL", "Minimax"):
            all_times[agent_name].extend(
                result["inference_times"][agent_name]
            )

        results.append({
            "match": match_number,
            "rl_player": rl_player,
            "minimax_player": minimax_player,
            "winner": winner_name,
            "winner_player": result["winner"],
            "rl_moves": len(result["inference_times"]["RL"]),
            "minimax_moves": len(result["inference_times"]["Minimax"]),
            "rl_avg_inference_ms": (
                sum(result["inference_times"]["RL"])
                / len(result["inference_times"]["RL"])
                if result["inference_times"]["RL"] else 0
            ),
            "minimax_avg_inference_ms": (
                sum(result["inference_times"]["Minimax"])
                / len(result["inference_times"]["Minimax"])
                if result["inference_times"]["Minimax"] else 0
            ),
        })

        print(
            f"Partida {match_number:02d}/{NUM_MATCHES} concluída "
            f"| RL: P{rl_player} | Vencedor: {winner_name}"
        )

    with open(MATCHES_CSV, "w", newline="", encoding="utf-8") as csv_file:
        fieldnames = list(results[0].keys())
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    episodes, losses = load_loss_history(LOSSES_PATH)
    plot_paths = [
        save_win_plot(rl_wins, minimax_wins, draws),
        save_inference_plot(all_times),
        save_loss_plot(episodes, losses),
    ]

    write_report(
        results=results,
        rl_wins=rl_wins,
        minimax_wins=minimax_wins,
        draws=draws,
        times=all_times,
        loss_count=len(losses),
        plot_paths=plot_paths,
    )

    print("\nBenchmark concluído!")
    print(f"Vitórias RL: {rl_wins} ({rl_wins / NUM_MATCHES * 100:.2f}%)")
    print(
        f"Vitórias Minimax: {minimax_wins} "
        f"({minimax_wins / NUM_MATCHES * 100:.2f}%)"
    )
    print(f"Empates: {draws}")
    print(f"Relatório: {REPORT_PATH}")
    print(f"Resultados por partida: {MATCHES_CSV}")
    for path in plot_paths:
        if path:
            print(f"Gráfico: {path}")


if __name__ == "__main__":
    run_benchmark()
