import csv
import os

import matplotlib.pyplot as plt

RESULTS_DIR = "docs"
MATCHES_CSV = os.path.join(RESULTS_DIR, "benchmark_rl_matches.csv")
LOSSES_CSV = "models/training_losses.csv"
REPORT_PATH = os.path.join(RESULTS_DIR, "benchmark_rl_results.md")


def read_matches(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Arquivo não encontrado: {path}. "
            "Verifique se o benchmark chegou a salvar os resultados."
        )

    with open(path, "r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    if not rows:
        raise ValueError("O CSV de partidas está vazio.")

    required = {
        "match", "winner", "rl_moves", "minimax_moves",
        "rl_avg_inference_ms", "minimax_avg_inference_ms",
    }
    missing = required - set(rows[0].keys())
    if missing:
        raise ValueError(
            "O CSV não contém as colunas esperadas: "
            + ", ".join(sorted(missing))
        )

    return rows


def read_losses(path):
    episodes = []
    losses = []

    if not os.path.isfile(path):
        print(f"Aviso: histórico de perdas não encontrado: {path}")
        return episodes, losses

    with open(path, "r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            try:
                episode = int(row["episode"])
                raw_loss = row["mean_loss"].strip()

                # Episódios iniciais podem não ter atualização da rede.
                if not raw_loss:
                    continue

                loss = float(raw_loss)
                episodes.append(episode)
                losses.append(loss)
            except (KeyError, TypeError, ValueError):
                continue

    return episodes, losses


def weighted_inference_average(rows, agent):
    moves_key = f"{agent}_moves"
    avg_key = f"{agent}_avg_inference_ms"

    total_time = 0.0
    total_moves = 0

    for row in rows:
        moves = int(row[moves_key])
        average = float(row[avg_key])

        total_time += average * moves
        total_moves += moves

    return (total_time / total_moves if total_moves else 0), total_moves


def save_win_plot(rl_wins, minimax_wins, draws, total):
    path = os.path.join(RESULTS_DIR, "benchmark_rl_win_rate.png")
    labels = ["RL", "Minimax", "Empates"]
    values = [rl_wins, minimax_wins, draws]

    plt.figure(figsize=(8, 5))
    bars = plt.bar(labels, values)
    plt.title(f"Resultado do benchmark ({total} partidas)")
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


def save_inference_plot(rl_avg, minimax_avg):
    path = os.path.join(RESULTS_DIR, "benchmark_rl_inference_time.png")

    plt.figure(figsize=(8, 5))
    bars = plt.bar(["RL", "Minimax"], [rl_avg, minimax_avg])
    plt.title("Tempo médio de inferência por jogada")
    plt.ylabel("Tempo (ms)")

    for bar, value in zip(bars, [rl_avg, minimax_avg]):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.4f}",
            ha="center",
            va="bottom",
        )

    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()
    return path


def save_loss_plot(episodes, losses):
    if not episodes:
        print("Aviso: nenhum valor de perda válido; gráfico de perdas não gerado.")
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


def write_report(
    rows, rl_wins, minimax_wins, draws,
    rl_avg, minimax_avg, rl_moves, minimax_moves,
    loss_count, plot_paths
):
    total = len(rows)
    rl_rate = rl_wins / total * 100 if total else 0
    minimax_rate = minimax_wins / total * 100 if total else 0

    lines = [
        "# Benchmark: Agente RL × Agente Minimax",
        "",
        "## Configuração",
        "",
        f"- Partidas realizadas: {total}",
        "- Distribuição de posições: RL alternou entre P1 e P2.",
        "- Profundidade do Minimax: 4.",
        "- Modelo RL: `models/isolation_dqn.pt`.",
        "- Avaliação em modo de inferência; os pesos do modelo não foram atualizados.",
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
        f"| Jogadas RL medidas | {rl_moves} |",
        f"| Jogadas Minimax medidas | {minimax_moves} |",
        "",
        "O tempo de inferência representa o tempo de seleção de uma jogada, não a duração total da partida. As médias foram ponderadas pelo número de jogadas de cada agente.",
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
        f"- Registros válidos de perda: {loss_count}.",
        "- Episódios sem atualização da rede e sem valor de perda foram ignorados na curva.",
        "",
        "## Dados individuais",
        "",
        f"Os resultados de cada partida estão em `{os.path.basename(MATCHES_CSV)}`.",
        "",
    ])

    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    rows = read_matches(MATCHES_CSV)

    rl_wins = sum(row["winner"] == "RL" for row in rows)
    minimax_wins = sum(row["winner"] == "Minimax" for row in rows)
    draws = sum(row["winner"] == "Empate" for row in rows)

    rl_avg, rl_moves = weighted_inference_average(rows, "rl")
    minimax_avg, minimax_moves = weighted_inference_average(rows, "minimax")

    episodes, losses = read_losses(LOSSES_CSV)

    plot_paths = [
        save_win_plot(rl_wins, minimax_wins, draws, len(rows)),
        save_inference_plot(rl_avg, minimax_avg),
        save_loss_plot(episodes, losses),
    ]

    write_report(
        rows, rl_wins, minimax_wins, draws,
        rl_avg, minimax_avg, rl_moves, minimax_moves,
        len(losses), plot_paths
    )

    print("\nFinalização do benchmark concluída!")
    print(f"Partidas recuperadas do CSV: {len(rows)}")
    print(f"Vitórias RL: {rl_wins}")
    print(f"Vitórias Minimax: {minimax_wins}")
    print(f"Empates: {draws}")
    print(f"Tempo médio RL: {rl_avg:.4f} ms/jogada")
    print(f"Tempo médio Minimax: {minimax_avg:.4f} ms/jogada")
    print(f"Perdas válidas no histórico: {len(losses)}")
    print(f"Relatório: {REPORT_PATH}")

    for path in plot_paths:
        if path:
            print(f"Gráfico: {path}")


if __name__ == "__main__":
    main()
