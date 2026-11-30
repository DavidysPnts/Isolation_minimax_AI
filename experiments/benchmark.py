import os
from src.board import Board
from src.ai_agent import get_best_move
from src.heuristics import HEURISTICS


def run_experiment_1():
    """Compara Minimax Puro, Poda Alfa-Beta e Alfa-Beta + Ordenação (d=1 a 4)."""
    print("=" * 72)
    print("EXPERIMENTO 1: IMPACTO DA PODA ALFA-BETA E ORDENAÇÃO DE JOGADAS")
    print("=" * 72)

    results = []
    for d in [1, 2, 3, 4]:
        board = Board()
        res_puro = get_best_move(board, 1, depth=d, use_alpha_beta=False, use_move_ordering=False)
        res_poda = get_best_move(board, 1, depth=d, use_alpha_beta=True, use_move_ordering=False)
        res_ord = get_best_move(board, 1, depth=d, use_alpha_beta=True, use_move_ordering=True)

        red_poda = ((res_puro["nodes"] - res_poda["nodes"]) / res_puro["nodes"]) * 100
        red_ord = ((res_puro["nodes"] - res_ord["nodes"]) / res_puro["nodes"]) * 100

        results.append({
            "depth": d,
            "nodes_puro": res_puro["nodes"], "time_puro": res_puro["time_ms"],
            "nodes_poda": res_poda["nodes"], "time_poda": res_poda["time_ms"], "red_poda": red_poda,
            "nodes_ord": res_ord["nodes"], "time_ord": res_ord["time_ms"], "red_ord": red_ord,
        })

        print(f"Profundidade d={d}:")
        print(f"  • Minimax Puro          : {res_puro['nodes']:6d} nós | {res_puro['time_ms']:7.2f} ms")
        print(f"  • Poda Alfa-Beta        : {res_poda['nodes']:6d} nós | {res_poda['time_ms']:7.2f} ms (-{red_poda:.2f}%)")
        print(f"  • Alfa-Beta + Ordenação : {res_ord['nodes']:6d} nós | {res_ord['time_ms']:7.2f} ms (-{red_ord:.2f}%)\n")

    return results


def simulate_game(p1_fn, p2_fn, depth=3):
    """Simula uma partida completa entre duas heurísticas."""
    board = Board()
    current_player = 1
    moves = 0
    funcs = {1: p1_fn, 2: p2_fn}

    while not board.is_terminal(current_player):
        res = get_best_move(board, current_player, depth=depth, heuristic_fn=funcs[current_player])
        if res["move"] is None:
            break
        board.make_move(current_player, res["move"])
        moves += 1
        current_player = 2 if current_player == 1 else 1

    winner = 2 if current_player == 1 else 1
    return winner, moves


def run_experiment_2(depth=3):
    """Torneio ida e volta entre as 3 heurísticas."""
    print("=" * 72)
    print(f"EXPERIMENTO 2: TORNEIO DE HEURÍSTICAS (Profundidade d={depth})")
    print("=" * 72)

    names = list(HEURISTICS.keys())
    wins = {name: 0 for name in names}
    matches = []

    for p1 in names:
        for p2 in names:
            if p1 == p2:
                continue
            w, total_moves = simulate_game(HEURISTICS[p1], HEURISTICS[p2], depth=depth)
            winner_name = p1 if w == 1 else p2
            wins[winner_name] += 1
            matches.append((p1, p2, winner_name, total_moves))
            print(f"P1: {p1:<12} vs P2: {p2:<12} -> Vencedor: {winner_name:<12} ({total_moves} jogadas)")

    print("\nPlacar Final:", wins)
    return matches, wins


def export_markdown_report(exp1, matches, wins):
    """Salva os resultados atualizados em experiments/docs/benchmark_results.md."""
    report_path = os.path.join("experiments", "docs", "benchmark_results.md")
    os.makedirs(os.path.dirname(report_path), exist_ok=True)

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Relatório de Experimentos - Jogo Isolation\n\n")
        f.write("## Experimento 1: Poda Alfa-Beta e Ordenação de Jogadas\n\n")
        f.write("| Prof. | Puro (Nós / ms) | Alfa-Beta (Nós / ms) | Redução AB | AB + Ordenação (Nós / ms) | Redução Total |\n")
        f.write("|-------|-----------------|----------------------|------------|---------------------------|---------------|\n")
        for r in exp1:
            f.write(
                f"| d={r['depth']} | {r['nodes_puro']} ({r['time_puro']:.2f} ms) | "
                f"{r['nodes_poda']} ({r['time_poda']:.2f} ms) | {r['red_poda']:.2f}% | "
                f"{r['nodes_ord']} ({r['time_ord']:.2f} ms) | {r['red_ord']:.2f}% |\n"
            )

        f.write("\n## Experimento 2: Torneio entre Heurísticas (d=3)\n\n")
        f.write("| Jogador 1 (P1) | Jogador 2 (P2) | Vencedor | Jogadas |\n")
        f.write("|----------------|----------------|----------|---------|\n")
        for p1, p2, w, m in matches:
            f.write(f"| {p1} | {p2} | {w} | {m} |\n")

        f.write("\n### Ranking de Vitórias\n\n")
        for name, count in sorted(wins.items(), key=lambda x: x[1], reverse=True):
            f.write(f"- **{name}:** {count} vitórias\n")

    print(f"\nRelatório atualizado em: {report_path}")


if __name__ == "__main__":
    e1 = run_experiment_1()
    m, w = run_experiment_2(depth=3)
    export_markdown_report(e1, m, w)