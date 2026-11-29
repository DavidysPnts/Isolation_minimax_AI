import time
import os
import math
from src.board import Board
from src.ai_agent import get_best_move, minimax, evaluate

def run_experiment_1():
    """
    Experimento 1: Avalia o impacto da Poda Alfa-Beta em diferentes profundidades (d=1 a 4).
    Compara: Minimax Puro (use_alpha_beta=False) vs Poda Alfa-Beta (use_alpha_beta=True).
    """
    print("=" * 70)
    print("EXPERIMENTO 1: IMPACTO DA PODA ALFA-BETA (NÓS E TEMPO)")
    print("=" * 70)
    
    depths = [1, 2, 3, 4]
    results = []
    
    for d in depths:
        board = Board()
        
        # Teste COM Poda Alfa-Beta
        res_poda = get_best_move(board, ai_player=1, depth=d, use_alpha_beta=True)
        nodes_poda = res_poda["nodes"]
        time_poda = res_poda["time_ms"]
        
        # Teste SEM Poda Alfa-Beta (Minimax Puro)
        res_puro = get_best_move(board, ai_player=1, depth=d, use_alpha_beta=False)
        nodes_puro = res_puro["nodes"]
        time_puro = res_puro["time_ms"]
        
        # Cálculo da redução percentual de nós
        reduction_pct = ((nodes_puro - nodes_poda) / nodes_puro) * 100 if nodes_puro > 0 else 0
        
        results.append({
            "depth": d,
            "nodes_puro": nodes_puro,
            "nodes_poda": nodes_poda,
            "reduction_pct": reduction_pct,
            "time_puro": time_puro,
            "time_poda": time_poda
        })
        
        print(f"Profundidade d={d}:")
        print(f"  • Minimax Puro : {nodes_puro:6d} nós | {time_puro:8.2f} ms")
        print(f"  • Poda Alfa-Beta: {nodes_poda:6d} nós | {time_poda:8.2f} ms")
        print(f"  • Corte de Nós : {reduction_pct:6.2f}%\n")
        
    return results


def simulate_game(ai1_depth, ai1_poda, ai2_depth, ai2_poda):
    """
    Simula uma partida completa entre dois agentes de IA sem interface visual.
    Retorna o jogador vencedor (1 ou 2) e métricas da partida.
    """
    board = Board()
    current_player = 1
    total_moves = 0
    stats = {1: {"nodes": 0, "time_ms": 0.0}, 2: {"nodes": 0, "time_ms": 0.0}}
    
    while not board.is_terminal(current_player):
        use_poda = ai1_poda if current_player == 1 else ai2_poda
        depth = ai1_depth if current_player == 1 else ai2_depth
        
        res = get_best_move(board, ai_player=current_player, depth=depth, use_alpha_beta=use_poda)
        move = res["move"]
        
        if move is None:
            break
            
        stats[current_player]["nodes"] += res["nodes"]
        stats[current_player]["time_ms"] += res["time_ms"]
        
        board.make_move(current_player, move)
        total_moves += 1
        current_player = 2 if current_player == 1 else 1
        
    # O jogador que ficou sem movimento perde; o vencedor é o outro
    winner = 2 if current_player == 1 else 1
    return winner, total_moves, stats


def run_experiment_2():
    """
    Experimento 2: Torneio de Agentes (IA Alfa-Beta vs IA Minimax Puro).
    Alterna quem joga de P1 e P2 para neutralizar a vantagem do primeiro lance.
    """
    print("=" * 70)
    print("EXPERIMENTO 2: TORNEIO DE IA (ALFA-BETA VS MINIMAX PURO)")
    print("=" * 70)
    
    # Rodada 1: Alfa-Beta é P1, Puro é P2
    w1, m1, s1 = simulate_game(ai1_depth=3, ai1_poda=True, ai2_depth=3, ai2_poda=False)
    p1_win_r1 = "Alfa-Beta" if w1 == 1 else "Minimax Puro"
    
    # Rodada 2: Inverte os papéis - Puro é P1, Alfa-Beta é P2
    w2, m2, s2 = simulate_game(ai1_depth=3, ai1_poda=False, ai2_depth=3, ai2_poda=True)
    p2_win_r2 = "Minimax Puro" if w2 == 1 else "Alfa-Beta"
    
    print(f"Partida 1 (P1: Alfa-Beta | P2: Minimax Puro): Vencedor = {p1_win_r1} em {m1} jogadas")
    print(f"Partida 2 (P1: Minimax Puro | P2: Alfa-Beta): Vencedor = {p2_win_r2} em {m2} jogadas\n")
    
    return {
        "r1_winner": p1_win_r1, "r1_moves": m1,
        "r2_winner": p2_win_r2, "r2_moves": m2
    }


def export_markdown_report(exp1_results, exp2_results):
    """Gera um relatório formatado em docs/benchmark_results.md para inclusão nos slides."""
    os.makedirs("docs", exist_ok=True)
    report_path = "docs/benchmark_results.md"
    
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Relatório de Experimentos - Jogo Isolation\n\n")
        f.write("## Experimento 1: Comparativo Minimax Puro vs. Poda Alfa-Beta\n\n")
        f.write("| Profundidade (d) | Nós (Puro) | Nós (Alfa-Beta) | Redução de Nós (%) | Tempo (Puro) | Tempo (Alfa-Beta) |\n")
        f.write("|------------------|------------|-----------------|-------------------|--------------|-------------------|\n")
        for r in exp1_results:
            f.write(f"| d={r['depth']} | {r['nodes_puro']} | {r['nodes_poda']} | {r['reduction_pct']:.2f}% | {r['time_puro']:.2f} ms | {r['time_poda']:.2f} ms |\n")
            
        f.write("\n## Experimento 2: Torneio de Agentes (Troca de Lances)\n\n")
        f.write(f"- **Partida 1 (P1: Alfa-Beta | P2: Puro):** Vencedor: {exp2_results['r1_winner']} ({exp2_results['r1_moves']} jogadas)\n")
        f.write(f"- **Partida 2 (P1: Puro | P2: Alfa-Beta):** Vencedor: {exp2_results['r2_winner']} ({exp2_results['r2_moves']} jogadas)\n")
        
    print(f"Relatório gerado com sucesso em: {report_path}")


def main():
    exp1_data = run_experiment_1()
    exp2_data = run_experiment_2()
    export_markdown_report(exp1_data, exp2_data)

if __name__ == "__main__":
    main()