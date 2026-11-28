import math
import time
from src.heuristics import differential_mobility, order_moves


def minimax(
    board,
    depth,
    alpha,
    beta,
    is_maximizing,
    ai_player,
    use_alpha_beta=True,
    stats=None,
    heuristic_fn=differential_mobility,
    use_move_ordering=True,
):
    """Algoritmo Minimax com Poda Alfa-Beta, ordenação de jogadas e coleta de métricas."""
    if stats is not None:
        stats["nodes"] += 1

    opponent = 2 if ai_player == 1 else 1
    current_player = ai_player if is_maximizing else opponent

    if depth == 0 or board.is_terminal(current_player):
        return heuristic_fn(board, ai_player, current_player, depth), None

    legal_moves = board.get_legal_moves(current_player)
    if use_move_ordering:
        legal_moves = order_moves(board, legal_moves)

    best_move = None

    if is_maximizing:
        max_eval = -math.inf
        for move in legal_moves:
            temp_board = board.clone()
            temp_board.make_move(ai_player, move)

            eval_score, _ = minimax(
                temp_board,
                depth - 1,
                alpha,
                beta,
                False,
                ai_player,
                use_alpha_beta,
                stats,
                heuristic_fn,
                use_move_ordering,
            )
            if eval_score > max_eval:
                max_eval = eval_score
                best_move = move

            if use_alpha_beta:
                alpha = max(alpha, eval_score)
                if beta <= alpha:
                    break  # Poda Beta
        return max_eval, best_move
    else:
        min_eval = math.inf
        for move in legal_moves:
            temp_board = board.clone()
            temp_board.make_move(opponent, move)

            eval_score, _ = minimax(
                temp_board,
                depth - 1,
                alpha,
                beta,
                True,
                ai_player,
                use_alpha_beta,
                stats,
                heuristic_fn,
                use_move_ordering,
            )
            if eval_score < min_eval:
                min_eval = eval_score
                best_move = move

            if use_alpha_beta:
                beta = min(beta, eval_score)
                if beta <= alpha:
                    break  # Poda Alfa
        return min_eval, best_move


def get_best_move(
    board,
    ai_player,
    depth=4,
    use_alpha_beta=True,
    heuristic_fn=differential_mobility,
    use_move_ordering=True,
):
    """Executa a busca Minimax e retorna a jogada escolhida junto com as métricas."""
    stats = {"nodes": 0}
    start_time = time.perf_counter()

    best_score, best_move = minimax(
        board=board,
        depth=depth,
        alpha=-math.inf,
        beta=math.inf,
        is_maximizing=True,
        ai_player=ai_player,
        use_alpha_beta=use_alpha_beta,
        stats=stats,
        heuristic_fn=heuristic_fn,
        use_move_ordering=use_move_ordering,
    )

    elapsed_ms = (time.perf_counter() - start_time) * 1000

    return {
        "move": best_move,
        "score": best_score,
        "nodes": stats["nodes"],
        "time_ms": elapsed_ms,
    }