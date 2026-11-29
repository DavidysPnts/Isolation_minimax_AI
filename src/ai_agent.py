import math
import time

def evaluate(board, ai_player, depth=0):
    """
    Calcula a Mobilidade Relativa com ajuste proporcional à profundidade (depth bonus).
    - Vitórias mais rápidas recebem score maior (+10000 + depth).
    - Derrotas iminentes recebem penalidade maior (-10000 - depth).
    """
    opponent = 2 if ai_player == 1 else 1
    ai_moves = len(board.get_legal_moves(ai_player))
    opp_moves = len(board.get_legal_moves(opponent))
    
    # 1. Se a IA ficou sem movimentos, é derrota (penalidade com depth)
    if ai_moves == 0:
        return -10000 - depth
        
    # 2. Se o oponente ficou sem movimentos e a IA ainda tem saídas, é vitória (bônus com depth)
    if opp_moves == 0:
        return 10000 + depth
        
    # 3. Caso geral: Mobilidade Relativa simples
    return ai_moves - opp_moves

def minimax(board, depth, alpha, beta, is_maximizing, ai_player, use_alpha_beta=True, stats=None):
    if stats is not None:
        stats['nodes'] += 1

    opponent = 2 if ai_player == 1 else 1
    current_player = ai_player if is_maximizing else opponent
    
    # Condição de parada (Cutoff) - Passa depth para o evaluate
    if depth == 0 or board.is_terminal(current_player):
        return evaluate(board, ai_player, depth=depth), None

    legal_moves = board.get_legal_moves(current_player)
    best_move = None

    if is_maximizing:
        max_eval = -math.inf
        for move in legal_moves:
            temp_board = board.clone()
            temp_board.make_move(ai_player, move)
            
            eval_score, _ = minimax(temp_board, depth - 1, alpha, beta, False, ai_player, use_alpha_beta, stats)
            if eval_score > max_eval:
                max_eval = eval_score
                best_move = move
            
            if use_alpha_beta:
                alpha = max(alpha, eval_score)
                if beta <= alpha:
                    break
        return max_eval, best_move
    else:
        min_eval = math.inf
        for move in legal_moves:
            temp_board = board.clone()
            temp_board.make_move(opponent, move)
            
            eval_score, _ = minimax(temp_board, depth - 1, alpha, beta, True, ai_player, use_alpha_beta, stats)
            if eval_score < min_eval:
                min_eval = eval_score
                best_move = move
            
            if use_alpha_beta:
                beta = min(beta, eval_score)
                if beta <= alpha:
                    break
        return min_eval, best_move

def get_best_move(board, ai_player, depth=4, use_alpha_beta=True):
    """
    Inicia a busca, mede o tempo com time.perf_counter() e retorna o dicionário exato solicitado.
    """
    stats = {'nodes': 0}
    start_time = time.perf_counter()
    
    best_score, best_move = minimax(
        board=board,
        depth=depth,
        alpha=-math.inf,
        beta=math.inf,
        is_maximizing=True,
        ai_player=ai_player,
        use_alpha_beta=use_alpha_beta,
        stats=stats
    )
    
    elapsed_ms = (time.perf_counter() - start_time) * 1000  # Converte para milissegundos
    
    # Retorno exatamente como especificado na Issue #4
    return {
        "move": best_move,
        "score": best_score,
        "nodes": stats['nodes'],
        "time_ms": elapsed_ms
    }