import math
import random
import time
import os

import torch

from src.heuristics import differential_mobility, order_moves
from src.neural_net import IsolationNet


evaluate = differential_mobility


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
    randomize_ties=False,
):
    if stats is not None:
        stats["nodes"] += 1

    opponent = 2 if ai_player == 1 else 1
    current_player = ai_player if is_maximizing else opponent

    if depth == 0 or board.is_terminal(current_player):
        return heuristic_fn(board, ai_player, current_player, depth), None

    legal_moves = board.get_legal_moves(current_player)

    if use_move_ordering:
        legal_moves = order_moves(board, legal_moves)

    best_moves = []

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
                False
            )

            if eval_score > max_eval:
                max_eval = eval_score
                best_moves = [move]
            elif eval_score == max_eval:
                best_moves.append(move)

            if use_alpha_beta:
                alpha = max(alpha, eval_score)

                if beta <= alpha:
                    break

        chosen = (
            random.choice(best_moves)
            if randomize_ties and best_moves
            else (best_moves[0] if best_moves else None)
        )

        return max_eval, chosen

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
                False
            )

            if eval_score < min_eval:
                min_eval = eval_score
                best_moves = [move]
            elif eval_score == min_eval:
                best_moves.append(move)

            if use_alpha_beta:
                beta = min(beta, eval_score)

                if beta <= alpha:
                    break

        chosen = (
            random.choice(best_moves)
            if randomize_ties and best_moves
            else (best_moves[0] if best_moves else None)
        )

        return min_eval, chosen


def get_best_move(
    board,
    ai_player,
    depth=4,
    use_alpha_beta=True,
    heuristic_fn=differential_mobility,
    use_move_ordering=True,
    randomize_ties=False,
):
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
        randomize_ties=randomize_ties,
    )

    elapsed_ms = (time.perf_counter() - start_time) * 1000

    return {
        "move": best_move,
        "score": best_score,
        "nodes": stats["nodes"],
        "time_ms": elapsed_ms,
    }


class NeuralAgent:
    """Agente neural DQN para jogar Isolation."""

    def __init__(self, model_path="models/isolation_dqn.pt", device=None):

        self.model_path = model_path

        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f"Modelo neural não encontrado: {model_path}\n"
                "Execute o treinamento em src/train.py primeiro."
            )

        self.policy_net = IsolationNet(
            board_size=6,
            output_dim=36
        ).to(self.device)

        checkpoint = torch.load(
            model_path,
            map_location=self.device,
            weights_only=True
        )

        # Compatibilidade com DQNAgent.save()
        try:
            if "policy_net" in checkpoint:
                self.policy_net.load_state_dict(checkpoint["policy_net"])
            elif "model_state_dict" in checkpoint:
                self.policy_net.load_state_dict(checkpoint["model_state_dict"])
            else:
                raise ValueError("Formato de checkpoint incompatível com IsolationNet.")
        except RuntimeError as error:
            raise RuntimeError(
                "O checkpoint foi treinado com a arquitetura antiga (3 canais). "
                "A versão atual utiliza 5 canais para representar também os "
                "movimentos legais próprios e do adversário. Execute "
                "'python -m src.train' para gerar um novo modelo antes de jogar."
            ) from error

        self.policy_net.eval()

    def get_best_move(self, board, player):
        """Retorna a melhor jogada neural entre as jogadas legais."""

        legal_moves = board.get_legal_moves(player)

        if not legal_moves:
            return None

        state = torch.as_tensor(
            board.to_tensor(player),
            dtype=torch.float32,
            device=self.device
        ).unsqueeze(0)

        legal_indices = [
            row * 6 + col
            for row, col in legal_moves
        ]

        with torch.no_grad():
            q_values = self.policy_net(state).squeeze(0)

            if q_values.numel() != 36:
                raise ValueError(
                    "A rede neural deve retornar 36 valores Q."
                )

            legal_q_values = q_values[legal_indices]

            best_index = legal_indices[
                torch.argmax(legal_q_values).item()
            ]

        return best_index // 6, best_index % 6