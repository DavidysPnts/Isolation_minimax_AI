from src.board import Board
from src.ai_agent import get_best_move, NeuralAgent


def print_board(board):
    """Exibe o tabuleiro no terminal."""

    symbols = {
        0: " .",
        1: "P1",
        2: "P2",
        -1: " X"
    }

    print("\n   " + "  ".join(str(i) for i in range(board.size)))

    for r in range(board.size):
        row_str = f"{r} "

        for c in range(board.size):
            row_str += f" {symbols[board.grid[r][c]]} "

        print(row_str)

    print()


def choose_game_mode():
    """Permite escolher a modalidade da partida."""

    print("\nMODALIDADES DE JOGO")
    print("1 - Humano vs. Minimax")
    print("2 - Humano vs. Agente Neural (DQN)")
    print("3 - Minimax vs. Agente Neural (DQN)")

    while True:
        try:
            option = int(input("\nEscolha uma modalidade: "))

            if option in (1, 2, 3):
                return option

            print("Opção inválida. Escolha 1, 2 ou 3.")

        except ValueError:
            print("Digite um número válido.")


def main():

    print("=" * 48)
    print("       JOGO ISOLATION - INTRODUÇÃO À IA")
    print("=" * 48)

    game_mode = choose_game_mode()

    neural_agent = None

    # Carrega o agente neural somente quando necessário.
    if game_mode in (2, 3):

        try:
            print("\nCarregando agente neural...")

            neural_agent = NeuralAgent(
                model_path="models/isolation_dqn.pt"
            )

            print("Agente neural carregado com sucesso!")

        except (FileNotFoundError, ValueError, RuntimeError) as error:
            print(f"\nErro ao carregar o agente neural:\n{error}")
            return

    board = Board(size=6)

    current_player = 1

    if game_mode == 1:
        players = {
            1: "human",
            2: "minimax"
        }

    elif game_mode == 2:
        players = {
            1: "human",
            2: "neural"
        }

    else:
        players = {
            1: "minimax",
            2: "neural"
        }

    print("\nPartida iniciada!")

    while True:

        print_board(board)

        # Verifica se o jogador atual perdeu.
        if board.is_terminal(current_player):

            winner = 2 if current_player == 1 else 1

            print(
                f"--- FIM DE JOGO! "
                f"Jogador {winner} venceu! ---"
            )

            print(f"Vencedor: {players[winner]}")
            break

        player_type = players[current_player]

        print(
            f"Vez do Jogador {current_player} "
            f"({player_type.upper()})"
        )

        legal_moves = board.get_legal_moves(current_player)

        # Jogada humana.
        if player_type == "human":

            print(f"Movimentos válidos: {legal_moves}")

            while True:

                try:
                    row = int(input("Digite a linha desejada: "))
                    col = int(input("Digite a coluna desejada: "))

                    move = (row, col)

                    if move in legal_moves:
                        break

                    print(
                        "Movimento inválido! "
                        "Escolha uma posição válida."
                    )

                except ValueError:
                    print("Digite números inteiros válidos.")

        # Jogada Minimax.
        elif player_type == "minimax":

            print("Minimax pensando...")

            result = get_best_move(
                board,
                current_player,
                depth=4
            )

            move = result["move"]

            if move is not None:
                print(
                    f"Minimax escolheu: {move} "
                    f"(Score: {result['score']} | "
                    f"Nós: {result['nodes']} | "
                    f"Tempo: {result['time_ms']:.2f} ms)"
                )

        # Jogada neural.
        elif player_type == "neural":

            print("Agente neural pensando...")

            move = neural_agent.get_best_move(
                board,
                current_player
            )

            if move is not None:
                print(f"Agente neural escolheu: {move}")

        else:
            raise ValueError("Tipo de jogador desconhecido.")

        if move is None or move not in legal_moves:
            raise RuntimeError(
                f"O jogador {current_player} retornou "
                "um movimento inválido."
            )

        board.make_move(current_player, move)

        # Alterna o turno.
        current_player = 2 if current_player == 1 else 1


if __name__ == "__main__":
    main()