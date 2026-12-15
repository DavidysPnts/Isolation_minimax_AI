import numpy as np

class Board:
    def __init__(self, size=6):
        self.size = size
        # 0: Casa livre, 1: Jogador 1, 2: Jogador 2, -1: Casa bloqueada/queimada
        self.grid = [[0 for _ in range(size)] for _ in range(size)]
        self.pos = {1: (0, 0), 2: (size - 1, size - 1)}
        self.grid[0][0] = 1
        self.grid[size - 1][size - 1] = 2

    def get_legal_moves(self, player):
        r_curr, c_curr = self.pos[player]
        legal_moves = []
        directions = [
            (-1, 0), (1, 0), (0, -1), (0, 1),
            (-1, -1), (-1, 1), (1, -1), (1, 1)
        ]
        for dr, dc in directions:
            r, c = r_curr + dr, c_curr + dc
            while 0 <= r < self.size and 0 <= c < self.size and self.grid[r][c] == 0:
                legal_moves.append((r, c))
                r += dr
                c += dc
        return legal_moves

    def make_move(self, player, new_pos):
        r_old, c_old = self.pos[player]
        r_new, c_new = new_pos
        self.grid[r_old][c_old] = -1
        self.grid[r_new][c_new] = player
        self.pos[player] = (r_new, c_new)

    def is_terminal(self, current_player):
        return len(self.get_legal_moves(current_player)) == 0

    def clone(self):
        new_board = Board(size=self.size)
        new_board.grid = [row[:] for row in self.grid]
        new_board.pos = self.pos.copy()
        return new_board

    def to_tensor(self, player):
        """Gera tensor (5, size, size) com informação de mobilidade.

        Canais: posição própria, posição adversária, casas bloqueadas,
        destinos legais próprios e destinos legais do adversário. Os dois
        últimos canais tornam corredores e posições sem saída explícitos
        para a rede neural.
        """
        tensor = np.zeros((5, self.size, self.size), dtype=np.float32)
        opponent = 2 if player == 1 else 1

        r_p, c_p = self.pos[player]
        r_o, c_o = self.pos[opponent]
        tensor[0, r_p, c_p] = 1.0
        tensor[1, r_o, c_o] = 1.0

        for r in range(self.size):
            for c in range(self.size):
                if self.grid[r][c] == -1:
                    tensor[2, r, c] = 1.0

        for r, c in self.get_legal_moves(player):
            tensor[3, r, c] = 1.0
        for r, c in self.get_legal_moves(opponent):
            tensor[4, r, c] = 1.0

        return tensor

    def get_reward(self, player, next_player=None):
        """
        Calcula a recompensa do ponto de vista de `player`:
          - +1.0 para vitória (oponente sem movimentos)
          - -1.0 para derrota (jogador atual sem movimentos)
          - -0.01 por passo não-terminal
        """
        opponent = 2 if player == 1 else 1

        if next_player is not None:
            if self.is_terminal(next_player):
                return 1.0 if next_player == opponent else -1.0
            return -0.01

        if self.is_terminal(opponent):
            return 1.0
        if self.is_terminal(player):
            return -1.0
        return -0.01

    def step(self, player, action):
        """
        Executa uma jogada compatível com o fluxo de simulação RL:
        retorna (next_state_tensor, reward, done).
        """
        if action not in self.get_legal_moves(player):
            return self.to_tensor(player), -1.0, True

        self.make_move(player, action)
        opponent = 2 if player == 1 else 1
        done = self.is_terminal(opponent)
        reward = self.get_reward(player, next_player=opponent)
        return self.to_tensor(opponent), reward, done

    def get_state_features(self, player):
        """Extrai representação tabular + métricas estratégicas do ponto de vista de `player`."""
        opponent = 2 if player == 1 else 1
        p_moves = len(self.get_legal_moves(player))
        o_moves = len(self.get_legal_moves(opponent))
        center = (self.size - 1) / 2.0

        r_p, c_p = self.pos[player]
        r_o, c_o = self.pos[opponent]

        dist_center_p = abs(r_p - center) + abs(c_p - center)
        dist_center_o = abs(r_o - center) + abs(c_o - center)
        manhattan_between = abs(r_p - r_o) + abs(c_p - c_o)
        burned_cells = sum(row.count(-1) for row in self.grid)

        # Normaliza o grid da perspectiva do jogador atual (1 = eu, -1 = oponente, -2 = queimada, 0 = livre)
        flat_grid = []
        for row in self.grid:
            for cell in row:
                if cell == player:
                    flat_grid.append(1)
                elif cell == opponent:
                    flat_grid.append(-1)
                elif cell == -1:
                    flat_grid.append(-2)
                else:
                    flat_grid.append(0)

        return flat_grid + [
            p_moves,
            o_moves,
            p_moves - o_moves,
            dist_center_p,
            dist_center_o,
            manhattan_between,
            burned_cells,
        ]