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