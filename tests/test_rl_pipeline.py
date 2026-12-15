import unittest

import torch

from src.board import Board
from src.neural_net import IsolationNet
from src.rl_agent import DQNAgent


class RLPipelineTests(unittest.TestCase):
    def test_tensor_contains_mobility_channels(self):
        board = Board(size=6)
        tensor = board.to_tensor(1)
        self.assertEqual(tensor.shape, (5, 6, 6))
        self.assertEqual(int(tensor[3].sum()), len(board.get_legal_moves(1)))
        self.assertEqual(int(tensor[4].sum()), len(board.get_legal_moves(2)))

    def test_network_returns_36_action_values(self):
        board = Board(size=6)
        state = torch.as_tensor(board.to_tensor(1)).unsqueeze(0)
        network = IsolationNet(output_dim=36).eval()
        with torch.no_grad():
            values = network(state)
        self.assertEqual(tuple(values.shape), (1, 36))

    def test_agent_selects_only_legal_move(self):
        board = Board(size=6)
        agent = DQNAgent(batch_size=4, device="cpu")
        agent.epsilon = 0.0
        state = torch.as_tensor(board.to_tensor(1), dtype=torch.float32)
        move = agent.select_action(state, board.get_legal_moves(1))
        self.assertIn(move, board.get_legal_moves(1))


if __name__ == "__main__":
    unittest.main()
