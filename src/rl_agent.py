import random
from collections import deque

import torch
import torch.nn as nn
import torch.optim as optim

from src.neural_net import IsolationNet


class ReplayMemory:
    """Armazena e amostra experiências do agente de RL."""

    def __init__(self, capacity=10000):
        if capacity <= 0:
            raise ValueError("A capacidade deve ser positiva.")

        self.memory = deque(maxlen=capacity)

    def push(
        self,
        state,
        action_idx,
        reward,
        next_state,
        done,
        next_legal_indices
    ):
        """Armazena uma transição incluindo as ações legais do próximo estado."""

        if not isinstance(state, torch.Tensor):
            raise TypeError("state deve ser um tensor PyTorch.")

        if not isinstance(next_state, torch.Tensor):
            raise TypeError("next_state deve ser um tensor PyTorch.")

        if not 0 <= action_idx < 36:
            raise ValueError("Índice de ação inválido.")

        state = state.detach().clone()
        next_state = next_state.detach().clone()

        next_legal_indices = list(next_legal_indices)

        if any(not 0 <= idx < 36 for idx in next_legal_indices):
            raise ValueError("Índice de movimento legal inválido.")

        self.memory.append(
            (
                state,
                int(action_idx),
                float(reward),
                next_state,
                bool(done),
                next_legal_indices
            )
        )

    def sample(self, batch_size):
        """Retorna uma amostra aleatória de experiências."""

        if batch_size <= 0:
            raise ValueError("batch_size deve ser positivo.")

        if batch_size > len(self.memory):
            raise ValueError("Experiências insuficientes na memória.")

        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)


class DQNAgent:
    """Agente de Aprendizagem por Reforço baseado em DQN."""

    def __init__(
        self,
        lr=0.001,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=0.9995,
        memory_capacity=10000,
        batch_size=64,
        target_update=100,
        device=None
    ):

        if not 0 <= gamma <= 1:
            raise ValueError("gamma deve estar entre 0 e 1.")

        if not 0 <= epsilon_end <= epsilon_start <= 1:
            raise ValueError("Valores de epsilon inválidos.")

        if not 0 < epsilon_decay <= 1:
            raise ValueError("epsilon_decay deve estar entre 0 e 1.")

        if batch_size <= 0 or target_update <= 0:
            raise ValueError("batch_size e target_update devem ser positivos.")

        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay

        self.batch_size = batch_size
        self.target_update = target_update
        self.training_steps = 0

        # Rede principal
        self.policy_net = IsolationNet(output_dim=36).to(self.device)

        # Rede-alvo
        self.target_net = IsolationNet(output_dim=36).to(self.device)

        self.target_net.load_state_dict(
            self.policy_net.state_dict()
        )

        self.target_net.eval()

        # Otimizador e função de perda
        self.optimizer = optim.Adam(
            self.policy_net.parameters(),
            lr=lr
        )

        self.criterion = nn.SmoothL1Loss()

        # Replay Memory
        self.memory = ReplayMemory(memory_capacity)

    @staticmethod
    def pos_to_index(pos):
        """Converte (linha, coluna) em índice de 0 a 35."""

        row, col = pos

        if not (0 <= row < 6 and 0 <= col < 6):
            raise ValueError("Posição fora dos limites do tabuleiro.")

        return row * 6 + col

    @staticmethod
    def index_to_pos(index):
        """Converte índice em coordenada do tabuleiro."""

        if not 0 <= index < 36:
            raise ValueError("Índice inválido.")

        return index // 6, index % 6

    def select_action(self, state_tensor, legal_moves):
        """Seleciona uma ação válida utilizando epsilon-greedy."""

        if not legal_moves:
            return None

        legal_indices = [
            self.pos_to_index(move) for move in legal_moves
        ]

        # Exploração
        if random.random() < self.epsilon:
            return random.choice(legal_moves)

        # Explotação
        previous_mode = self.policy_net.training
        self.policy_net.eval()

        try:
            with torch.no_grad():

                state_tensor = state_tensor.unsqueeze(0).to(self.device)

                q_values = self.policy_net(state_tensor).reshape(-1)

                if q_values.numel() != 36:
                    raise ValueError(
                        "IsolationNet deve retornar exatamente 36 valores."
                    )

                # Considera somente ações legais
                legal_q_values = q_values[legal_indices]

                best_index = legal_indices[
                    torch.argmax(legal_q_values).item()
                ]

        finally:
            self.policy_net.train(previous_mode)

        return self.index_to_pos(best_index)

    def store_transition(
        self,
        state,
        action,
        reward,
        next_state,
        done,
        next_legal_moves
    ):
        """Armazena uma experiência completa na Replay Memory."""

        action_idx = (
            self.pos_to_index(action)
            if isinstance(action, (tuple, list))
            else int(action)
        )

        next_legal_indices = [
            self.pos_to_index(move)
            for move in next_legal_moves
        ]

        self.memory.push(
            state,
            action_idx,
            reward,
            next_state,
            done,
            next_legal_indices
        )

    def train_step(self, batch_size=None):
        """Executa um passo de treinamento DQN com máscara de ações legais."""

        batch_size = batch_size or self.batch_size

        if len(self.memory) < batch_size:
            return 0.0

        transitions = self.memory.sample(batch_size)

        (
            states,
            actions,
            rewards,
            next_states,
            dones,
            next_legal_indices
        ) = zip(*transitions)

        state_batch = torch.stack(states).to(self.device)

        action_batch = torch.tensor(
            actions,
            dtype=torch.long,
            device=self.device
        ).unsqueeze(1)

        reward_batch = torch.tensor(
            rewards,
            dtype=torch.float32,
            device=self.device
        ).unsqueeze(1)

        next_state_batch = torch.stack(next_states).to(self.device)

        done_batch = torch.tensor(
            dones,
            dtype=torch.float32,
            device=self.device
        ).unsqueeze(1)

        # Q(s, a)
        self.policy_net.train()

        q_eval = self.policy_net(state_batch).gather(
            1,
            action_batch
        )

        # Cálculo de Q(s', a') utilizando somente ações legais
        with torch.no_grad():

            # Double DQN: policy_net escolhe a melhor ação legal e target_net
            # estima seu valor. Isso reduz a superestimação típica do DQN.
            next_policy_values = self.policy_net(next_state_batch)
            next_target_values = self.target_net(next_state_batch)

            if next_policy_values.shape[1] != 36 or next_target_values.shape[1] != 36:
                raise ValueError("IsolationNet deve retornar 36 valores por estado.")

            next_actions = torch.zeros(
                (batch_size, 1), dtype=torch.long, device=self.device
            )
            valid_rows = []
            for i in range(batch_size):
                if dones[i]:
                    continue
                legal_indices = next_legal_indices[i]
                if not legal_indices:
                    raise ValueError("Estado não terminal sem movimentos legais.")
                legal_values = next_policy_values[i, legal_indices]
                next_actions[i, 0] = legal_indices[torch.argmax(legal_values).item()]
                valid_rows.append(i)

            next_q = torch.zeros((batch_size, 1), dtype=torch.float32, device=self.device)
            if valid_rows:
                rows = torch.tensor(valid_rows, dtype=torch.long, device=self.device)
                next_q[rows] = next_target_values[rows].gather(1, next_actions[rows])

            q_target = reward_batch + self.gamma * (1 - done_batch) * next_q

        # Cálculo da perda
        loss = self.criterion(q_eval, q_target)

        # Retropropagação
        self.optimizer.zero_grad()

        loss.backward()

        # Controle dos gradientes
        torch.nn.utils.clip_grad_norm_(
            self.policy_net.parameters(),
            max_norm=1.0
        )

        self.optimizer.step()

        # Decaimento de epsilon
        self.epsilon = max(
            self.epsilon_end,
            self.epsilon * self.epsilon_decay
        )

        # Atualização da rede-alvo
        self.training_steps += 1

        if self.training_steps % self.target_update == 0:
            self.update_target_network()

        return loss.item()

    def update_target_network(self):
        """Atualiza a rede-alvo."""

        self.target_net.load_state_dict(
            self.policy_net.state_dict()
        )

    def save(self, filepath):
        """Salva o estado do agente."""

        torch.save(
            {
                "policy_net": self.policy_net.state_dict(),
                "target_net": self.target_net.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "epsilon": self.epsilon,
                "training_steps": self.training_steps,
                "algorithm": "Double DQN",
                "input_channels": 5
            },
            filepath
        )

    def load(self, filepath):
        """Carrega o estado salvo do agente."""

        checkpoint = torch.load(
            filepath,
            map_location=self.device,
            weights_only=True
        )

        self.policy_net.load_state_dict(
            checkpoint["policy_net"]
        )

        self.target_net.load_state_dict(
            checkpoint["target_net"]
        )

        self.optimizer.load_state_dict(
            checkpoint["optimizer"]
        )

        self.epsilon = checkpoint["epsilon"]
        self.training_steps = checkpoint["training_steps"]

        self.target_net.eval()


if __name__ == "__main__":

    agent = DQNAgent()

    print("DQNAgent inicializado com sucesso!")
    print(f"Dispositivo: {agent.device}")
    print(f"Epsilon inicial: {agent.epsilon}")