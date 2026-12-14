import os
import torch
import torch.nn as nn


class IsolationNet(nn.Module):
    """
    Rede Neural Convolucional + MLP para avaliação de estados do tabuleiro Isolation.
    Recebe um tensor de entrada (batch, 3, 6, 6) e retorna um valor escalar em [-1, 1].
    """

    def __init__(self, board_size=6):
        super().__init__()
        self.board_size = board_size

        # Bloco Convolucional para capturar padrões espaciais (corredores, bloqueios e proximidade)
        self.conv_block = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )

        flat_dim = 64 * board_size * board_size

        # Cabeça MLP para estimação do valor da posição em [-1, 1]
        self.fc_block = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Tanh(),
        )

    def forward(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(0)
        features = self.conv_block(x)
        return self.fc_block(features)

    def predict(self, state_tensor, device="cpu"):
        """Avalia um único estado (numpy array ou torch.Tensor (3, 6, 6)) retornando float em [-1, 1]."""
        self.eval()
        with torch.no_grad():
            if not isinstance(state_tensor, torch.Tensor):
                tensor = torch.tensor(state_tensor, dtype=torch.float32, device=device)
            else:
                tensor = state_tensor.to(device=device, dtype=torch.float32)

            if tensor.dim() == 3:
                tensor = tensor.unsqueeze(0)

            value = self.forward(tensor)
            return float(value.squeeze().item())

    def save_checkpoint(self, filepath, optimizer=None, epoch=0, extra_meta=None):
        """Salva os pesos do modelo (e metadados opcionais de treino) em disco."""
        directory = os.path.dirname(filepath)
        if directory:
            os.makedirs(directory, exist_ok=True)

        checkpoint = {
            "board_size": self.board_size,
            "model_state_dict": self.state_dict(),
            "epoch": epoch,
        }
        if optimizer is not None:
            checkpoint["optimizer_state_dict"] = optimizer.state_dict()
        if extra_meta is not None:
            checkpoint["meta"] = extra_meta

        torch.save(checkpoint, filepath)

    def load_checkpoint(self, filepath, optimizer=None, device="cpu"):
        """Carrega os pesos do modelo a partir de um checkpoint salvo."""
        checkpoint = torch.load(filepath, map_location=device, weights_only=True)
        self.load_state_dict(checkpoint["model_state_dict"])
        if optimizer is not None and "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.to(device)
        return checkpoint