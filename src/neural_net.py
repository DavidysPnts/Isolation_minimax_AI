import os
import torch
import torch.nn as nn


class IsolationNet(nn.Module):
    """
    Rede Neural Convolucional + MLP para avaliação de estados
    do tabuleiro Isolation.

    Entrada: (batch, 3, 6, 6).

    Saída:
    - output_dim=1: avaliação escalar em [-1, 1].
    - output_dim=36: valores Q para as 36 posições do tabuleiro.
    """

    def __init__(self, board_size=6, output_dim=1):
        super().__init__()

        if board_size <= 0:
            raise ValueError("board_size deve ser positivo.")

        if output_dim <= 0:
            raise ValueError("output_dim deve ser positivo.")

        self.board_size = board_size
        self.output_dim = output_dim

        # Bloco convolucional
        self.conv_block = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )

        flat_dim = 64 * board_size * board_size

        # Camadas intermediárias
        self.fc_block = nn.Sequential(
            nn.Flatten(),

            nn.Linear(flat_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),

            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            nn.Linear(64, output_dim)
        )

        # Tanh somente na avaliação escalar.
        self.output_activation = (
            nn.Tanh() if output_dim == 1 else nn.Identity()
        )

    def forward(self, x):

        if x.dim() == 3:
            x = x.unsqueeze(0)

        features = self.conv_block(x)

        output = self.fc_block(features)

        return self.output_activation(output)

    def predict(self, state_tensor, device="cpu"):
        """Avalia um estado individual."""

        self.eval()

        with torch.no_grad():

            if not isinstance(state_tensor, torch.Tensor):
                tensor = torch.tensor(
                    state_tensor,
                    dtype=torch.float32,
                    device=device
                )
            else:
                tensor = state_tensor.to(
                    device=device,
                    dtype=torch.float32
                )

            if tensor.dim() == 3:
                tensor = tensor.unsqueeze(0)

            value = self.forward(tensor)

            if self.output_dim == 1:
                return float(value.squeeze().item())

            return value.squeeze(0).cpu().tolist()

    def save_checkpoint(
        self,
        filepath,
        optimizer=None,
        epoch=0,
        extra_meta=None
    ):
        """Salva os pesos e metadados do modelo."""

        directory = os.path.dirname(filepath)

        if directory:
            os.makedirs(directory, exist_ok=True)

        checkpoint = {
            "board_size": self.board_size,
            "output_dim": self.output_dim,
            "model_state_dict": self.state_dict(),
            "epoch": epoch
        }

        if optimizer is not None:
            checkpoint["optimizer_state_dict"] = optimizer.state_dict()

        if extra_meta is not None:
            checkpoint["meta"] = extra_meta

        torch.save(checkpoint, filepath)

    def load_checkpoint(
        self,
        filepath,
        optimizer=None,
        device="cpu"
    ):
        """Carrega os pesos do modelo."""

        checkpoint = torch.load(
            filepath,
            map_location=device,
            weights_only=True
        )

        if checkpoint.get("output_dim", 1) != self.output_dim:
            raise ValueError(
                "A dimensão de saída do checkpoint "
                "é incompatível com o modelo."
            )

        self.load_state_dict(checkpoint["model_state_dict"])

        if optimizer is not None and "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(
                checkpoint["optimizer_state_dict"]
            )

        self.to(device)

        return checkpoint