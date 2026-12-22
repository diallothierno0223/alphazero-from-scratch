from collections import deque
from pathlib import Path

import torch


def save_checkpoint(network: torch.nn.Module, optimizer: torch.optim.Optimizer,
                    buffer: deque, iteration: int, path: Path, name: str) -> None:
    if path.exists() and not path.is_dir():
        raise NotADirectoryError(f"{path} existe mais n'est pas un dossier")
    path.mkdir(parents=True, exist_ok=True)

    torch.save({
        "model": network.state_dict(),
        "optimizer": optimizer.state_dict(),
        "buffer": list(buffer),
        "iteration": iteration,
    }, path / name)


def load_checkpoint(path: Path, name: str, network: torch.nn.Module,
                    optimizer: torch.optim.Optimizer, max_buffer: int) -> tuple[deque, int]:
    """Charge les poids dans network et optimizer (sur place).
    Renvoie (buffer, itération)."""
    file = path / name
    if not file.is_file():
        raise FileNotFoundError(f"{file} n'existe pas ou n'est pas un fichier")

    device = next(network.parameters()).device
    data = torch.load(file, map_location=device, weights_only=False)

    network.load_state_dict(data["model"])
    optimizer.load_state_dict(data["optimizer"])
    buffer = deque(data["buffer"], maxlen=max_buffer)

    return buffer, data["iteration"]