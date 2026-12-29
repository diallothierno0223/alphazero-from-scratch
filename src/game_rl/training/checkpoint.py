from pathlib import Path

import torch

from game_rl.training.buffer import ReplayBuffer


def save_checkpoint(network: torch.nn.Module, optimizer: torch.optim.Optimizer,
                    buffer: ReplayBuffer, iteration: int, path: Path, name: str) -> None:
    if path.exists() and not path.is_dir():
        raise NotADirectoryError(f"{path} existe mais n'est pas un dossier")
    path.mkdir(parents=True, exist_ok=True)

    torch.save({
        "model": network.state_dict(),
        "optimizer": optimizer.state_dict(),
        "buffer": buffer.state_dict(),
        "iteration": iteration,
    }, path / name)


def load_checkpoint(path: Path, name: str, network: torch.nn.Module,
                    optimizer: torch.optim.Optimizer, buffer: ReplayBuffer) -> int:
    """Charge les poids dans network et optimizer, et les exemples dans buffer (sur place).
    Accepte aussi les anciens checkpoints (buffer sauvé comme liste de tuples).
    Renvoie l'itération."""
    file = path / name
    if not file.is_file():
        raise FileNotFoundError(f"{file} n'existe pas ou n'est pas un fichier")

    device = next(network.parameters()).device
    data = torch.load(file, map_location=device, weights_only=False)

    network.load_state_dict(data["model"])
    optimizer.load_state_dict(data["optimizer"])
    buffer.load_state_dict(data["buffer"])

    return data["iteration"]
