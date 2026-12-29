import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader


def train(model, optimizer, examples, epochs=10, batch_size=256):
    """examples : liste de tuples (état encodé, pi, z)."""
    device = next(model.parameters()).device

    # Liste de tuples → trois tenseurs batchés
    states, pis, zs = zip(*examples)
    states = torch.tensor(np.array(states), dtype=torch.float32)  # (N, 1, 3, 3)
    pis = torch.tensor(np.array(pis), dtype=torch.float32)        # (N, 9)
    zs = torch.tensor(np.array(zs), dtype=torch.float32)          # (N,)

    loader = DataLoader(TensorDataset(states, pis, zs),
                        batch_size=batch_size, shuffle=True)

    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for s, pi, z in loader:
            s, pi, z = s.to(device), pi.to(device), z.to(device)

            optimizer.zero_grad()
            logits, v = model(s)

            # Cross-entropy avec cible « douce » : -Σ pi · log p
            loss_pi = -(pi * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
            loss_v = F.mse_loss(v, z)
            loss = loss_pi + loss_v

            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(s)

        print(f"epoch {epoch + 1}/{epochs} - loss {total_loss / len(states):.4f}")