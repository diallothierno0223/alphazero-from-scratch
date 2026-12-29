import torch
import torch.nn.functional as F

from game_rl.models.model import use_amp


def train(model, optimizer, buffer, n_steps=1000, batch_size=512):
    """n_steps pas de gradient, chacun sur un mini-batch tiré au hasard dans le buffer (comme AlphaZero).

    Plus rapide que des epochs complètes sur tout le buffer, et le coût ne grandit plus avec sa taille."""
    if len(buffer) == 0 :
        return

    device = next(model.parameters()).device
    amp = use_amp(device)

    model.train()
    total_pi = torch.zeros((), device=device)
    total_v = torch.zeros((), device=device)
    for step in range(n_steps):
        s, pi, z = buffer.sample(batch_size)
        s = torch.from_numpy(s).to(device, dtype=torch.float32)     # (B, C, H, W), stocké en int8
        pi = torch.from_numpy(pi).to(device)                       # (B, action_size)
        z = torch.from_numpy(z).to(device)                         # (B,)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            logits, v = model(s)

        # Cross-entropy avec cible « douce » : -Σ pi · log p   (calculées en float32)
        loss_pi = -(pi * F.log_softmax(logits.float(), dim=1)).sum(dim=1).mean()
        loss_v = F.mse_loss(v.float(), z)
        loss = loss_pi + loss_v

        loss.backward()
        optimizer.step()

        # Pas de .item() à chaque pas : ça forcerait le CPU à attendre le GPU
        total_pi += loss_pi.detach()
        total_v += loss_v.detach()

    print(f"{n_steps} pas x {batch_size} - loss pi {total_pi.item() / n_steps:.4f} - loss v {total_v.item() / n_steps:.4f}")
