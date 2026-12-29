from game_rl.models.morpionModel import MorpionPolicyValueNet
from game_rl.models.utttModel import UTTTPolicyValueNet

import torch
from torch import nn
import numpy as np


class PolicyValueNet(UTTTPolicyValueNet) : 

    def __init__(self, input_shape : tuple, output_shape) -> None:
        super().__init__(input_shape=input_shape, output_shape=output_shape)

        self.softmax = nn.Softmax(dim=-1)

       

    def predict(self, x: np.ndarray):
        device = next(self.parameters()).device
        is_batch = x.ndim == 4  # (B, C, H, W) vs (C, H, W)

        x_t = torch.from_numpy(x).float().to(device)
        if not is_batch:
            x_t = x_t.unsqueeze(0)

        state = self.training
        self.eval()
        with torch.no_grad():
            logits, v = self(x_t)
            pi = self.softmax(logits)
        self.train(state)

        pi_np = pi.cpu().numpy()
        v_np = v.cpu().numpy()

        if not is_batch:
            return pi_np[0], float(v_np[0])
        return pi_np, v_np