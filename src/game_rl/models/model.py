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
        x = torch.from_numpy(x).float().unsqueeze(0).to(device)    # type: ignore

        state = self.training
        self.eval()
        with torch.no_grad():
            logits, v = self(x)
            logits = logits.squeeze(0)
            pi = self.softmax(logits)
        self.train(state)
        return pi.cpu().numpy(), v.item()