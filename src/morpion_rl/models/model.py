from typing import Any

from morpion_rl.games.base import Base
import numpy as np

import torch
from torch import nn


# def model(board : Base) : 
#     return np.ones(9) / 9, 0.0

class PolicyValueNet(nn.Module) : 

    def __init__(self, input_shape : tuple, output_shape, n_filtre = 64, n_dense = 128, kernel_size = 3, stride = 1, padding = 1) -> None:
        super().__init__()

        self.relu = nn.ReLU()
        self.tanh = nn.Tanh()
        self.softmax = nn.Softmax(dim=-1)

        self.conv = nn.Conv2d(input_shape[0], n_filtre, kernel_size, stride, padding)
        self.flatten = nn.Flatten()

        in_dense = input_shape[1] * input_shape[2] * n_filtre
        self.dense = nn.Linear(in_dense, n_dense)

        self.pi_out = nn.Linear(n_dense, output_shape)
        self.v_out = nn.Linear(n_dense, 1)

    def forward(self, x) : 
        x = self.conv(x)
        x = self.flatten(x)

        x = self.relu(x)

        x = self.dense(x)
        x = self.relu(x)

        pi_out = self.pi_out(x)

        v_out = self.v_out(x)
        v_out = self.tanh(v_out).squeeze(-1)
        

        return pi_out, v_out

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