import torch
from torch import nn 
import numpy as np

class MorpionPolicyValueNet(nn.Module) : 

    def __init__(self, input_shape : tuple, output_shape) -> None:
        super().__init__()
        self.n_filtre = 64
        self.n_dense = 128
        self.kernel_size = 3
        self.stride = 1
        self.padding = 1

        self.relu = nn.ReLU()
        self.tanh = nn.Tanh()
        self.softmax = nn.Softmax(dim=-1)

        self.conv = nn.Conv2d(input_shape[0], self.n_filtre, self.kernel_size, self.stride, self.padding)
        self.flatten = nn.Flatten()

        in_dense = input_shape[1] * input_shape[2] * self.n_filtre
        self.dense = nn.Linear(in_dense, self.n_dense)

        self.pi_out = nn.Linear(self.n_dense, output_shape)
        self.v_out = nn.Linear(self.n_dense, 1)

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

  