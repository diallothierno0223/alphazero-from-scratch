import torch
from torch import nn 
import numpy as np


class RestNetBlock(nn.Module) : 
    def __init__(self, n_channel, kernel = (3, 3), stride = (1, 1), padding="same") : 
        super().__init__()
        self.relu = nn.ReLU()
        self.tanh = nn.Tanh()
        self.softmax = nn.Softmax(dim=-1)

        self.conv11 = nn.Conv2d(n_channel, n_channel, kernel, stride, padding=padding)
        self.bn11 = nn.BatchNorm2d(n_channel)
        self.conv12 = nn.Conv2d(n_channel, n_channel, kernel, stride, padding=padding)
        self.bn12 = nn.BatchNorm2d(n_channel)


    def forward(self, identity) :
        x = self.bn11(identity)
        x = self.relu(x)
        x = self.conv11(x)

        x = self.bn12(x)
        x = self.relu(x)
        x = self.conv12(x)

        return x + identity


class UTTTPolicyValueNet(nn.Module) : 

    def __init__(self, input_shape : tuple, output_shape) -> None:
        super().__init__()
        self.relu = nn.ReLU()
        self.tanh = nn.Tanh()
        self.softmax = nn.Softmax(dim=-1)

        self.channel = 128
        self.n_dense = 256

        self.stem = nn.Conv2d(input_shape[0], self.channel, 1, 1, padding="same")
        self.resnet1 = RestNetBlock(self.channel)
        self.resnet2 = RestNetBlock(self.channel)
        self.resnet3 = RestNetBlock(self.channel)
        self.resnet4 = RestNetBlock(self.channel)
        self.resnet5 = RestNetBlock(self.channel)

        self.bn = nn.BatchNorm2d(self.channel)
        self.flatten = nn.Flatten()
        n_cases = input_shape[1] * input_shape[2]

        # Têtes séparées (comme AlphaZero) : une tête de valeur qui partage une couche linéaire
        # avec la politique sature son tanh à ±1 dès le début et n'apprend plus rien.
        # Tête politique : conv 1x1 -> BN -> ReLU -> linéaire
        self.pi_conv = nn.Conv2d(self.channel, 2, 1)
        self.pi_bn = nn.BatchNorm2d(2)
        self.pi_out = nn.Linear(2 * n_cases, output_shape)

        # Tête valeur : conv 1x1 -> BN -> ReLU -> dense -> ReLU -> linéaire -> tanh
        self.v_conv = nn.Conv2d(self.channel, 1, 1)
        self.v_bn = nn.BatchNorm2d(1)
        self.dense = nn.Linear(n_cases, self.n_dense)
        self.v_out = nn.Linear(self.n_dense, 1)


    def forward(self, x) : 
        x = self.stem(x)
        x = self.resnet1(x)
        x = self.resnet2(x)
        x = self.resnet3(x)
        x = self.resnet4(x)
        x = self.resnet5(x)
        x = self.bn(x)
        x = self.relu(x)

        pi = self.relu(self.pi_bn(self.pi_conv(x)))
        pi_out = self.pi_out(self.flatten(pi))

        v = self.relu(self.v_bn(self.v_conv(x)))
        v = self.relu(self.dense(self.flatten(v)))
        v_out = self.v_out(v)
        v_out = self.tanh(v_out).squeeze(-1)
        

        return pi_out, v_out
