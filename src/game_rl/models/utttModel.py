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
        self.dense = nn.Linear(self.channel * 9 * 9, self.n_dense)

        self.pi_out = nn.Linear(self.n_dense, output_shape)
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
        x = self.flatten(x)
        x = self.dense(x)

        pi_out = self.pi_out(x)

        v_out = self.v_out(x)
        v_out = self.tanh(v_out).squeeze(-1)
        

        return pi_out, v_out
