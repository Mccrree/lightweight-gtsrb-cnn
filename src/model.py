"""Compact CNN for 48 x 48 RGB traffic-sign classification."""

import torch
import torch.nn as nn


class CNN(nn.Module):
    def __init__(self, base_channel_count: int = 16, class_count: int = 43):
        super().__init__()
        self.firstConv = nn.Conv2d(3, base_channel_count, 3, padding=1, bias=False)
        self.firstBN = nn.BatchNorm2d(base_channel_count)
        self.firstReLU = nn.ReLU(inplace=True)
        self.firstPool = nn.MaxPool2d(2, 2)

        self.secondConv = nn.Conv2d(base_channel_count, base_channel_count * 2, 3, padding=1, bias=False)
        self.secondBN = nn.BatchNorm2d(base_channel_count * 2)
        self.secondReLU = nn.ReLU(inplace=True)
        self.secondPool = nn.MaxPool2d(2, 2)

        self.thirdConv = nn.Conv2d(base_channel_count * 2, base_channel_count * 4, 3, padding=1, bias=False)
        self.thirdBN = nn.BatchNorm2d(base_channel_count * 4)
        self.thirdReLU = nn.ReLU(inplace=True)
        self.thirdPool = nn.MaxPool2d(2, 2)

        self.globalPoolToOne = nn.AdaptiveAvgPool2d(1)
        self.firstFC = nn.Linear(base_channel_count * 4, 128)
        self.secondFC = nn.Linear(128, class_count)
        self.finalDropout = nn.Dropout(0.3)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = self.firstPool(self.firstReLU(self.firstBN(self.firstConv(images))))
        x = self.secondPool(self.secondReLU(self.secondBN(self.secondConv(x))))
        x = self.thirdPool(self.thirdReLU(self.thirdBN(self.thirdConv(x))))
        x = torch.flatten(self.globalPoolToOne(x), 1)
        x = self.finalDropout(x)
        x = torch.relu(self.firstFC(x))
        x = self.finalDropout(x)
        return self.secondFC(x)

