"""WNO2d model definition."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .wavelet_convolution_v3 import WaveConv2d


torch.manual_seed(0)
np.random.seed(0)


class WNO2d(nn.Module):
    def __init__(
        self,
        width,
        level,
        layers,
        size,
        wavelet,
        in_channel,
        out_channel,
        grid_range,
        omega,
        padding=0,
    ):
        super().__init__()

        self.level = level
        self.width = width
        self.layers = layers
        self.size = size
        self.wavelet = wavelet
        self.omega = omega
        self.in_channel = in_channel
        self.out_channel = out_channel
        self.grid_range = grid_range
        self.padding = padding

        self.conv = nn.ModuleList()
        self.w = nn.ModuleList()

        self.fc0 = nn.Conv2d(in_channel, width, kernel_size=1)
        for _ in range(self.layers):
            self.conv.append(
                WaveConv2d(
                    self.width,
                    self.width,
                    self.level,
                    size=self.size,
                    wavelet=self.wavelet,
                    omega=self.omega,
                )
            )
            self.w.append(nn.Conv2d(self.width, self.width, 1))

        self.fc1 = nn.Conv2d(width, 128, 1)
        self.fc2 = nn.Conv2d(128, self.out_channel, 1)

    def forward(self, *args, **kwargs):
        x = kwargs.get("x", None)
        _ = kwargs.get("y", None)
        if x is None and len(args) > 0:
            x = args[0]
        if x is None:
            raise ValueError("WNO2d.forward() requires input tensor 'x'.")

        grid = self.get_grid(x.shape, x.device)
        x = torch.cat((x, grid), dim=1)
        x = self.fc0(x)

        if self.padding != 0:
            x = F.pad(x, [0, self.padding, 0, self.padding])

        for index, (convl, wl) in enumerate(zip(self.conv, self.w)):
            conv_out = convl(x)
            weight_out = wl(x)
            conv_out, weight_out = self.align_tensor_sizes(conv_out, weight_out)
            x = conv_out + weight_out
            if index != self.layers - 1:
                x = F.mish(x)

        if self.padding != 0:
            x = x[..., :-self.padding, :-self.padding]

        x = F.mish(self.fc1(x))
        x = self.fc2(x)
        return x

    def get_grid(self, shape, device):
        batchsize, size_x, size_y = shape[0], shape[2], shape[3]
        gridx = torch.tensor(np.linspace(0, 1, size_x), dtype=torch.float, device=device)
        gridx = gridx.reshape(1, 1, size_x, 1).repeat([batchsize, 1, 1, size_y])
        gridy = torch.tensor(np.linspace(0, 1, size_y), dtype=torch.float, device=device)
        gridy = gridy.reshape(1, 1, 1, size_y).repeat([batchsize, 1, size_x, 1])
        return torch.cat((gridx, gridy), dim=1)

    def align_tensor_sizes(self, a, b):
        h = min(a.shape[-2], b.shape[-2])
        w = min(a.shape[-1], b.shape[-1])
        return a[..., :h, :w], b[..., :h, :w]
