import jax
import jax.numpy as jnp
import flax.nnx as nnx
from functools import partial
import numpy as np
from typing import Tuple


class MLP(nnx.Module):
    def __init__(self, dim_in:int, dim_out:int, hidden:int, depth:int=1, activation:str='silu', norm:str='RMSNorm', last=True, rngs:nnx.Rngs = nnx.Rngs(0)):
        dims = [dim_in] + [hidden] * (depth - 1) + [dim_out]
        act = getattr(nnx, activation)
        norm_cls = getattr(nnx, norm)
        layers = []
        _depth = depth
        if last:
            _depth -= 1
        for i in range(_depth):
            layers.append(nnx.Linear(dims[i], dims[i + 1], rngs=rngs))
            if len(norm): layers.append(norm_cls(num_features=dims[i + 1], rngs=rngs))
            layers.append(act)
        if last:
            layers.append(nnx.Linear(dims[-2], dims[-1], rngs=rngs))
            if len(norm): layers.append(norm_cls(num_features=dims[-1], rngs=rngs))
        self.layers = nnx.Sequential(*layers)

    def __call__(self, x):
        return self.layers(x)


class SpectralConv2d(nnx.Module):
    def __init__(self, in_channels, out_channels, modes1, modes2, rngs:nnx.Rngs = nnx.Rngs(0)):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2
        scale = 1 / (in_channels * out_channels)

        self.weights1 = nnx.Param(scale * (jax.random.normal(rngs.params(), (in_channels, out_channels, modes1, modes2)) +
                                           1j * jax.random.normal(rngs.params(), (in_channels, out_channels, modes1, modes2))))
        self.weights2 = nnx.Param(scale * (jax.random.normal(rngs.params(), (in_channels, out_channels, modes1, modes2)) +
                                           1j * jax.random.normal(rngs.params(), (in_channels, out_channels, modes1, modes2))))

    def compl_mul2d(self, input, weights):
        return jnp.einsum("bxyi,ioxy->bxyo", input, weights)

    def __call__(self, x):
        x_ft = jnp.fft.rfft2(x, axes=(-3, -2))
        B, H, W_ft, _ = x_ft.shape

        out_ft = jnp.zeros((B, H, W_ft, self.out_channels), dtype=jnp.complex64)

        out_ft = out_ft.at[:, :self.modes1, :self.modes2, :].set(
            self.compl_mul2d(x_ft[:, :self.modes1, :self.modes2, :], self.weights1)
        )
        out_ft = out_ft.at[:, -self.modes1:, :self.modes2, :].set(
            self.compl_mul2d(x_ft[:, -self.modes1:, :self.modes2, :], self.weights2)
        )

        x = jnp.fft.irfft2(out_ft, s=(x.shape[-3], x.shape[-2]), axes=(-3, -2))
        return x


class FNO2D(nnx.Module):
    def __init__(self, in_dim, out_dim, modes1, modes2, width, use_position=True, rngs:nnx.Rngs = nnx.Rngs(0)):
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.modes1 = modes1
        self.modes2 = modes2
        self.width = width
        self.use_position = use_position

        appended_dim = 2 if use_position else 0
        self.p = nnx.Conv(in_dim + appended_dim, width, kernel_size=(1, 1), rngs=rngs)

        self.conv0 = SpectralConv2d(width, width, modes1, modes2, rngs=rngs)
        self.conv1 = SpectralConv2d(width, width, modes1, modes2, rngs=rngs)
        self.conv2 = SpectralConv2d(width, width, modes1, modes2, rngs=rngs)
        self.conv3 = SpectralConv2d(width, width, modes1, modes2, rngs=rngs)

        self.mlp0 = MLP(width, width, width, rngs=rngs)
        self.mlp1 = MLP(width, width, width, rngs=rngs)
        self.mlp2 = MLP(width, width, width, rngs=rngs)
        self.mlp3 = MLP(width, width, width, rngs=rngs)

        self.w0 = nnx.Conv(width, width, kernel_size=(1, 1), rngs=rngs)
        self.w1 = nnx.Conv(width, width, kernel_size=(1, 1), rngs=rngs)
        self.w2 = nnx.Conv(width, width, kernel_size=(1, 1), rngs=rngs)
        self.w3 = nnx.Conv(width, width, kernel_size=(1, 1), rngs=rngs)

        self.q = MLP(width, out_dim, width * 4, rngs=rngs)

    def __call__(self, x, **kwargs):
        if self.use_position:
            grid = self.get_grid(x.shape)
            x = jnp.concatenate([x, grid], axis=1)
        
        x = jnp.permute_dims(x, (0, 2, 3, 1))

        x = self.p(x)

        x1 = self.conv0(x)
        x1 = self.mlp0(x1)
        x2 = self.w0(x)
        x = jax.nn.gelu(x1 + x2)

        x1 = self.conv1(x)
        x1 = self.mlp1(x1)
        x2 = self.w1(x)
        x = jax.nn.gelu(x1 + x2)

        x1 = self.conv2(x)
        x1 = self.mlp2(x1)
        x2 = self.w2(x)
        x = jax.nn.gelu(x1 + x2)

        x1 = self.conv3(x)
        x1 = self.mlp3(x1)
        x2 = self.w3(x)
        x = x1 + x2

        x = self.q(x)
        x = jnp.permute_dims(x, (0, 3, 1, 2))
        return x

    def get_grid(self, shape: Tuple[int],):
        batchsize, _, size_x, size_y = shape
        gridx = jnp.linspace(0, 1, size_x).reshape(1, 1, size_x, 1).repeat(batchsize, axis=0).repeat(size_y, axis=3)
        gridy = jnp.linspace(0, 1, size_y).reshape(1, 1, 1, size_y).repeat(batchsize, axis=0).repeat(size_x, axis=2)
        return jnp.concatenate([gridx, gridy], axis=1)