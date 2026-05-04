"""Wavelet convolution layers implemented with ptwt (no pytorch_wavelets)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

try:
    import ptwt
    import pywt
    from ptwt.conv_transform_3 import wavedec3, waverec3
except ImportError as exc:  # pragma: no cover - import guard
    raise ImportError(
        "Wavelet convolution requires `ptwt` and `pywavelets`. "
        "Install with: pip install ptwt pywavelets"
    ) from exc


class WaveConv1d(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        level,
        size,
        wavelet="db4",
        mode="symmetric",
        omega=4,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.level = level
        if np.isscalar(size):
            self.size = int(size)
        else:
            raise Exception("size: WaveConv1d accepts signal length in scalar only")
        self.wavelet = wavelet
        self.mode = mode

        dummy_data = torch.randn(1, 1, self.size)
        mode_data = ptwt.wavedec(dummy_data, self.wavelet, mode=self.mode, level=self.level)[0]
        self.modes = mode_data.shape[-1]
        self.omega = omega
        self.effective_modes = self.modes // self.omega + 1

        self.scale = 1 / (in_channels * out_channels)
        self.weights_approx = nn.Parameter(
            self.scale * torch.rand(in_channels, out_channels, self.effective_modes, dtype=torch.cfloat)
        )
        self.weights_detail = nn.Parameter(
            self.scale * torch.rand(in_channels, out_channels, self.effective_modes, dtype=torch.cfloat)
        )

    def mul1d(self, input, weights):
        return torch.einsum("bix,iox->box", input, weights)

    def spectralconv(self, waves, weights):
        xw = torch.fft.rfft(waves)
        modes = min(self.effective_modes, xw.shape[-1], weights.shape[-1])
        conv_out = torch.zeros(
            waves.shape[0],
            self.out_channels,
            waves.shape[-1] // 2 + 1,
            dtype=torch.cfloat,
            device=waves.device,
        )
        conv_out[:, :, :modes] = self.mul1d(xw[:, :, :modes], weights[:, :, :modes])
        return torch.fft.irfft(conv_out, n=waves.shape[-1])

    def _resolve_level(self, x):
        target = self.level
        if x.shape[-1] > self.size:
            factor = int(np.log2(x.shape[-1] // self.size))
            target = self.level + factor
        elif x.shape[-1] < self.size:
            factor = int(np.log2(self.size // x.shape[-1]))
            target = self.level - factor
        return max(1, target)

    def forward(self, x):
        in_len = x.shape[-1]
        target_level = self._resolve_level(x)

        coeffs = ptwt.wavedec(x, self.wavelet, mode=self.mode, level=target_level)
        x_ft = coeffs[0]
        x_coeff = list(coeffs[1:])

        out_ft = self.spectralconv(x_ft, self.weights_approx)
        out_coeff = [
            torch.zeros(
                x.shape[0], self.out_channels, coeffs.shape[-1], dtype=coeffs.dtype, device=x.device
            )
            for coeffs in x_coeff
        ]
        if out_coeff:
            # pytorch_wavelets uses detail order [fine -> coarse], while ptwt/pywt uses [coarse -> fine].
            # Old implementation acted on the coarsest detail band, so with ptwt we need index 0.
            out_coeff[0] = self.spectralconv(x_coeff[0].clone(), self.weights_detail)

        out = ptwt.waverec([out_ft, *out_coeff], self.wavelet)
        return out[..., :in_len]


class WaveConv2d(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        level,
        size,
        wavelet,
        mode="symmetric",
        omega=8,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.level = level
        if isinstance(size, list):
            if len(size) != 2:
                raise Exception("size: WaveConv2d accepts the size of 2D signal in list with 2 elements")
            self.size = [int(size[0]), int(size[1])]
        else:
            raise Exception("size: WaveConv2d accepts size of 2D signal in list")
        self.wavelet = wavelet
        self.mode = mode

        dummy_data = torch.randn(1, 1, *self.size)
        mode_data = ptwt.wavedec2(dummy_data, self.wavelet, mode=self.mode, level=self.level)[0]
        self.modes1 = mode_data.shape[-2]
        self.modes2 = mode_data.shape[-1]
        self.omega = omega
        self.effective_modes_x = min(self.modes1, omega)
        self.effective_modes_y = min(self.modes2, omega)

        self.scale = 1 / (in_channels * out_channels)
        self.weights_a1 = nn.Parameter(
            self.scale
            * torch.rand(in_channels, out_channels, self.effective_modes_x, self.effective_modes_y, dtype=torch.cfloat)
        )
        self.weights_a2 = nn.Parameter(
            self.scale
            * torch.rand(in_channels, out_channels, self.effective_modes_x, self.effective_modes_y, dtype=torch.cfloat)
        )
        self.weights_h1 = nn.Parameter(
            self.scale
            * torch.rand(in_channels, out_channels, self.effective_modes_x, self.effective_modes_y, dtype=torch.cfloat)
        )
        self.weights_h2 = nn.Parameter(
            self.scale
            * torch.rand(in_channels, out_channels, self.effective_modes_x, self.effective_modes_y, dtype=torch.cfloat)
        )
        self.weights_v1 = nn.Parameter(
            self.scale
            * torch.rand(in_channels, out_channels, self.effective_modes_x, self.effective_modes_y, dtype=torch.cfloat)
        )
        self.weights_v2 = nn.Parameter(
            self.scale
            * torch.rand(in_channels, out_channels, self.effective_modes_x, self.effective_modes_y, dtype=torch.cfloat)
        )
        self.weights_d1 = nn.Parameter(
            self.scale
            * torch.rand(in_channels, out_channels, self.effective_modes_x, self.effective_modes_y, dtype=torch.cfloat)
        )
        self.weights_d2 = nn.Parameter(
            self.scale
            * torch.rand(in_channels, out_channels, self.effective_modes_x, self.effective_modes_y, dtype=torch.cfloat)
        )

    def mul2d(self, input, weights):
        return torch.einsum("bixy,ioxy->boxy", input, weights)

    def spectralconv(self, waves, weights1, weights2):
        xw = torch.fft.rfft2(waves)
        modes_x = min(self.effective_modes_x, xw.shape[-2], weights1.shape[-2], weights2.shape[-2])
        modes_y = min(self.effective_modes_y, xw.shape[-1], weights1.shape[-1], weights2.shape[-1])

        conv_out = torch.zeros(
            waves.shape[0],
            self.out_channels,
            waves.shape[-2],
            waves.shape[-1] // 2 + 1,
            dtype=torch.cfloat,
            device=waves.device,
        )
        conv_out[:, :, :modes_x, :modes_y] = self.mul2d(
            xw[:, :, :modes_x, :modes_y], weights1[:, :, :modes_x, :modes_y]
        )
        conv_out[:, :, -modes_x:, :modes_y] = self.mul2d(
            xw[:, :, -modes_x:, :modes_y], weights2[:, :, :modes_x, :modes_y]
        )
        return torch.fft.irfft2(conv_out, s=(waves.shape[-2], waves.shape[-1]))

    def _resolve_level(self, x):
        target = self.level
        if x.shape[-1] > self.size[-1]:
            factor = int(np.log2(x.shape[-1] // self.size[-1]))
            target = self.level + factor
        elif x.shape[-1] < self.size[-1]:
            factor = int(np.log2(self.size[-1] // x.shape[-1]))
            target = self.level - factor
        return max(1, target)

    def forward(self, x):
        in_h, in_w = x.shape[-2], x.shape[-1]
        target_level = self._resolve_level(x)

        coeffs = ptwt.wavedec2(x, self.wavelet, mode=self.mode, level=target_level)
        x_ft = coeffs[0]
        x_coeff = list(coeffs[1:])

        out_ft = self.spectralconv(x_ft, self.weights_a1, self.weights_a2)
        out_coeff = [
            tuple(
                torch.zeros(
                    x.shape[0],
                    self.out_channels,
                    coeff.shape[-2],
                    coeff.shape[-1],
                    dtype=coeff.dtype,
                    device=x.device,
                )
                for coeff in coeffs
            )
            for coeffs in x_coeff
        ]

        if out_coeff:
            # Keep behavior aligned with old pytorch_wavelets code: operate on coarsest detail level.
            h, v, d = x_coeff[0]
            out_coeff[0] = (
                self.spectralconv(h.clone(), self.weights_h1, self.weights_h2),
                self.spectralconv(v.clone(), self.weights_v1, self.weights_v2),
                self.spectralconv(d.clone(), self.weights_d1, self.weights_d2),
            )

        out = ptwt.waverec2([out_ft, *out_coeff], self.wavelet)
        return out[..., :in_h, :in_w]


class WaveConv2dCwt(nn.Module):
    def __init__(self, in_channels, out_channels, level, size, wavelet1, wavelet2, omega=8):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.level = level
        self.size = size
        self.wavelet_level1 = wavelet1
        self.wavelet_level2 = wavelet2
        self.omega = omega

        # ptwt does not provide DTCWT operators; keep interface and use discrete 2D wavelet conv.
        self.discrete_wave_conv = WaveConv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            level=level,
            size=size,
            wavelet=wavelet1,
            mode="symmetric",
            omega=omega,
        )

    def forward(self, x):
        return self.discrete_wave_conv(x)


class WaveConv3d(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        level,
        size,
        wavelet="db4",
        mode="periodic",
        omega=6,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.level = level
        if isinstance(size, list):
            if len(size) != 3:
                raise Exception("size: WaveConv3d accepts the size of 3D signal in list with 3 elements")
            self.size = [int(size[0]), int(size[1]), int(size[2])]
        else:
            raise Exception("size: WaveConv3d accepts size of 3D signal in list")

        self.wavelet = wavelet
        self.mode = mode

        dummy_data = torch.randn(1, *self.size)
        mode_data = wavedec3(dummy_data, pywt.Wavelet(self.wavelet), level=self.level, mode=self.mode)
        self.modes1 = mode_data[0].shape[-3]
        self.modes2 = mode_data[0].shape[-2]
        self.modes3 = mode_data[0].shape[-1]
        self.omega = omega
        self.effective_modes_x = self.modes1 // self.omega + 1
        self.effective_modes_y = self.modes2 // self.omega + 1
        self.effective_modes_z = self.modes3 // self.omega + 1

        self.scale = 1 / (in_channels * out_channels)
        self.weights_a1 = nn.Parameter(
            self.scale
            * torch.rand(
                in_channels,
                out_channels,
                self.effective_modes_x,
                self.effective_modes_y,
                self.effective_modes_z,
                dtype=torch.cfloat,
            )
        )
        self.weights_a2 = nn.Parameter(self.scale * torch.rand_like(self.weights_a1))
        self.weights_a3 = nn.Parameter(self.scale * torch.rand_like(self.weights_a1))
        self.weights_a4 = nn.Parameter(self.scale * torch.rand_like(self.weights_a1))

        self.weights_aad1 = nn.Parameter(self.scale * torch.rand_like(self.weights_a1))
        self.weights_aad2 = nn.Parameter(self.scale * torch.rand_like(self.weights_a1))
        self.weights_aad3 = nn.Parameter(self.scale * torch.rand_like(self.weights_a1))
        self.weights_aad4 = nn.Parameter(self.scale * torch.rand_like(self.weights_a1))
        self.weights_ada1 = nn.Parameter(self.scale * torch.rand_like(self.weights_a1))
        self.weights_ada2 = nn.Parameter(self.scale * torch.rand_like(self.weights_a1))
        self.weights_ada3 = nn.Parameter(self.scale * torch.rand_like(self.weights_a1))
        self.weights_ada4 = nn.Parameter(self.scale * torch.rand_like(self.weights_a1))
        self.weights_add1 = nn.Parameter(self.scale * torch.rand_like(self.weights_a1))
        self.weights_add2 = nn.Parameter(self.scale * torch.rand_like(self.weights_a1))
        self.weights_add3 = nn.Parameter(self.scale * torch.rand_like(self.weights_a1))
        self.weights_add4 = nn.Parameter(self.scale * torch.rand_like(self.weights_a1))
        self.weights_daa1 = nn.Parameter(self.scale * torch.rand_like(self.weights_a1))
        self.weights_daa2 = nn.Parameter(self.scale * torch.rand_like(self.weights_a1))
        self.weights_daa3 = nn.Parameter(self.scale * torch.rand_like(self.weights_a1))
        self.weights_daa4 = nn.Parameter(self.scale * torch.rand_like(self.weights_a1))
        self.weights_dad1 = nn.Parameter(self.scale * torch.rand_like(self.weights_a1))
        self.weights_dad2 = nn.Parameter(self.scale * torch.rand_like(self.weights_a1))
        self.weights_dad3 = nn.Parameter(self.scale * torch.rand_like(self.weights_a1))
        self.weights_dad4 = nn.Parameter(self.scale * torch.rand_like(self.weights_a1))
        self.weights_dda1 = nn.Parameter(self.scale * torch.rand_like(self.weights_a1))
        self.weights_dda2 = nn.Parameter(self.scale * torch.rand_like(self.weights_a1))
        self.weights_dda3 = nn.Parameter(self.scale * torch.rand_like(self.weights_a1))
        self.weights_dda4 = nn.Parameter(self.scale * torch.rand_like(self.weights_a1))
        self.weights_ddd1 = nn.Parameter(self.scale * torch.rand_like(self.weights_a1))
        self.weights_ddd2 = nn.Parameter(self.scale * torch.rand_like(self.weights_a1))
        self.weights_ddd3 = nn.Parameter(self.scale * torch.rand_like(self.weights_a1))
        self.weights_ddd4 = nn.Parameter(self.scale * torch.rand_like(self.weights_a1))

    def mul3d(self, input, weights):
        return torch.einsum("bixyz,ioxyz->boxyz", input, weights)

    def spectralconv(self, waves, weights1, weights2, weights3, weights4):
        xw = torch.fft.rfftn(waves, dim=[-3, -2, -1])

        mx = min(self.effective_modes_x, xw.shape[-3], weights1.shape[-3], weights2.shape[-3])
        my = min(self.effective_modes_y, xw.shape[-2], weights1.shape[-2], weights2.shape[-2])
        mz = min(self.effective_modes_z, xw.shape[-1], weights1.shape[-1], weights2.shape[-1])

        conv_out = torch.zeros(
            waves.shape[0],
            self.out_channels,
            waves.shape[-3],
            waves.shape[-2],
            waves.shape[-1] // 2 + 1,
            dtype=torch.cfloat,
            device=waves.device,
        )
        conv_out[:, :, :mx, :my, :mz] = self.mul3d(
            xw[:, :, :mx, :my, :mz], weights1[:, :, :mx, :my, :mz]
        )
        conv_out[:, :, -mx:, :my, :mz] = self.mul3d(
            xw[:, :, -mx:, :my, :mz], weights2[:, :, :mx, :my, :mz]
        )
        conv_out[:, :, :mx, -my:, :mz] = self.mul3d(
            xw[:, :, :mx, -my:, :mz], weights3[:, :, :mx, :my, :mz]
        )
        conv_out[:, :, -mx:, -my:, :mz] = self.mul3d(
            xw[:, :, -mx:, -my:, :mz], weights4[:, :, :mx, :my, :mz]
        )
        return torch.fft.irfftn(conv_out, s=(waves.shape[-3], waves.shape[-2], waves.shape[-1]))

    def _resolve_level(self, x):
        target = self.level
        if x.shape[-1] > self.size[-1]:
            factor = int(np.log2(x.shape[-1] // self.size[-1]))
            target = self.level + factor
        elif x.shape[-1] < self.size[-1]:
            factor = int(np.log2(self.size[-1] // x.shape[-1]))
            target = self.level - factor
        return max(1, target)

    def forward(self, x):
        bsz, _, in_d, in_h, in_w = x.shape
        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"in_channel mismatch: input has {x.shape[1]} channels, expected {self.in_channels}"
            )
        target_level = self._resolve_level(x)

        x_merged = x.reshape(bsz * self.in_channels, in_d, in_h, in_w)
        x_coeff_merged = list(
            wavedec3(x_merged, pywt.Wavelet(self.wavelet), level=target_level, mode=self.mode)
        )

        x_coeff = [x_coeff_merged[0].reshape(bsz, self.in_channels, *x_coeff_merged[0].shape[-3:])]
        for level_coeff in x_coeff_merged[1:]:
            x_coeff.append(
                {
                    key: value.reshape(bsz, self.in_channels, *value.shape[-3:])
                    for key, value in level_coeff.items()
                }
            )

        x_coeff[0] = self.spectralconv(
            x_coeff[0].clone(), self.weights_a1, self.weights_a2, self.weights_a3, self.weights_a4
        )
        if len(x_coeff) > 1:
            x_coeff[1]["aad"] = self.spectralconv(
                x_coeff[1]["aad"].clone(),
                self.weights_aad1,
                self.weights_aad2,
                self.weights_aad3,
                self.weights_aad4,
            )
            x_coeff[1]["ada"] = self.spectralconv(
                x_coeff[1]["ada"].clone(),
                self.weights_ada1,
                self.weights_ada2,
                self.weights_ada3,
                self.weights_ada4,
            )
            x_coeff[1]["add"] = self.spectralconv(
                x_coeff[1]["add"].clone(),
                self.weights_add1,
                self.weights_add2,
                self.weights_add3,
                self.weights_add4,
            )
            x_coeff[1]["daa"] = self.spectralconv(
                x_coeff[1]["daa"].clone(),
                self.weights_daa1,
                self.weights_daa2,
                self.weights_daa3,
                self.weights_daa4,
            )
            x_coeff[1]["dad"] = self.spectralconv(
                x_coeff[1]["dad"].clone(),
                self.weights_dad1,
                self.weights_dad2,
                self.weights_dad3,
                self.weights_dad4,
            )
            x_coeff[1]["dda"] = self.spectralconv(
                x_coeff[1]["dda"].clone(),
                self.weights_dda1,
                self.weights_dda2,
                self.weights_dda3,
                self.weights_dda4,
            )
            x_coeff[1]["ddd"] = self.spectralconv(
                x_coeff[1]["ddd"].clone(),
                self.weights_ddd1,
                self.weights_ddd2,
                self.weights_ddd3,
                self.weights_ddd4,
            )

        for idx in range(2, len(x_coeff)):
            x_coeff[idx] = {
                key: torch.zeros(
                    bsz,
                    self.out_channels,
                    value.shape[-3],
                    value.shape[-2],
                    value.shape[-1],
                    dtype=value.dtype,
                    device=x.device,
                )
                for key, value in x_coeff[idx].items()
            }

        rec_coeff = [x_coeff[0].reshape(bsz * self.out_channels, *x_coeff[0].shape[-3:])]
        for level_coeff in x_coeff[1:]:
            rec_coeff.append(
                {
                    key: value.reshape(bsz * self.out_channels, *value.shape[-3:])
                    for key, value in level_coeff.items()
                }
            )

        out = waverec3(rec_coeff, pywt.Wavelet(self.wavelet))
        out = out.reshape(bsz, self.out_channels, *out.shape[-3:])
        return out[..., :in_d, :in_h, :in_w]
