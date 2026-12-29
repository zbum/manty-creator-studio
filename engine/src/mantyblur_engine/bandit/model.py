# Adapted from ZFTurbo/Music-Source-Separation-Training@7782c26 models/bandit/core/model/
# {_spectral.py, bsrnn/wrapper.py} (originally karnwatcharasupat/bandit, Apache-2.0; see
# LICENSE-APACHE, LICENSE-MIT). Modified by MantyBlur: torchaudio's Spectrogram/InverseSpectrogram
# are replaced by torch.stft/istft with the same "window" normalisation, the Lightning wrapper is
# dropped, and only MultiMaskMultiSourceBandSplitRNNSimple with the "musical" band split is kept.
from __future__ import annotations

import torch
from torch import nn

from .core import MultiSourceMultiMaskBandSplitCoreRNN
from .utils import MusicalBandsplitSpecification

# config_dnr_bandit_bsrnn_multi_mus64.yaml (release v.1.0.3), "model" section
DNR_CONFIG = dict(
    in_channel=1, stems=["speech", "music", "effects"], band_specs="musical", n_bands=64, fs=44100,
    require_no_overlap=False, require_no_gap=True, normalize_channel_independently=False,
    treat_channel_as_feature=True, n_sqm_modules=8, emb_dim=128, rnn_dim=256, bidirectional=True,
    rnn_type="GRU", mlp_dim=512, hidden_activation="Tanh", hidden_activation_kwargs=None, complex_mask=True,
    n_fft=2048, win_length=2048, hop_length=512,
)
DNR_SAMPLE_RATE = 44100
DNR_CHUNK = 264600  # 6 s, the training chunk length


class _Stft(nn.Module):
    """torchaudio.transforms.Spectrogram(power=None, normalized=True, center=True, pad_mode="constant")."""

    def __init__(self, n_fft: int, win_length: int, hop_length: int):
        super().__init__()
        self.n_fft, self.win_length, self.hop_length = n_fft, win_length, hop_length
        self.register_buffer("window", torch.hann_window(win_length))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        x = x.reshape(-1, shape[-1])
        s = torch.stft(x, self.n_fft, self.hop_length, self.win_length, self.window, center=True,
                       pad_mode="constant", normalized=False, onesided=True, return_complex=True)
        s = s / self.window.pow(2.0).sum().sqrt()
        return s.reshape(shape[:-1] + s.shape[-2:])


class _Istft(nn.Module):
    """torchaudio.transforms.InverseSpectrogram(normalized=True, center=True)."""

    def __init__(self, n_fft: int, win_length: int, hop_length: int):
        super().__init__()
        self.n_fft, self.win_length, self.hop_length = n_fft, win_length, hop_length
        self.register_buffer("window", torch.hann_window(win_length))

    def forward(self, s: torch.Tensor, length: int) -> torch.Tensor:
        s = s * self.window.pow(2.0).sum().sqrt()
        shape = s.shape
        s = s.reshape(-1, shape[-2], shape[-1])
        x = torch.istft(s, self.n_fft, self.hop_length, self.win_length, self.window, center=True,
                        normalized=False, onesided=True, length=length, return_complex=False)
        return x.reshape(shape[:-2] + x.shape[-1:])


class BanditDnR(nn.Module):
    """Speech / music / effects separator. forward: (batch, channels, samples) at 44.1 kHz ->
    (batch, 3, channels, samples), stems in ``stems`` order."""

    def __init__(self, stems, band_specs, fs, n_fft, win_length, hop_length, n_bands, **core):
        super().__init__()
        assert band_specs == "musical"
        self.stems = list(stems)
        spec = MusicalBandsplitSpecification(nfft=n_fft, fs=fs, n_bands=n_bands)
        self.stft = _Stft(n_fft, win_length, hop_length)
        self.istft = _Istft(n_fft, win_length, hop_length)
        self.bsrnn = MultiSourceMultiMaskBandSplitCoreRNN(
            stems=stems, band_specs=spec.get_band_specs(), overlapping_band=True,
            freq_weights=spec.get_freq_weights(), n_freq=n_fft // 2 + 1, **core)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            X = self.stft(x)
        out = self.bsrnn(X)["spectrogram"]
        return torch.stack([self.istft(out[s], x.shape[-1]) for s in self.stems], dim=1)


def load_dnr(checkpoint, device: torch.device | str = "cpu") -> BanditDnR:
    model = BanditDnR(**DNR_CONFIG)
    sd = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if "state_dict" in sd:
        sd = sd["state_dict"]
    model.load_state_dict(sd)  # strict: a different checkpoint must not load silently
    return model.float().eval().to(device)
