# Vendored from ZFTurbo/Music-Source-Separation-Training@7782c26 models/bandit/core/model/bsrnn/
# {__init__,core}.py (originally karnwatcharasupat/bandit, Apache-2.0; see LICENSE-APACHE, LICENSE-MIT).
# Modified by MantyBlur: only the multi-source multi-mask RNN core is kept (the DnR checkpoint's
# architecture); the unused transformer/conv/patching cores and the multiply-add mask are removed.
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
from torch import nn

from .bandsplit import BandSplitModule
from .maskestim import MaskEstimationModule, OverlappingMaskEstimationModule
from .tfmodel import SeqBandModellingModule


class MultiSourceMultiMaskBandSplitCoreRNN(nn.Module):
    def __init__(
            self,
            in_channel: int,
            stems: List[str],
            band_specs: List[Tuple[float, float]],
            require_no_overlap: bool = False,
            require_no_gap: bool = True,
            normalize_channel_independently: bool = False,
            treat_channel_as_feature: bool = True,
            n_sqm_modules: int = 12,
            emb_dim: int = 128,
            rnn_dim: int = 256,
            bidirectional: bool = True,
            rnn_type: str = "LSTM",
            mlp_dim: int = 512,
            cond_dim: int = 0,
            hidden_activation: str = "Tanh",
            hidden_activation_kwargs: Optional[Dict] = None,
            complex_mask: bool = True,
            overlapping_band: bool = False,
            freq_weights: Optional[List[torch.Tensor]] = None,
            n_freq: Optional[int] = None,
            use_freq_weights: bool = True,
    ) -> None:
        super().__init__()
        self.band_split = BandSplitModule(
            in_channel=in_channel,
            band_specs=band_specs,
            require_no_overlap=require_no_overlap,
            require_no_gap=require_no_gap,
            normalize_channel_independently=normalize_channel_independently,
            treat_channel_as_feature=treat_channel_as_feature,
            emb_dim=emb_dim,
        )
        self.tf_model = SeqBandModellingModule(
            n_modules=n_sqm_modules,
            emb_dim=emb_dim,
            rnn_dim=rnn_dim,
            bidirectional=bidirectional,
            rnn_type=rnn_type,
        )
        if hidden_activation_kwargs is None:
            hidden_activation_kwargs = {}
        if overlapping_band:
            assert freq_weights is not None and n_freq is not None
            self.mask_estim = nn.ModuleDict({
                stem: OverlappingMaskEstimationModule(
                    band_specs=band_specs,
                    freq_weights=freq_weights,
                    n_freq=n_freq,
                    emb_dim=emb_dim,
                    mlp_dim=mlp_dim,
                    in_channel=in_channel,
                    hidden_activation=hidden_activation,
                    hidden_activation_kwargs=hidden_activation_kwargs,
                    complex_mask=complex_mask,
                    use_freq_weights=use_freq_weights,
                )
                for stem in stems
            })
        else:
            self.mask_estim = nn.ModuleDict({
                stem: MaskEstimationModule(
                    band_specs=band_specs,
                    emb_dim=emb_dim,
                    mlp_dim=mlp_dim,
                    cond_dim=cond_dim,
                    in_channel=in_channel,
                    hidden_activation=hidden_activation,
                    hidden_activation_kwargs=hidden_activation_kwargs,
                    complex_mask=complex_mask,
                )
                for stem in stems
            })

    def forward(self, x, cond=None):
        # x = complex spectrogram (batch, in_chan, n_freq, n_time)
        batch, in_chan, n_freq, n_time = x.shape
        x = torch.reshape(x, (-1, 1, n_freq, n_time))
        z = self.band_split(x)  # (batch, emb_dim, n_band, n_time)
        q = self.tf_model(z)  # (batch, emb_dim, n_band, n_time)
        out = {}
        for stem, mem in self.mask_estim.items():
            m = mem(q, cond=cond)
            s = torch.reshape(x * m, (batch, in_chan, n_freq, n_time))
            out[stem] = s
        return {"spectrogram": out}
