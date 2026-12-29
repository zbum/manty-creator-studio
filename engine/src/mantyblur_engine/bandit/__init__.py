"""BandIt Plus speech / music / effects separator (inference only).

Vendored from ZFTurbo/Music-Source-Separation-Training (MIT, LICENSE-MIT), itself derived from
karnwatcharasupat/bandit (Apache-2.0, LICENSE-APACHE); each file notes its origin and changes.
Paper: K. N. Watcharasupat et al., "A Generalized Bandsplit Neural Network for Cinematic Audio
Source Separation", IEEE OJSP 2023 (arXiv:2309.02539).
"""

from .model import DNR_CHUNK, DNR_SAMPLE_RATE, BanditDnR, load_dnr

__all__ = ["BanditDnR", "DNR_CHUNK", "DNR_SAMPLE_RATE", "load_dnr"]
