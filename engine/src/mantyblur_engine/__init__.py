"""MantyBlur analysis engine."""

import os

# Must be set before torch initialises MPS: ops missing on MPS run on CPU instead of raising.
# The benchmark records whether any fallback actually happened (see poc.bench).
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
