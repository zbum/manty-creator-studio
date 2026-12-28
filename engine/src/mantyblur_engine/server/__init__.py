"""JSON-lines stdio server used by the macOS app."""

import os

# SAM2 draws a tqdm bar per frame; the server reports progress through the protocol instead.
# tqdm reads TQDM_* overrides when it is first imported, so this must run before any import.
os.environ.setdefault("TQDM_DISABLE", "1")
