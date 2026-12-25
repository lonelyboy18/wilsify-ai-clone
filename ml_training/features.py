"""The feature code lives with the production engine, so training and inference can never drift apart."""
import os
import sys

_BACKEND = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "backend")
if _BACKEND not in sys.path:
    sys.path.insert(0, _BACKEND)

from services.wavo.features import *  # noqa: E402,F401,F403
from services.wavo.features import BPO, FPS, HOP, MARGIN, N_BINS, N_STORE, SR  # noqa: E402,F401
