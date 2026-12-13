"""NumPy-only offline candidate. Input conventions follow Chimera 09."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "chimera09"))
from challenger import compare


def predict(history, side, seconds, map_name):
    """Use linear probabilities only at 10 and 12 seconds after freeze end."""
    neural, blend = compare(history, side, seconds, map_name)
    return np.where(np.isin(seconds, [10, 12]), 2 * blend - neural, neural)
