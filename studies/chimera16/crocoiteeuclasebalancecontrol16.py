"""Fit independent local differentials alongside global health change."""

import numpy as np
from crocoiteeuclasebalancedata16 import FILE as DATA
from crocoiteeuclasebalancenet16 import ROOT, experiment

FILE = ROOT / "crocoiteeuclasebalancecontrol-local.npz"
if __name__ == "__main__":
    with np.load(DATA) as b:
        graphs = {k: b[k] for k in ("project", "wrong", "now", "line")}
        graphs["single"] = np.broadcast_to(np.eye(10), graphs["now"].shape).copy()
    experiment({k: {"graph": v} for k, v in graphs.items()}, FILE)
