"""Constant per-fold weights. Replicate the old strict and map regimes
on every partition, testing whether partition size drives cancellation."""

from crocoiteeuclasebalancenet16 import ROOT, experiment

FILE = ROOT / "crocoiteeuclasebalancefixed-local.npz"
MODES = dict(
    strict=(10 / 83, 0, 0),
    medium=(0.25, 0, 0),
    high=(0.5, 0, 0),
    maps=(1.25, 0, 0),
    split=(0.25, 0.0625, 0),
    separate=(0.25, 0, 0.125),
)
if __name__ == "__main__":
    experiment(MODES, FILE)
