"""Same initial boards with a four-second preplant horizon."""

from crocoiteforknet16 import ROOT, train

FILE = ROOT / "crocoiteforklong-path-local.npz"
if __name__ == "__main__":
    train(256, FILE)
