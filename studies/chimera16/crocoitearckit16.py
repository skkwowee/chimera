"""Repeat all-pair aim assessment with the stronger equipment,
availability, recoil and projected line controls. Use two seeds.
"""

from crocoitearcnet16 import ROOT, study

FILE = ROOT / "crocoitearckit-equipped-local.npz"
if __name__ == "__main__":
    study(FILE, True, ("base", "full", "pair", "wrong", "screen"), (761, 762))
