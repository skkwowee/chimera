"""Repeat Azurite's calibration after changing inner series partitions."""

from crocoiteazuritecal16 import main as calibrate
from crocoiteazuritenest16 import ROOT
from crocoiteazuritenest16 import main as nest

FILE = ROOT / "crocoitelapisrepeat-fit-local.npz"
INNER = ROOT / "crocoitelapisrepeat-inner-local.npz"
if __name__ == "__main__":
    nest(97, 6, INNER)
    calibrate(97, 6, FILE, INNER)
