"""Isolate individual event proxies without feature products."""

from crocoitekyanitereact16 import ROOT, main

FILE = ROOT / "crocoitekyaniteclean-local.npz"
if __name__ == "__main__":
    main(True, FILE)
