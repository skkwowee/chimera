"""Pressure and site race versus peak-adjusted carrier pressure."""

from crocoiteeuclasegalerace16 import FILE
from crocoiteeuclasegalescore16 import evaluate

if __name__ == "__main__":
    evaluate(FILE, "compare", ("bare", "team", "joint"))
