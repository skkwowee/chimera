"""Crossfire contrasts against all eight additional candidate fields."""

from crocoiteeuclaseiolitelane16 import FILE, MODES
from crocoiteeuclaseiolitescore16 import evaluate

if __name__ == "__main__":
    evaluate(FILE, MODES, "lane", "ablate")
