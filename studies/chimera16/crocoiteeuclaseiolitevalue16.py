"""Evaluate current candidate alternatives using refreshed input masks."""

from crocoiteeuclaseiolitescore16 import evaluate
from crocoiteeuclaseioliteupdate16 import FILE, FRESH, MODES

if __name__ == "__main__":
    evaluate(FILE, MODES, "react", "value", FRESH)
