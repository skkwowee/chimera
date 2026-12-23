"""Test matched retraining objectives against the original and fixed rescaling."""

from crocoiteeuclaseopalinenet16 import MODES
from crocoiteeuclaseopalinescore16 import evaluate

if __name__ == "__main__":
    evaluate(("base", "up", *MODES), "fit", ("base", "up", "solo"))
