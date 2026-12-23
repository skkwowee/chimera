"""Test matched retraining objectives against the original and fixed rescaling."""

from crocoiteeuclaseopalinelog16 import MODES
from crocoiteeuclaseopalinescore16 import evaluate

if __name__ == "__main__":
    evaluate(("base", "gradient", "up", *MODES), "loss", ("base", "up", "loglive"))
