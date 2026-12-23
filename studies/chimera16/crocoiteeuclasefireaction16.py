"""Matched alternative histories versus zero shot flags."""

from crocoiteeuclasefirescore16 import evaluate
from crocoiteeuclasefireturn16 import FILE, MODES

if __name__ == "__main__":
    evaluate("action", FILE, MODES, "noshot")
