"""Matched alternative histories versus zero shot flags."""

from crocoiteeuclasefirecontext16 import FILE, MODES
from crocoiteeuclasefirescore16 import evaluate

if __name__ == "__main__":
    evaluate("compare", FILE, MODES, "noshot")
