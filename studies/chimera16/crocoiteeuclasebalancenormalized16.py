"""Compare local graph controls with a fixed per-fold coefficient."""

from crocoiteeuclasebalancecontrol16 import FILE
from crocoiteeuclasebalancefixed16 import FILE as FIX
from crocoiteeuclasebalancegraph16 import MODES, evaluate

if __name__ == "__main__":
    evaluate(FILE, [k for k in MODES if k != "close"], "normalized", FIX)
