"""Compare prospective trade forecasts."""

from crocoiteeuclasenacrereact16 import FILE, MODES
from crocoiteeuclasenacrescore16 import evaluate

if __name__ == "__main__":
    evaluate(FILE, MODES, ["platt", "constant", "gate"], "follow")
