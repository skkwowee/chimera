"""Compare prospective trade forecasts."""

from crocoiteeuclasenacrebend16 import FILE, MODES
from crocoiteeuclasenacrescore16 import evaluate

if __name__ == "__main__":
    evaluate(FILE, MODES, ["platt", "fixed", "gate"], "curve")
