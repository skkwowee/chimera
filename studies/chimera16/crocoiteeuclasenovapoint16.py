"""Compare crosshair distance to the matched exposure and coverage models."""

from crocoiteeuclasenovanet16 import PRECISION
from crocoiteeuclasenovascore16 import evaluate

if __name__ == "__main__":
    evaluate(("base", "full", *PRECISION), "point")
