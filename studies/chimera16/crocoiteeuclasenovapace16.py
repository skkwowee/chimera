"""Compare direct readiness to the matched exposure and coverage models."""

from crocoiteeuclasenovanet16 import EXTRA
from crocoiteeuclasenovascore16 import evaluate

if __name__ == "__main__":
    evaluate(("base", "full", *EXTRA), "pace")
