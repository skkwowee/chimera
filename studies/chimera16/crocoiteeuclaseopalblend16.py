"""Score hazard reallocations after training with two heads."""

import crocoiteeuclaseopalmix16 as mix
from crocoiteeuclaseopalscore16 import evaluate

if __name__ == "__main__":
    evaluate(mix, ["base", "global"], "blend")
