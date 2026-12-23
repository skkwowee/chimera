"""Score full link, competing cue and motion controls."""

import crocoiteeuclasepearlsupport16 as sense
from crocoiteeuclaseopalscore16 import evaluate

if __name__ == "__main__":
    evaluate(sense, ["ally", "pad", "blank"], "assist", "crocoiteeuclasepearl")
