"""Score full link, competing cue and motion controls."""

import crocoiteeuclasequartzsupport16 as sense
from crocoiteeuclaseopalscore16 import evaluate

if __name__ == "__main__":
    evaluate(sense, ["ally", "team", "blank"], "assist", "crocoiteeuclasequartz")
