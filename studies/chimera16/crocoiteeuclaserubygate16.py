"""Score full link, competing cue and motion controls."""

import crocoiteeuclaserubysplit16 as sense
from crocoiteeuclaseopalscore16 import evaluate

if __name__ == "__main__":
    evaluate(sense, ["peak", "blank", "clean"], "gate", "crocoiteeuclaseruby")
