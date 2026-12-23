"""Score full link, competing cue and motion controls."""

import crocoiteeuclaserubyalert16 as sense
from crocoiteeuclaseopalscore16 import evaluate

if __name__ == "__main__":
    evaluate(sense, ["peak", "blank", "amplify"], "compare", "crocoiteeuclaseruby")
