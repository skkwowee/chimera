"""Test the scaled scoring layers at two learning rates with six fresh seeds."""

from functools import partial

from difference15 import Difference
from normalize15 import prepare
from sequence15 import Change
from sides15 import main

SEEDS = (1215, 1315, 1415, 1515, 1615, 1715)
RATES = {"teams": 0.002, "ordinary": 0.002, "slowteams": 0.0005, "slowordinary": 0.0005}

if __name__ == "__main__":
    main(
        [(17, k) for k in RATES],
        prefix="rate",
        seeds=SEEDS,
        factories={k: partial(Difference, mode="teams") if k.endswith("teams") else Change for k in RATES},
        prepare=lambda inputs, tr, kind: prepare(inputs, tr, "all"),
        rates=RATES,
    )
