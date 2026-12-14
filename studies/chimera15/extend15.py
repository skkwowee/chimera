"""Fresh-seed replication and later checkpoints for side predictions."""

from functools import partial

from difference15 import Difference
from sequence15 import Change
from sides15 import main

STEPS = (5, 12, 16, 20, 22, 24, 28, 32, 40, 48)
SEEDS = (615, 715, 815, 915, 1015, 1115)

if __name__ == "__main__":
    main(
        [(17, "teams"), (17, "ordinary")],
        prefix="long",
        factories={"teams": partial(Difference, mode="teams"), "ordinary": Change},
        seeds=SEEDS,
        checkpoints=STEPS,
    )
