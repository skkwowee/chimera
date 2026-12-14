"""Apply training-only scaling to the shared team scorer with matched seeds."""

from functools import partial

from difference15 import Difference
from normalize15 import MODES, check, prepare
from sides15 import main

if __name__ == "__main__":
    check()
    main(
        [(17, m) for m in MODES],
        prefix="scaled",
        factories={m: partial(Difference, mode="teams") for m in MODES},
        prepare=prepare,
    )
