"""Check early stopping for the round winner with paired fresh seeds."""

from normalize15 import prepare
from sequence15 import Change
from sides15 import main

SEEDS = (1815, 1915, 2015, 2115, 2215, 2315)
STEPS = (1, 2, 3, 4, 5, 6, 8, 10, 12)
RATES = {"all": 0.002, "log": 0.002, "slowall": 0.0005, "slowlog": 0.0005}

if __name__ == "__main__":
    main(
        [(f, kind) for f in [1, 17] for kind in RATES],
        prefix="early",
        factories={k: Change for k in RATES},
        seeds=SEEDS,
        checkpoints=STEPS,
        prepare=lambda inputs, tr, kind: prepare(inputs, tr, kind.removeprefix("slow")),
        rates=RATES,
        tasks=("win",),
    )
