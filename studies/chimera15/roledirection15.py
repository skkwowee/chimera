"""Retrain the selected direction component without each interaction feature group."""

from functools import partial

from difference15 import Difference
from normalize15 import prepare
from rate15 import SEEDS
from roles15 import DROP, mask
from sides15 import main


def inputs_for_fold(inputs, tr, kind):
    return prepare(mask(inputs, kind), tr, "all")


if __name__ == "__main__":
    main(
        [(17, k) for k in DROP],
        prefix="role",
        seeds=SEEDS,
        checkpoints=(8,),
        factories={k: partial(Difference, mode="teams") for k in DROP},
        prepare=inputs_for_fold,
        tasks=("direction",),
    )
