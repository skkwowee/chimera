"""Matched width cue comparisons with new initializations."""

from crocoiteeuclaseavignonnet16 import BASE, JOINT, SINGLE, train

if __name__ == "__main__":
    train(
        "seed",
        [
            ("cue", BASE + " signal", JOINT),
            ("swap", BASE + " swap", JOINT),
            ("none", BASE + " -signal", JOINT),
            ("single", BASE + " signal", SINGLE),
        ],
        (29, 190, 464),
        (60, 100),
    )
