"""Rhodonite. Refit Cobaltite CT-only forecasts after correcting screen indexing.

Same preplant clocks, inputs, folds, architecture and seeds. Correct
the second viewing side's ray reduction. Rerun the main paired step
and gun test, timing and listener controls and the sight ablation.
This replaces the prior CT-friendly sight and step comparisons. Keep
the earlier files as a record of those runs. Development only.
"""

from cobaltiteear16 import Team, design, run

if __name__ == "__main__":
    run(
        "ear",
        Team,
        design,
        ("listen", "gun"),
        ("mute", "noeye", "wrong", "stale", "step", "direct"),
        name="rhodoniteeye",
    )
