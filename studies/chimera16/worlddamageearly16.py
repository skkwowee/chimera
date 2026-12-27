"""At the kill, anticipate interventions 0.5 to 1.25 seconds away. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worldbroad16 import compare
from worlddamagecall16 import OUT, monitor, run, sequence, timing


def main():
    bins = []
    calls = []
    scores = []

    def study(rows, split, meta, g, use, *args, **kwargs):
        pred = {}

        def collect(tag, split, key, meta, g, use, tick, risk, truth, lead):
            if key != "pooled":
                return
            pred[tag] = (risk, truth, lead, tick)

        for tag, delay in [("all", 0), ("early", 0.25)]:
            sequence(
                [],
                split,
                meta,
                g,
                use,
                *args,
                **kwargs,
                audit=[],
                extension=partial(timing, counts=[]),
                monitor=partial(collect, tag),
                min_lead=delay,
            )
        ref, original, lead, tick = pred["all"]
        targeted, truth, check, clock = pred["early"]
        np.testing.assert_array_equal(lead, check)
        np.testing.assert_array_equal(clock, tick)
        np.testing.assert_array_equal(truth, original * (lead[:, None] >= 0.25))
        actual = truth[:, [1, 3]].sum(1)
        full = original[:, [1, 3]].sum(1)
        losses = {}

        def assess(name, risk, event):
            start = len(bins)
            k = len(calls)
            monitor(split, "pooled", meta, g, use, tick, risk, event, lead + 0.25, bins, calls)
            for record in bins[start:] + calls[k:]:
                record["model"] = name

        assess("full", ref, original)
        for name, risk in [("untimed", ref), ("targeted", targeted)]:
            assess(name, risk, truth)
            # Broad probability is an unadjusted comparator for the late event.
            errors = risk[:, [1, 3]] - truth[:, [1, 3]]
            losses[name] = np.c_[errors.sum(1) ** 2, (errors**2).sum(1) + errors.sum(1) ** 2]
        compare(scores, meta, g, use, 16, "lead", split, losses, [("targeted", "untimed")], ["intervention", "role"])
        print(split, use.sum(), full[use].sum(), actual[use].sum(), flush=True)

    run(study, "worlddamageearly16", sequence=True, at_kill=True)
    for key, data in [("calls", calls), ("bins", bins), ("lead", scores)]:
        pd.DataFrame(data).to_csv(OUT / f"worlddamageearly16_{key}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
