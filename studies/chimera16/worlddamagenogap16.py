"""Immediate next opposing damage with all features frozen at kill tick. Development only."""

from functools import partial

import pandas as pd
from worlddamageonset16 import OUT, onset, run, sequence


def main():
    audit = []
    offset = 0
    evaluate = partial(onset, audit=audit, separate=True, offset=offset)
    callback = partial(sequence, audit=[], calls=[], gate=evaluate, offset=offset)
    run(callback, "worlddamagenogap16", sequence=True, at_kill=True, offset=offset)
    table = pd.DataFrame(audit)
    assert (table.loc[table.model == "continuation", "fresh_hits"] == 0).all()
    assert (table.loc[table.model == "freshPair", "fresh_hits"] == table.loc[table.model == "freshPair", "hits"]).all()
    table.to_csv(OUT / "worlddamagenogap16_calls.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
