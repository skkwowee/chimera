"""Orchid. Repeat the cue removal check on the reciprocal model.
Strict development only, exploratory after seeing the effect on Flow.
Compare full and muted forecasts with the same extra supervision.
"""

import pandas as pd
from orchidnet16 import OUT, load, make, run, targets
from orchidpair16 import Paired, paired
from orchidpair16 import path as original
from orchidscore16 import compare, development, rate, read


def muted(z, key):
    assert key == "coupled"
    return make(z, "quiet")


def path(s, key):
    return OUT / f"orchidmute-{s}-{key}-local.npz"


def main():
    run((), ("coupled",), path, Paired, build=muted, make_task=paired)
    z, _ = load()
    t = targets(z)
    rows = []
    pool = {}
    for name, loc in (("muted", path), ("coupled", original)):
        i, q, w = read(z, "strict", "coupled", loc)
        pool[name] = rate(z, t, i, q, w)
    compare(development()[0], z, t, i, "strict", pool, [("muted", "coupled")], rows)
    pd.DataFrame(rows).to_csv(OUT / "orchidmute.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
