"""Actor scores on demos with step coverage and relevant matches."""

import numpy as np
import pandas as pd
from crocoitehambergiteinfo16 import NAMES, OUT, loss, score, units
from crocoitekornerupinenet16 import EVENTS, FILE, development, sample


def masks(a, e):
    q = a["q"]
    valid = a["available"][q]
    row, src, kind, j, time, dist, ang, alt, other, fake, match, strict, view, end = e.T
    close = (dist <= np.where(kind == 0, 1800, 1100)) & (strict > 0)

    def anyevent(sel):
        return np.bincount(row[close & sel].astype(int), minlength=len(q)) > 0

    return dict(
        all=valid,
        matched_shot=valid & anyevent(kind == 0),
        matched_step=valid & anyevent(kind == 1),
        hidden=valid & ~a["told"],
    )


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(EVENTS) as b:
        groups = units(dict(r=z["r"][a["s"]]), a["q"], masks(a, b["events"]))
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            pp = {k[len(key) :]: loss(a["y"], a[k]) for k in a.files if k.startswith(key)}
            for ref, names in (
                ("exact", ["exact", "mute", "shot", "step", "unsigned", "window", "blind", "wide", "no_killer"]),
                ("matched", ["matched", "placebo", "swapshot", "swapstep", "mute"]),
                ("mute", ["mute", "shot", "step", "blind"]),
            ):
                score(rows, d, groups, split, ref, {k: pp[k] for k in names}, NAMES, ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoitekornerupinescore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
