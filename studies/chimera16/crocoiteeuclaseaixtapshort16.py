"""Forecast a brief defuse from first proximity, including approaches without a start."""

import numpy as np
import pandas as pd
from crocoiteeuclaseaixtapentry16 import OUT, compare, folds, grid, main


def run(b, d, source, o, models):
    r = o["r"]
    j = np.arange(len(r))
    active = o["active"][:, 32:]
    start = active[:, 1:65].any(1)
    delay = 1 + active[:, 1:65].argmax(1)
    trace = active[j[:, None], delay[:, None] + np.arange(64)]
    short = start & ~trace.all(1)
    stop = delay + (~trace).argmax(1)
    assert (stop[short] > delay[short]).all()
    print("n,rounds,started,short", len(r), len(np.unique(r)), start.sum(), short.sum(), flush=True)
    f = o["x"][:, 32]

    def move(a):
        return np.linalg.norm(o["x"][:, a, :5, 2:5] - o["x"][:, a - 16, :5, 2:5], axis=2) * (f[:, :5, 0] > 0) / 64

    state = models["current"]
    designs = dict(state=state, attack=np.c_[state, move(32).max(1)], past=np.c_[state, move(16).max(1)])
    rows = []
    flags = []
    for k, tr, te in folds(b, source):
        assert not tr[te, j].any()
        weights = tr / np.bincount(r)[r]
        loss = {}
        for name, x in designs.items():
            pen = np.full((len(tr), x.shape[1] + 1), 15.0)
            pen[:, :10] = 5

            def fit(y, w, x=x, pen=pen, te=te):
                return grid(x, y * 0.998 + 0.001, w, pen)[te, j]

            begin = fit(start, weights)
            conditional = fit(short, weights * start)
            direct = fit(short, weights)
            for key, p in [(name, direct), (name + "path", begin * conditional)]:
                loss[key] = ((p - short) ** 2)[:, None]
                for cutoff in [0.25, 0.5]:
                    flag = p >= cutoff
                    hit = flag & short
                    if flag.any():
                        flags.append(
                            [
                                k[:-1],
                                key,
                                cutoff,
                                len(r),
                                short.sum(),
                                flag.sum(),
                                hit.sum(),
                                (flag & ~start).sum(),
                                (flag & start & ~short).sum(),
                                (hit & (stop >= 16)).sum(),
                                np.median(stop[hit]) if hit.any() else np.nan,
                                p[flag].mean(),
                                short[flag].mean(),
                            ]
                        )
        tests = [
            ("attack", "state"),
            ("attack", "past"),
            ("attackpath", "attack"),
            ("statepath", "state"),
            ("attackpath", "statepath"),
            ("attackpath", "state"),
        ]
        compare(rows, d, r, r >= 0, 0, "entry", k[:-1], loss, tests, ["short"])
    columns = "split model cutoff n positives flags hits no_start held timely median_stop_ticks predicted observed"
    columns = columns.split()
    pd.DataFrame(flags, columns=columns).to_csv(
        OUT / "crocoiteeuclaseaixtapshortflags.csv", index=False, float_format="%.8f"
    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseaixtapshort.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(run)
