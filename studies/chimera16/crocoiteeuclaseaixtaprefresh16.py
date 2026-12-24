"""One extra pre-activation update at fixed deadlines, including missed and late calls."""

import numpy as np
import pandas as pd
from crocoiteeuclaseaixtapentry16 import OUT, compare, folds, grid, main
from crocoiteeuclaseaixtaporient16 import angle


def run(b, d, source, o, models):
    r = o["r"]
    j = np.arange(len(r))
    u = o["j"]
    x = o["x"]
    active = o["active"][:, 32:]
    start = active[:, 1:65].any(1)
    delay = 1 + active[:, 1:65].argmax(1)
    trace = active[j[:, None], delay[:, None] + np.arange(64)]
    short = start & ~trace.all(1)
    stop = delay + (~trace).argmax(1)

    def attack(t):
        step = np.linalg.norm(x[:, t, :5, 2:5] - x[:, t - 16, :5, 2:5], axis=2)
        return (step * (x[:, t, :5, 0] > 0)).max(1) / 64

    base = np.c_[models["current"], attack(32)]
    rows = []
    flags = []
    for lag in [0, 2, 4, 6, 8, 16]:
        t = 32 + lag
        a = x[j, t, u]
        nearby = x[:, 33 : t + 1, 5:]
        tapped = ((nearby[:, :, :, 0] > 0) & (nearby[:, :, :, 1] > 0)).any((1, 2))
        eligible = o["valid"][:, t] & ~tapped & (a[:, 0] > 0) & (x[:, t, :5, 0] > 0).any(1)
        assert (delay[eligible & start] > lag).all()
        vec = o["bomb"] - a[:, 2:5]
        dist = np.linalg.norm(vec, axis=1)
        vec[:, 2] -= 64 - 18 * a[:, 7]
        aim = angle(a, vec / np.linalg.norm(vec, axis=1).clip(1)[:, None])
        prior = np.linalg.norm(o["bomb"] - x[j, t - 8, u, 2:5], axis=1)
        motion = np.c_[dist / 100, (prior - dist) / 32, aim / 90, a[:, 7]]
        if lag == 0:
            onset = np.c_[motion, attack(32)]
            continue
        updates = dict(
            repeated=np.c_[base, onset], clock=base, actor=np.c_[base, motion], both=np.c_[base, motion, attack(t)]
        )
        print(lag, eligible.sum(), short[eligible].sum(), flush=True)
        for k, tr, te in folds(b, source):
            assert not tr[te, j].any()

            def fit(z, mask, tr=tr, te=te):
                pen = np.full((len(tr), z.shape[1] + 1), 15.0)
                pen[:, :10] = 5
                w = tr * mask / np.bincount(r)[r]
                return grid(z, short * 0.998 + 0.001, w, pen)[te, j]

            first = fit(base, r >= 0)
            scores = dict(first=first)
            for name, z in updates.items():
                scores[name] = np.where(eligible, fit(z, eligible), first)
            loss = {name: ((p - short) ** 2)[:, None] for name, p in scores.items()}
            compare(
                rows,
                d,
                r,
                eligible,
                lag,
                "eligible",
                k[:-1],
                loss,
                [("both", "repeated"), ("clock", "first"), ("actor", "clock"), ("both", "actor"), ("both", "first")],
                ["short"],
            )
            for name, p in scores.items():
                for policy in ["add", "wait"]:
                    if name == "first" and policy == "wait":
                        continue
                    initial = (first >= 0.5) if policy == "add" else np.zeros(len(r), bool)
                    extra = (p >= 0.5) & eligible & ~initial if name != "first" else np.zeros(len(r), bool)
                    flag = initial | extra
                    lead = stop - lag * extra
                    hit = flag & short
                    timely = hit & (lead >= 16)
                    if flag.any():
                        flags.append(
                            [
                                lag,
                                k[:-1],
                                name,
                                policy,
                                len(r),
                                short.sum(),
                                flag.sum(),
                                timely.sum(),
                                (hit & ~timely).sum(),
                                (flag & ~short).sum(),
                                np.median(lead[hit]) if hit.any() else np.nan,
                                np.where(extra, p, first)[flag].mean(),
                                short[flag].mean(),
                            ]
                        )
    cols = "lag split model policy n positives flags timely late false median_ticks predicted observed"
    pd.DataFrame(flags, columns=cols.split()).to_csv(
        OUT / "crocoiteeuclaseaixtaprefreshflags.csv", index=False, float_format="%.8f"
    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseaixtaprefresh.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(run)
