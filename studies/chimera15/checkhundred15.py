"""Compare specialists through one fixed five-outcome score."""

import sys

import numpy as np
import pandas as pd
from candidate15 import construct
from hundred15 import ARCH, TASKS, VIEWS
from sixscene15 import update
from swing15 import DEST, load_forecasts, weights


def blend(b, q, key):
    p = b.copy()
    c = b[:, :3].sum(1)
    s = b[:, 0] + b[:, 2]
    if key == "endpoint":
        p = q
    elif key == "terminal":
        p[:, :3] *= (q[:, 0] / c)[:, None]
        p[:, 3:] *= (q[:, 1] / b[:, 3:].sum(1))[:, None]
    elif key == "winner":
        p[:, 3:] = q * b[:, 3:].sum(1, keepdims=True)
    elif key == "direction":
        p[:, [0, 2]] = q * s[:, None]
    elif key == "change":
        p[:, [0, 2]] *= (c * q[:, 1] / s)[:, None]
        p[:, 1] = c * q[:, 0]
    else:
        raise ValueError(key)
    np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
    assert (p >= 0).all()
    return 0.75 * b + 0.25 * p


def main(first):
    from features14 import development

    d, y, m = load_forecasts()
    _, h, _, lab = development()
    np.testing.assert_array_equal(y, lab[: len(y)])
    b = update(construct(m["candidate"])["both"], np.load(DEST / "refitfine-partial.npy")[:, :, [0, 2]].sum(2))
    truth = np.eye(5)[y]

    def loss(p):
        return ((p - truth) ** 2).sum(1)

    ref = loss(b)
    rows = []
    boot = np.random.default_rng(1515).multinomial(16, np.ones(16) / 16, size=10000)
    for group, mask in [("all", np.ones(len(d), bool)), ("ten", (h[: len(y), -1, :, 5] > 0).all(1))]:
        w = weights(d[mask])
        groupby = pd.get_dummies(d.series[mask], dtype=float).to_numpy()
        assert groupby.shape[1] == 16
        for task in TASKS:
            forecasts = {}
            for view in VIEWS:
                for arch in ARCH:
                    seeds = [31015] if first else [31015, 41015]
                    ps = [np.load(DEST / f"hundred-{seed}-{view}-{arch}-{task}.npy").astype(float) for seed in seeds]
                    forecasts[view, arch] = np.stack([blend(b, q, task) for q in ps])
            forecasts["mean", "both"] = np.mean(list(forecasts.values()), 0)
            for (view, arch), a in forecasts.items():
                new = loss(a.mean(0))[mask]
                by = (w * (ref[mask] - new)) @ groupby
                lo, hi = np.quantile(boot @ by, [0.025, 0.975])
                seedgain = [w @ (ref[mask] - loss(p)[mask]) for p in a]
                matched = loss(forecasts.get(("base", arch), a).mean(0))[mask]
                rows.append(
                    dict(
                        group=group,
                        task=task,
                        view=view,
                        arch=arch,
                        baseline=w @ ref[mask],
                        brier=w @ new,
                        gain=by.sum(),
                        lower=lo,
                        upper=hi,
                        improved=(by > 0).sum(),
                        first=seedgain[0],
                        second=seedgain[-1],
                        vs_base=w @ (matched - new),
                    )
                )
    df = pd.DataFrame(rows)
    print(df.query("group=='all'").nlargest(6, "gain").round(6).to_string(index=False))
    print(df.query("view=='mean'").round(6).to_string(index=False))
    if not first:
        df.to_csv(DEST / "hundred.csv", index=False)


if __name__ == "__main__":
    main("--first" in sys.argv)
