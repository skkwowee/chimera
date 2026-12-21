"""Whose prospective trade matters to the current forecast? Spectator only.

At the original pause, project the unique second gun kill onto the
responding player and the exposed opener. Evaluate first crossings
per round. Estimate the part of the existing 29-branch win forecast
associated with direct trades by assigning their mass to an untraded
opener who survives. This is an accounting contrast, not an intervention.
Also separate mortality within a reply type from the mass assigned to it.
Apply each change to two earlier forecasts and roll the full update
through both sampling policies. All tests are exploratory development.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development
from keelnet16 import SPLITS, I, J
from keelpay16 import path as prices
from keelpay16 import sample
from larchscore16 import full, local, odds
from leanwarn16 import bounds
from order16 import weights
from scipy.special import expit
from tidetail16 import intervals


def results(split, d, z):
    with np.load(local(split)) as f:
        r = f["r"]
        traded = f["raw_respond"]
        j = f["raw_joint_linked"]
        k = f["raw_joint_keel"]
        prior = f["pred_prior"]
        base = f["pred_keel"]
        new = f["pred_linked"]
    with np.load(prices(split)) as f:
        np.testing.assert_array_equal(r, f["r"])
        v = f["full"]
    with np.load(OUT / f"larchearly-{split}-pred-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        clocks = f["clock"]
        review = f["review"]
    np.testing.assert_allclose(traded.sum(1), j[:, :, 4].sum(1), atol=1.0e-6)
    recomposed = k.copy()
    # Assign the new probability for each type of second kill but
    # hold the earlier conditional split of mortality within it.
    for cols in ([0, 1], [2, 3], [4], [5, 6]):
        q = k[:, :, cols]
        mass = j[:, :, cols].sum(2, keepdims=True)
        recomposed[:, :, cols] = mass * q / q.sum(2, keepdims=True).clip(min=1.0e-30)
    np.testing.assert_allclose(recomposed.sum(2), j.sum(2), atol=2.0e-7)
    middle = (full(recomposed) * v).sum(1)

    def arm(q):
        values = v[:, 1:].reshape(q.shape)
        return (q[:, :, 4] * (values[:, :, 4] - values[:, :, 0])).sum(1)

    swing = arm(j)
    revised = np.clip(base + swing - arm(k), 1.0e-7, 1 - 1.0e-7)
    delta = odds(new) - odds(base)
    change = dict(
        reply=odds(middle) - odds(base),
        mortality=odds(new) - odds(middle),
        only_trade=odds(revised) - odds(base),
        all=delta,
        reverse=-delta,
    )
    frame = d.iloc[r]
    y = frame.win.to_numpy()
    rows = []
    for tag, ref, w in [
        ("round", prior, weights(frame)),
        ("review", review, weights(frame)),
        ("clock", clocks, np.ones(len(frame)) / len(frame)),
    ]:
        old = (y - ref) ** 2
        loss = np.column_stack([(y - expit(odds(ref) + val)) ** 2 for val in change.values()])
        ci = intervals(frame, w, old[:, None] - loss)
        for i, key in enumerate(change):
            rows.append(
                dict(
                    split=split,
                    task=tag,
                    model=key,
                    n=len(r),
                    base=w @ old,
                    score=w @ loss[:, i],
                    gain=w @ (old - loss[:, i]),
                    low=ci["series_low"][i],
                    high=ci["series_high"][i],
                    up=ci["series_up"][i],
                )
            )
    ix = np.searchsorted(z["r"], r)
    np.testing.assert_array_equal(z["r"][ix], r)
    b = z["pos"][ix, 2]
    ok = z["reply"][ix] == 2
    target = np.eye(51)[b, :50] * ok[:, None]
    seq = frame.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    series = frame.series.to_numpy()
    tick = z["tick"][ix]
    for label, items in [("responder", I), ("exposed", J), ("pair", np.arange(50))]:
        m = np.eye(items.max() + 1)[items]
        q = traded @ m
        hit = target @ m
        best = q.argmax(1)
        p = q.max(1)
        truth = hit[np.arange(len(hit)), best] > 0
        for threshold in [0.025, 0.05, 0.10, 0.20]:
            ids = np.flatnonzero(p >= threshold)
            pick = ids[np.lexsort((tick[ids], seq[ids]))]
            u = pick[np.unique(seq[pick], return_index=True)[1]]
            if len(u) < 10 or len(np.unique(series[u])) < 3:
                continue
            x = u[truth[u]]
            lead = z["delay"][ix[x]]
            lo, hi = bounds(truth[u], series[u])
            rows.append(
                dict(
                    split=split,
                    task="warning",
                    model=label,
                    n=len(u),
                    eligible=len(np.unique(seq)),
                    threshold=threshold,
                    forecast=p[u].mean(),
                    hits=len(x),
                    false=len(u) - len(x),
                    rate=truth[u].mean(),
                    low=lo,
                    high=hi,
                    first=np.median(lead[:, 0]) / 64 if len(x) else None,
                    second=np.median(lead[:, 2]) / 64 if len(x) else None,
                    one=(lead[:, 0] >= 64).sum(),
                    mean_abs_shift=abs(swing[u]).mean(),
                )
            )
            if split == "strict" and label == "pair" and threshold == 0.05 and len(x):
                for a in [x[p[x].argmax()], x[abs(swing[x]).argmax()]]:
                    i = ix[a]
                    print(
                        frame.iloc[a][["pair", "map", "round", "seconds", "win"]].to_dict(),
                        int(tick[a]),
                        "p",
                        p[a],
                        "swing",
                        swing[a],
                        "value",
                        new[a],
                        [
                            (I[h].item(), J[h].item(), int(z["delay"][i, c]))
                            for c, h in enumerate(z["pos"][i])
                            if c != 1
                        ],
                    )
    return rows


if __name__ == "__main__":
    d = development()[0]
    z = sample(d)[0]
    table = pd.DataFrame([v for split in SPLITS for v in results(split, d, z)])
    table.to_csv(OUT / "larchstake.csv", index=False, float_format="%.10f")
    print(table.query("split=='strict'").to_string(index=False))
