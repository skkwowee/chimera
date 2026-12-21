"""Who is at risk in the first 5s after a plant?
Add strictly earlier own actions and opponent activity. Distance is a
salience proxy, not sound propagation. Reassign exposures among today's
surviving teammates while preserving source actions and positions.
"""

import numpy as np
import pandas as pd
from fusepush16 import events
from fuserisk16 import inputs, labels, sets
from gapdouble16 import setup
from gapfresh16 import rotate
from history16 import OUT, development, load_forecasts
from recoverrace16 import binary


def features(d, r, t, live, full):
    ev = events(d)
    tick, count, stream = map(np.asarray, zip(*(ev[i] for i in r)))
    np.testing.assert_array_equal(t, tick)
    with np.load(OUT / "fusefield-local.npz") as z:
        x = z["x"][:, -1]
    dist = np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3)
    side = np.arange(10) // 5
    foes = live[:, None, :] & (side[:, None] != side)
    peer = rotate(live)
    i = np.arange(len(r))[:, None]

    def join(*args):
        return np.concatenate((full, *args), axis=2)

    def links(stats):
        return np.exp(-dist / 900) * foes @ stats

    now = np.log1p(count[:, 1])
    old = np.log1p(count[:, 0])
    pool = foes @ now
    focus = links(now)
    return dict(
        base=full,
        own=join(now),
        fire=join(now[:, :, :1]),
        hurt=join(now[:, :, 2:]),
        steps=join(now[:, :, 1:2]),
        pooled=join(now, pool),
        near=join(now, pool, focus),
        lag=join(now, pool, links(old)),
        wrong=join(now, pool, focus[i, peer]),
        old=join(old),
        other=join(now[i, peer]),
    ), stream


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    r, t, live, models, _ = inputs()
    first = labels(r, t)
    variants, stream = features(d, r, t, live, models["full"])
    rows = []
    for split in ("maps", "teams", "extra"):
        use = (r >= n) == (split == "extra")
        idx = r[use]
        diff = setup(d, idx)
        saved = {}
        for sec in (2, 5):
            y = (first > 0) & (first <= 64 * sec)
            pred = {k: np.zeros(live.shape) for k in variants}
            for a, b in sets(d, n, r, split):
                for k, z in variants.items():
                    pred[k][b] = np.where(
                        live[b],
                        binary(
                            z.reshape(-1, z.shape[2]), y.ravel(), (live & a[:, None]).ravel(), np.repeat(b, 10)
                        ).reshape(-1, 10),
                        0,
                    )
            with np.load(OUT / f"fuserisk-{split}-local.npz") as z:
                np.testing.assert_allclose(z[f"full_{sec}"], pred["base"][use])
            p = {k: v[use] for k, v in pred.items()}
            saved.update({f"{k}_{sec}": v for k, v in p.items()})
            loss = {k: ((v - y[use]) ** 2).sum(1) for k, v in p.items()}
            for k, v in p.items():
                row = dict(
                    split=split,
                    seconds=sec,
                    model=k,
                    n=len(idx),
                    stream=stream[use].sum(),
                    players=live[use].sum(),
                    deaths=y[use].sum(),
                    expected=v.sum(),
                    brier=loss[k].mean(),
                )
                for ref in ("base", "own", "other", "old", "pooled", "wrong", "lag"):
                    row.update({ref + "_" + key: val for key, val in diff(loss[ref] - loss[k]).items()})
                rows.append(row)
        np.savez_compressed(OUT / f"fusecue-{split}-local.npz", r=idx, tick=t[use], **saved)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "fusecue.csv", index=False)
    print(
        out.query("model in ('own','near')")[
            [
                "split",
                "seconds",
                "model",
                "n",
                "stream",
                "brier",
                "base_gain",
                "base_low",
                "base_high",
                "other_gain",
                "wrong_gain",
                "wrong_low",
                "wrong_high",
            ]
        ]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
