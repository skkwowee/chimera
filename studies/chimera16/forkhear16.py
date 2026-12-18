"""Defensive navigation after blocked enemy step onsets before cutoff.

A cue falls 64–95 ticks before cutoff so the final second follows the cue.
The prior second straddles onset and is only a timing control. Cues use
static obstruction and recorded radius, not actual sound reception.
"""

import numpy as np
import pandas as pd
from forkmix16 import OUT, development, fit, folds, inputs, interval, load_forecasts, score, weights
from social16 import peer_index


def design(h, ix, base):
    live = h[ix, -1, :, 5] > 0
    ct = live[:, 5:]
    perm = peer_index(live)[:, 5:] - 5
    core = np.load(OUT / "pulsefeatures-local.npz")["core"][ix, 25:, :6].reshape(-1, 5, 5, 6)
    lag = core[..., 4] * 128
    cue = (core[..., 2] > 0) & (lag >= 64) & (lag < 96)
    assert not (cue & ~ct[:, :, None]).any()
    view = np.load(OUT / "pastview-local.npz")["possible"][ix, -5:, 5:, :5]
    hidden = cue & ~view.any(1)
    c = np.load(OUT / "inventory-local.npy", mmap_mode="r")[ix, -1, :5, 0].argmax(1)
    dist = np.load(OUT / "forkpath-local.npz")["dist"][ix, ..., 0]
    r = np.arange(len(ix))
    order = dist[r, :, -1, c].argsort(1)
    z = dist[r[:, None], order]
    path = z[:, :, :, 5:]
    prior = (path[:, :, 0] - path[:, :, 1]).clip(-250, 250) / 250 * ct[:, None]
    after = (path[:, :, 1] - path[:, :, 2]).clip(-250, 250) / 250 * ct[:, None]
    # Route to the prior objective region nearest the emitter at minus one second.
    chosen = z[:, :, 1, :5].argmin(1)
    near = np.exp(-path[:, :, 1] / 700)

    def links(mask):
        return np.stack([(mask & (chosen[:, None] == k)).any(2) for k in (0, 1)], 1)

    a = links(cue)
    b = links(hidden)

    def block(m):
        return np.c_[(a * m).sum(2), (b * m).sum(2)]

    control = np.c_[base, prior.sum(2), after.sum(2), a.sum(2), b.sum(2), block(near)]
    swapped = np.take_along_axis(after, perm[:, None], axis=2)
    fields = dict(
        control=control,
        before=np.c_[control, block(prior)],
        after=np.c_[control, block(after)],
        swap=np.c_[control, block(swapped)],
    )
    return fields, a, b, prior, after, swapped


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    ix, x = inputs(d, h)
    test = ix[ix < n]
    fields, a, b, prior, after, swapped = design(h, ix, x["both"])
    rows = []
    for name, m in [("blocked", a), ("hidden", b)]:
        mask = m & (ix < n)[:, None, None]
        print(
            name,
            mask.sum(),
            mask.any((1, 2)).sum(),
            [round(250 * v[mask].mean(), 2) for v in (prior, after, swapped)],
            flush=True,
        )
    for split in ("teams", "maps"):
        data = np.load(OUT / f"forkmix-{split}-local.npz")
        np.testing.assert_array_equal(test, data["ix"])
        base = data["both"]
        raw = {key: np.full(len(test), np.nan) for key in fields}
        for _, _, tr, te in folds(d, split == "maps"):
            train = np.isin(ix, tr)
            val = np.flatnonzero(np.isin(ix, te))
            if not len(val):
                continue
            assert not np.intersect1d(tr, te).size
            for key, z in fields.items():
                raw[key][val] = fit(z, d.win.to_numpy()[ix], train, val)
        pred = {}
        for key, v in raw.items():
            assert np.isfinite(v).all()
            pred[key] = base.copy()
            pred[key][test] = np.clip(base[test] + 0.5 * (v - raw["control"]), 0, 1)
        for scope, mask in [("all", a), ("blocked", a), ("hidden", b)]:
            m = mask & (ix < n)[:, None, None]
            idx = np.arange(n) if scope == "all" else ix[m.any((1, 2))]
            f = dev.iloc[idx]
            w = weights(f)
            y = f.win.to_numpy()
            for key in ("control", "before", "swap"):
                u = (pred[key][idx] - y) ** 2
                v = (pred["after"][idx] - y) ** 2
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        control=key,
                        windows=len(idx),
                        links=m.sum(),
                        prior_units=250 * prior[m].mean(),
                        after_units=250 * after[m].mean(),
                        peer_units=250 * swapped[m].mean(),
                        reference=w @ u,
                        brier=w @ v,
                        ece=score(pred["after"][idx], y, w)["ece"],
                        **interval(f, w, u - v),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "forkhear.csv", index=False)
    print(out.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
