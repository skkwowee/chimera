"""Spectator-only context from two prior-round objective regions.
Near/far order follows current C4 carrier route, not future plant identity.
Site: availability, CT proximity sums and maxima by region, weaker coverage.
Rotation: signed CT progress over 1s and 2s and recent relative change of
site preference toward the carrier-near region. Only current survivors count.
Pressure: T proximity, carrier proximity, then T exposure to sparse defense.
Opposite swaps only the CT coverage in that last interaction.
"""

import numpy as np
from history16 import OUT


def features(d, h):
    data = np.load(OUT / "forkpath-local.npz")
    assert len(d) == len(h) == len(data["source"])
    ix = np.flatnonzero(data["source"] > 0)
    assert (data["source"][ix] < d["round"].to_numpy()[ix]).all()
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[ix, -1, :5, 0]
    carrier = inv.argmax(1)
    row = np.arange(len(ix))
    live = h[ix, -1, :, 5] > 0
    assert (inv.sum(1) == 1).all() and live[row, carrier].all() and not h[ix, -1, 0, 13].any()
    dist = data["dist"][ix, ..., 0]
    order = dist[row, :, -1, carrier].argsort(1)
    paths = dist[row[:, None], order]
    now = paths[:, :, -1]
    assert (now[row, 0, carrier] <= now[row, 1, carrier]).all()
    prox = np.exp(-now / 700) * live[:, None, :]
    ct = prox[:, :, 5:]
    cover = ct.sum(2)
    peak = ct.max(2)
    site = np.c_[np.ones(len(ix)), cover, peak, peak.min(1)]
    prior = paths[:, :, :2, 5:]
    advance = np.clip((prior - now[:, :, None, 5:]) / np.array([500, 250])[None, None, :, None], -1, 1)
    advance *= live[:, None, None, 5:]
    shift = advance[:, 0, 1] - advance[:, 1, 1]
    rotation = np.c_[
        advance[:, :, 1].sum(2), advance[:, :, 0].sum(2), shift.max(1).clip(min=0), (-shift).max(1).clip(min=0)
    ]
    attack = prox[:, :, :5].sum(2)
    common = np.c_[attack, prox[row, :, carrier]]
    pressure = np.c_[common, attack / (1 + cover)]
    opposite = np.c_[common, attack / (1 + cover[:, ::-1])]
    result = {}
    for key, value in dict(site=site, rotation=rotation, pressure=pressure, opposite=opposite).items():
        result[key] = np.zeros((len(d), 6), np.float32)
        result[key][ix] = value
        assert np.isfinite(result[key]).all()
    return result


if __name__ == "__main__":
    from history16 import development, load_forecasts
    from plantcall16 import features as reference

    d, h, _, _ = development()
    x = features(d, h)
    ix, _, z = reference(d, h)
    np.testing.assert_allclose(x["site"][ix, 1:5], z["full"][:, [22, 26, 23, 27]], atol=1e-6)
    np.testing.assert_allclose(x["rotation"][ix, 2:4], z["full"][:, [24, 28]], atol=1e-6)
    np.testing.assert_allclose(x["pressure"][ix, 2:4], z["carrier"][:, 6:8])
    np.testing.assert_array_equal(x["pressure"][:, :4], x["opposite"][:, :4])
    assert all(not v[x["site"][:, 0] == 0].any() for v in x.values())
    print(len(ix), (ix < len(load_forecasts()[0])).sum(), (x["pressure"] != x["opposite"]).any(1).sum())
