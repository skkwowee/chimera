"""Tourmalinite. Spectator approach to both sites after preplant gun damage.

Use current living T pressure to order two fixed map regions. Apply
that same order to past and future positions. At each injury age we
have exact positions at decision minus 32, minus 16, now and plus 32,
64 and 96 ticks. Targets end on round closure. Holding a site requires
being alive and present at the horizon. Movement here means a change
in route-based access. No later site or trajectory enters the input.
"""

import numpy as np
import pandas as pd
from malachitebank16 import load as old
from refugegrid16 import read
from rhenitebank16 import OUT
from rhenitebank16 import load as source
from seleniteview16 import approach, development

BANK = OUT / "tourmalinitebank-local.npz"


def load():
    z = source()
    with np.load(BANK) as f:
        for k in ("r", "tick", "v", "age"):
            np.testing.assert_array_equal(f[k], z[k])
        z.update(dict(f))
    return z


def main():
    z = source()
    b = read()
    ix = pd.MultiIndex.from_arrays([b[k] for k in ("r", "tick", "j")]).get_indexer(
        pd.MultiIndex.from_arrays([z[k] for k in ("r", "tick", "v")])
    )
    assert ix.min() >= 0
    off = z["age"][:, None] + np.array([-32, -16, 0, 32, 64, 96])
    pos = np.searchsorted(b["off"], off)
    np.testing.assert_array_equal(b["off"][pos], off)
    x = b["x"][ix[:, None], pos]
    n = len(x)
    mask = x[:, :, :, 5] > 0
    live = mask[:, 2]
    np.testing.assert_array_equal(live, z["ten_live"])
    flat = x.reshape(-1, 10, 15)
    d = development()[0]
    a = (
        approach(
            d,
            dict(
                x=np.broadcast_to(flat[:, None], (len(flat), 2, 10, 15)), r=z["r"].repeat(6), live=mask.reshape(-1, 10)
            ),
        )
        .reshape(n, 6, 10, 2, 2)
        .astype("f")
    )
    last = old()
    np.testing.assert_array_equal(x[z["age"] == 32, 2], last["32_ten_x"][:, -1])
    priority = np.argsort(-a[:, 2, :5, :, 0].sum(1), axis=1, kind="stable")
    a = np.take_along_axis(a, priority[:, None, None, :, None], 3)
    assert np.isfinite(a).all() and a.min() >= 0 and a.max() <= 1
    access = a[:, :3].copy()
    future = a[:, 3:, :, :, 0]
    change = future - access[:, 2, None, :, :, 0]
    threshold = np.exp(-1)
    features = []
    for site in (0, 1):
        for t in (0, 2):
            here = mask[:, t + 3] & live
            features.extend(
                [
                    here & (future[:, t, :, site] >= threshold),
                    here & (change[:, t, :, site] >= 0.06),
                    here & (change[:, t, :, site] <= -0.06),
                ]
            )
    labels = np.stack(features, 2)
    print(len(ix), labels.sum((0, 1)), live.sum(), flush=True)
    assert not labels[~live].any()
    out = {k: z[k] for k in ("r", "tick", "v", "age")}
    out.update(access=access, go=labels, arrival=future, active=mask[:, 3:], order=priority)
    if BANK.exists():
        with np.load(BANK) as f:
            assert set(out) == set(f)
            for k, v in out.items():
                np.testing.assert_array_equal(f[k], v)
    else:
        np.savez(BANK, **out)


if __name__ == "__main__":
    main()
