"""Development-only sensitivity to pressure on the side with more AWPs."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from order16 import interval, score, weights
from scipy.special import expit, logit
from social16 import peer_index
from steprole16 import observations


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    obs = observations(d)
    u = obs[obs.r < n]
    live = h[:n, -1, :, 5] > 0
    awp = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:n, -1, :, 6] > 0
    assert not (awp & ~live).any()

    def diff(x):
        return x[:, :5].sum(1) - x[:, 5:].sum(1)

    adv = np.sign(diff(awp)) * (diff(live) == 0)
    side = adv[:, None] == np.where(np.arange(10) < 5, 1, -1)
    holder = awp & side
    peer = peer_index(live)

    def mask(g):
        a = np.zeros_like(live)
        a[g.r, g.k] = True
        return a

    inside = mask(u[u.inside])
    near = np.zeros_like(live)
    for t in (-5, -4, -3, -2, -1):
        x = h[:n, t]
        enemy = (np.arange(10)[:, None] // 5 != np.arange(10) // 5) & (x[:, None, :, 5] > 0)
        near |= (enemy & (np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3) < 1000)).any(2)
    fire = np.load(OUT / "fireclock-local.npz")["counts"][:n].any((1, 2))
    exact = (holder & mask(u[u.inside & u.awp])).any(1)
    assert exact.sum() == 246
    rules = dict(
        fire=fire,
        exact=exact,
        quiet_step=exact & ~fire,
        step=(inside & holder).any(1),
        team=(inside & live & side).any(1),
        peer=(inside & np.take_along_axis(holder, peer, axis=1)).any(1),
        near=(near & holder).any(1),
        near_peer=(near & np.take_along_axis(holder, peer, axis=1)).any(1),
        union=fire | exact,
        near_union=fire | (near & holder).any(1),
    )
    w = weights(dev)
    y = dev.win.to_numpy()
    rows = []
    for split in ("teams", "maps"):
        p = np.load(OUT / f"conversion-{split}-local.npz")
        base = p["current_awp"]
        for name, flag in rules.items():
            use = flag & (adv != 0)
            z = np.where(use, expit(logit(base.clip(1e-7, 1 - 1e-7)) - 0.15 * adv), base)
            loss = (z - y) ** 2
            delta = (base - y) ** 2 - loss
            rows.append(
                dict(
                    split=split,
                    rule=name,
                    count=use.sum(),
                    brier=w @ loss,
                    ece=score(z, y, w)["ece"],
                    vs_incumbent=w @ ((p["ref"] - y) ** 2 - loss),
                    **interval(dev, w, delta),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "closepressure.csv", index=False)


if __name__ == "__main__":
    main()
