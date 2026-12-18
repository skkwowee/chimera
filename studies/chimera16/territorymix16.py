"""Combine the existing pressure rule with route control at fixed half strength."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from order16 import interval, score, weights
from scipy.special import expit, logit
from steprole16 import observations


def pressure(d, h, n):
    live = h[:n, -1, :, 5] > 0
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:n, -1, :, 6] > 0

    def diff(z):
        return z[:, :5].sum(1) - z[:, 5:].sum(1)

    adv = np.sign(diff(inv)) * (diff(live) == 0)
    u = observations(d.iloc[:n])
    step = np.zeros_like(live)
    v = u[u.inside & u.awp]
    step[v.r, v.k] = True
    exposed = (step & inv & (adv[:, None] == np.where(np.arange(10) < 5, 1, -1))).any(1)
    fire = np.load(OUT / "fireclock-local.npz")["counts"][:n].any((1, 2))
    return adv * (exposed | fire)


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    w = weights(dev)
    y = dev.win.to_numpy()
    rule = pressure(d, h, len(dev))
    assert (rule != 0).sum() == 781
    rows = []
    for split in ("teams", "maps"):
        prior = np.load(OUT / f"conversion-{split}-local.npz")
        raw = np.load(OUT / f"territoryscore-{split}-local.npz")
        center = np.mean([raw[k] for k in ("original", "seed0", "seed1", "dense")], axis=0)
        controls = dict(mean=center, dense=raw["dense"], player=raw["player"], peer=raw["peer"], shift=raw["shift"])
        b = prior["current_awp"]
        base = np.where(rule != 0, expit(logit(b.clip(1e-7, 1 - 1e-7)) - 0.15 * rule), b)
        ref = prior["ref"]
        check = pd.read_csv(OUT / "closepressure.csv")
        np.testing.assert_allclose(
            w @ (base - y) ** 2, check.loc[(check.split == split) & (check.rule == "union"), "brier"].item(), atol=1e-9
        )
        preds = {}
        for name, p in dict(incumbent=ref, pressure=base).items():
            preds[name] = p
            for k, v in controls.items():
                preds[name + "_" + k] = (p + 0.5 * (v - raw["state"])).clip(0, 1)
        for k, p in preds.items():
            loss = (p - y) ** 2
            ll = -np.log(np.where(y, p, 1 - p).clip(1e-7, 1))
            rows.append(
                dict(
                    split=split,
                    model=k,
                    brier=w @ loss,
                    ece=score(p, y, w)["ece"],
                    logloss=w @ ll,
                    vs_pressure=w @ ((base - y) ** 2 - loss),
                    clipped=((p == 0) | (p == 1)).sum(),
                    **interval(dev, w, (ref - y) ** 2 - loss),
                )
            )
        np.savez(OUT / f"territorymix-{split}-local.npz", **preds)
    pd.DataFrame(rows).to_csv(OUT / "territorymix.csv", index=False)


if __name__ == "__main__":
    main()
