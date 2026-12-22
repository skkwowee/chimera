"""Selenite. Transfer site access to the ten-player injury clocks.

Strict +32 development. Add both sites' reach to a count price.
For the local adjustment, use a fixed .20 probability weight for
an expected loss of relative access. Recenter by the expected value
from a training-only logistic model using resources and injury role.
This is a forecast comparison under spectator information. No future
plant or casualty from any held demo enters any feature. Compare
a side-preserving shift of the site weights and straight distances.
"""

import numpy as np
import pandas as pd
from citrinevalue16 import logistic, scale
from scipy.special import expit
from seleniteprice16 import OUT, SPLITS, bootstrap, development, earlier, joint, load, path, read, transfer
from seleniteroles16 import reference
from seleniteview16 import approach, roll


def main():
    z = load()
    a = transfer(earlier())
    for k in ("train_maps_series", "test_maps_series"):
        z[k] = a[k][:, a["age"] == 32]
    d = development()[0]
    live = z["ten_live"]
    slot = np.arange(10)[None]
    ally = slot // 5 == z["side"][:, None]
    victim = slot == z["v"][:, None]
    shooter = slot == z["ten_k"][:, None]
    roles = np.stack([victim, shooter, ally & ~victim, ~ally & ~shooter], 2)
    x = z["32_ten_x"][:, -1]
    access = approach(d, dict(x=z["32_ten_x"][:, [-1, -1]], r=z["r"], live=live))
    hp, armor, gear = x[:, :, 5:8].transpose(2, 0, 1)
    mat = np.stack([hp, armor, gear, gear >= 3200, hp <= 40, np.ones_like(hp)], 2)
    masks = [live & ally, live & ~ally]
    ledger = np.c_[z["32_public"], np.concatenate([(mat * m[:, :, None]).sum(1) for m in masks], 1)]

    def design(v):
        order = np.argsort(-v[:, :5].sum(1), axis=1, kind="stable")
        w = np.take_along_axis(v, order[:, None], axis=2)
        features = []
        for m in masks:
            each = w * m[:, :, None]
            features.extend([each.max(1), each.sum(1)])
        f = np.concatenate(features, 1)
        return np.c_[ledger, f, f * z["32_public"][:, 2:3]], w[:, :, 0]

    route, u = design(access[:, :, :, 0])
    linear, _ = design(access[:, :, :, 1])
    weights = u.copy()
    for m in masks:
        weights -= m * ((u * m).sum(1) / m.sum(1))[:, None]
    swapped = np.take_along_axis(weights, roll(live), 1)
    sign = np.where(ally, -1, 1)
    i, j = np.indices((6, 6)).reshape(2, -1)
    table = np.c_[
        i, j, i - j, (i - j) / (i + j + 1), np.log((i + 0.4) / (j + 0.4)), i == 0, j == 0, i == 1, j == 1
    ].astype("f")
    target = live & ~z["ten_y"][:, :, 2].astype(bool)
    state = 6 * (target & ally).sum(1) + (target & ~ally).sum(1)
    y = z["win"].astype("f")
    stat = bootstrap(d, z["r"])
    rows = []
    for s in SPLITS:
        q, r, _ = joint(z, read(z, path(s, "marginal")))
        delta = (r - reference(z, s, ally, roles)) * sign
        pred = {}
        for name, data in [("material", ledger), ("route", route), ("linear", linear)]:
            p = np.zeros(len(y))
            for tr, te in zip(z["train_" + s], z["test_" + s], strict=True):
                b = scale(data, tr)(data)
                w = logistic(np.c_[b[tr], 2 * table[state[tr]]], y[tr])
                card = expit((b[te] @ w[:-9])[:, None] + 2 * (table @ w[-9:])[None, :])
                p[te] = (card * q[te]).sum(1)
            pred[name] = p
        for key, w in (("local", weights), ("swap", swapped)):
            pred[key] = (pred["route"] + 0.2 * (delta * w).sum(1)).clip(0, 1)
        for model, ref in [
            ("route", "material"),
            ("route", "linear"),
            ("local", "material"),
            ("local", "route"),
            ("local", "swap"),
        ]:
            loss = (pred[model] - y) ** 2
            base = (pred[ref] - y) ** 2
            rows.append(
                dict(split=s, model=model, ref=ref, n=len(y), base=base.mean(), score=loss.mean(), **stat(base - loss))
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "selenitesite.csv", index=False, float_format="%.10f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
