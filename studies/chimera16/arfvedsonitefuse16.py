"""Arfvedsonite. Can precise shot forecasts improve outcomes too?

Replace the first eight ticks of each flat trajectory distribution
with held probabilities of firing. Preserve the predicted conditional
distributions within each side of this boundary. Compare retaining
the target and fate marginals too, using iterative proportional
fitting on the collapsed fire by fate table. Use no future labels.
The wrong clock swaps forecasts within live teams. Development only.
"""

import numpy as np
import pandas as pd
from arfvedsonitelink16 import (
    OLD,
    PRIOR,
    SAVE,
    combine,
    injury,
    label,
    mix,
    reduce,
    reverse,
    selected,
    table_for,
    team,
    transfer,
)
from arfvedsonitescore16 import FILE, FULL, OUT, assess_one, development, local, read, records, terms


def fuse(q, fire, preserve=False):
    x = q.astype(float)
    x /= x.sum((2, 3), keepdims=True)
    table = np.stack([x[:, :, :2].sum(2), x[:, :, 2:].sum(2)], 2)
    target = table.sum(2, keepdims=True)
    new = np.stack([fire, 1 - fire], 2)[..., None]
    v = table.copy()
    for _ in range(75 if preserve else 1):
        v *= new / v.sum(3, keepdims=True).clip(1e-50)
        if preserve:
            v *= target / v.sum(2, keepdims=True).clip(1e-50)
    scale = v / table.clip(1e-50)
    x[:, :, :2] *= scale[:, :, :1]
    x[:, :, 2:] *= scale[:, :, 1:]
    np.testing.assert_allclose(x[:, :, :2].sum((2, 3)), fire, atol=1e-6)
    if preserve:
        np.testing.assert_allclose(x.sum(2), target[:, :, 0], atol=1e-6)
    return x


def main():
    z = read()
    m = z["dt"] == 16
    fr = development()[0].iloc[z["r"][m]].reset_index(drop=True)
    here = dict(r=z["r"][m])
    valid = z["state"][m][np.arange(len(fr))[:, None], local(z)[m], 5] > 0
    live = valid.reshape(-1, 5)
    order = (np.arange(5)[:, None] + np.arange(1, 6)) % 5
    donor = (np.arange(5) + 1 + live[:, order].argmax(2)) % 5
    y, t, _ = injury(z)
    idx, _, _, _ = label(z, y, t)
    actual = terms(records(z)[0][m].astype(float))
    actual.update(win=z["win"][m], balance=team(np.eye(36)[idx[m]])["balance"])
    rows = []
    for s in ("strict", "teams", "maps"):
        with np.load(FILE) as f, np.load(FULL) as g, np.load(SAVE) as h:
            for k in ("r", "tick", "killer", "dt"):
                for a in (f, g, h):
                    np.testing.assert_array_equal(a[k], z[k][m])
            q = f[s + "_flat"].astype(float)
            edge = g[s + "_edge"]
            kit = g[s + "_kit"]
            rates = h[s + "_base_rates"]
        wrong = edge.reshape(-1, 5)[np.arange(len(live))[:, None], donor].reshape(edge.shape) * valid
        prior = reduce(selected(PRIOR, z, s, m, ["kit"])["kit"])
        cross = selected(OLD, z, s, m, ["cross"])["cross"].reshape(-1, 25, 3, 3)
        pred = {}
        for key, v in (
            ("flat", q),
            ("edge", fuse(q, edge)),
            ("fixed", fuse(q, edge, True)),
            ("kit", fuse(q, kit)),
            ("wrong", fuse(q, wrong)),
        ):
            a = terms(v)
            tab, _, w = table_for(mix(prior, reverse(v)), cross)
            u = combine(transfer(tab, w))
            a.update(win=(rates * u).sum(1), balance=team(u)["balance"])
            pred[key] = a
        for k, value in actual.items():
            models = {key: a[k] for key, a in pred.items()}
            if k in ("balance", "win"):
                tab, _, w = table_for(prior, cross)
                p = combine(transfer(tab, w))
                models["prior"] = (p * rates).sum(1) if k == "win" else team(p)["balance"]
            assess_one(rows, here, fr, s, np.ones(m.sum(), bool), "all", k, value, models, "edge")
        print(s, flush=True)
        del pred
    pd.DataFrame(rows).to_csv(OUT / "arfvedsonitefuse.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
