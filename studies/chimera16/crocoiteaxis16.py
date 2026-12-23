"""Crocoite. Which two survival labels help resolve injury timing?
Always use matched trio features and all nine damage outcomes.
Opponent identities are joined via both team counts, assuming
conditional independence of the two death sets given counts.
"""

import time

import numpy as np
from crocoiteequip16 import LAW, ROOT, development, enrich, fit, g, labels, prepare, tensor, torch
from crocoitenet16 import SETS
from mimetiteseed16 import FILE as COUNTS

FILE = ROOT / "crocoiteaxis-states-local.npz"


def distribution(f, counts, split, data):
    ix, u, h, o = [data[k] for k in ("ix", "player", "helper", "rival")]
    n = np.arange(len(ix))
    side = u // 5
    v = f[split][ix, :64].reshape(-1, 2, 32).astype(float)
    joint = counts[split + "_none"][ix].reshape(-1, 6, 6).astype(float)
    joint[side == 1] = joint[side == 1].transpose(0, 2, 1)
    us = v[n, side]
    them = v[n, 1 - side]
    alive = 4 * SETS[:, u % 5].T + 2 * SETS[:, h % 5].T
    count = np.eye(6)[SETS.sum(1)]
    a = np.stack([(us * (alive == 2 * j)) @ count for j in range(4)], 2)
    b = np.stack([(them * (j == SETS[:, o % 5].T)) @ count for j in range(2)], 2)
    a /= a.sum(2, keepdims=True).clip(1e-16)
    b /= b.sum(2, keepdims=True).clip(1e-16)
    p = (joint[:, :, :, None, None] * a[:, :, None, :, None] * b[:, None, :, None, :]).reshape(-1, 36, 8)
    np.testing.assert_allclose(p.sum((1, 2)), 1, atol=2e-6)
    for j, slot in enumerate((u, h, o)):
        expected = (v[n, slot // 5] * SETS[:, slot % 5].T).sum(1)
        np.testing.assert_allclose(p.sum(1) @ ((np.arange(8) >> (2 - j)) & 1), expected, atol=2e-6)
    return p


def codes():
    a, h, o = np.indices((2, 2, 2)).reshape(3, -1)
    return dict(team=2 * a + h, duel=2 * a + o, rescue=2 * h + o, enemy=o, player=a)


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    inputs, z = prepare()
    data, make = enrich(inputs, z)
    x = make("weapons")
    y, team, _, _ = labels(z, data)
    ix = data["ix"]
    outcome = 2 * team + (z["die"][ix, data["rival"]] <= 128)
    d = development()[0]
    save = {key: z[key] for key in ("r", "t", "u")}
    save.update(data)
    with np.load(LAW) as f, np.load(COUNTS) as counts:
        for key in ("r", "t", "u"):
            np.testing.assert_array_equal(z[key], f[key])
            np.testing.assert_array_equal(z[key], counts[key])
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            joint = distribution(f, counts, split, data).sum(1)
            for name, code in codes().items():
                if split != "strict" and name == "player":
                    continue
                mass = joint @ np.eye(4)[code]
                weight = np.c_[np.ones(len(y)), np.eye(4)[code[outcome]]]
                target = tensor((weight[:, :, None] * np.eye(9)[y, None, :]).astype("f"))
                p = np.mean([fit(x, target, None, tr[:, ix], te[:, ix], seed) for seed in (321, 322, 323)], 0)
                q = (p[:, 1:] * mass[:, :, None]).sum(1)
                np.testing.assert_allclose(q.sum(1), 1, atol=2e-6)
                save[split + "_" + name] = q
                save[split + "_" + name + "cond"] = p[:, 1:]
                save[split + "_" + name + "direct"] = p[:, 0]
                print(
                    split, name, round(time.monotonic() - start, 2), ((q - np.eye(9)[y]) ** 2).sum(1).mean(), flush=True
                )
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
