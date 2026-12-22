"""Hedenbergite. Split the next shot with full risk-set logits.

Predict discharge by eight ticks. Resolve 1-4 vs 5-8 in that
training subset. In the remainder fit a hazard for each later
bin among actors still at risk. At test evaluate all branches
for all actors, never conditioning on actual held events.
Keep Arfvedsonite Edge inputs and penalty. Strike adds explicit
integer delay and time since last shot, a previous burst rhythm
projection and damage flags. Training clocks restricted to the
quarter-second reading. Development spectator predictions only.
"""

import time

import numpy as np
from arfvedsonitelogit16 import (
    CACHE,
    bank,
    columns,
    context,
    development,
    fit,
    groups,
    loadkit,
    local,
    read,
    torch,
)
from arfvedsonitelogit16 import FILE as EDGE
from hedenbergitemodel16 import history, records

FILE = CACHE / "hedenbergitetree-next-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    start = time.monotonic()
    print(torch.cuda.get_device_name(), flush=True)
    z = read()
    d = development()[0]
    m = z["dt"] == 16
    fr = d.iloc[z["r"][m]].reset_index(drop=True)
    here = dict(r=z["r"][m], frame=fr)
    slots = local(z)[m]
    valid = z["state"][m][np.arange(len(fr))[:, None], slots, 5] > 0
    kit = loadkit(z)
    i, j = np.where(valid)
    shot = records(z)[1][m][i, j]
    v = columns(z, kit, "kit")[m][i, slots[i, j]]
    now = kit[0][m, 1][i, slots[i, j]]
    delay = np.maximum(now[:, 3] * 0.5 - now[:, 0] * 64, (now[:, 4] - now[:, 0]) * 64).clip(0, 128)
    recent = (64 * (now[:, 0] - now[:, 6])).clip(0, 256)
    ready = (delay[:, None] <= np.array([0, 4, 6, 7, 8, 9, 10, 12, 16])) * v[:, 8, None]
    base = np.c_[
        context(z, bank(z), m)[i, j], v, ready, ready * (recent[:, None] <= 8), ready * (recent[:, None] <= 16)
    ]
    age, prev, harm, count = [a[m][i, j] for a in history(z)]
    ticks = np.arange(11)
    wait = (delay[:, None] <= ticks) * v[:, 8, None]
    fast = (prev - age <= 10) & (prev < 999)
    eta = np.where(fast, prev - 2 * age, 999)
    beat = np.c_[
        wait * (age[:, None] < 16),
        age[:, None] == ticks,
        (age[:, None] == ticks) * fast[:, None],
        eta[:, None] <= ticks,
        count == 1,
        count >= 2,
        harm < 16,
        (harm >= 16) & (count > 0),
    ]
    save = {k: z[k][m] for k in ("r", "tick", "killer", "dt")}
    with np.load(EDGE) as f:
        for k, a in save.items():
            np.testing.assert_array_equal(a, f[k])
        for s, (tr, te) in groups(d, here):
            for key, x in (("tree", base), ("strike", np.c_[base, beat])):

                def prob(stop, risk, x=x, tr=tr, te=te):
                    assert risk.any()
                    return fit(x, (shot <= stop).astype(float), tr[:, i] & risk, te[:, i])

                p = f[s + "_edge"][i, j] if key == "tree" else prob(8, shot > 0)
                a = prob(4, shot <= 8)
                b = prob(16, shot > 8)
                c = prob(32, shot > 16)
                e = prob(96, shot > 32)
                r = (1 - p) * (1 - b)
                t = r * (1 - c)
                q = np.stack([p * a, p * (1 - a), (1 - p) * b, r * c, t * e, t * (1 - e)], 1)
                np.testing.assert_allclose(q.sum(1), 1, atol=1e-6)
                result = np.zeros((*valid.shape, 6))
                result[:, :, 5] = 1
                result[i, j] = q
                save[s + "_" + key] = result
                print(s, key, round(time.monotonic() - start, 2), ((p - (shot <= 8)) ** 2).mean(), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
