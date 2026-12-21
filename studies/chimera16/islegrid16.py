"""Transfer the directed kill and reply model to regular preplant play.

Compare with the five-second volley forecasts on the same pauses. Only
firearm kills count. Ambiguous first ticks use the outside category,
ambiguous second ticks count as no unique reply. A trade needs a
strictly later kill of the killer within two seconds. Auxiliary first
firearm damage has a three-second horizon. Inputs are from the pause
or earlier. No result demonstrates perception. Development only.
"""

import numpy as np
import pandas as pd
from costhurt16 import family
from estuarygrid16 import read
from gapfresh16 import rotate
from havenearly16 import inputs
from havengrid16 import SPLITS, I, J
from history16 import OUT, development, load_forecasts
from reticleboard16 import alignment, clocks
from volleyfirst16 import folds

FILE = OUT / "islegrid-local.npz"


def targets(r):
    with np.load(OUT / "volleygrid-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        a, b = f["k"], f["l"]
        u, v = f["lead"], f["time"]
        tied = (a >= 0) & (b >= 0) & (u == v)
        one = (a >= 0) & ~tied
        two = one & (b >= 0) & ~f["last"]
        assert (v[two] > u[two]).all()
        assert (v[two] <= 320).all() and (u[one] <= 320).all()
        same = I[a] // 5 == I[b] // 5
        trade = (J[b] == I[a]) & ((v - u) <= 128)
        reply = np.select([~two, same, trade], [0, 1, 2], default=3)
    with np.load(OUT / "edgeboard-labels-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        hit = f["top"].sum(1) == 1
        delay = np.stack([np.where(one, u, 999), np.where(hit, f["first"], 999), np.where(two, v, 999)], 1)
        pos = np.stack([np.where(one, a, 50), np.where(hit, f["top"].argmax(1), 50), np.where(two, b, 50)], 1)
    return delay, pos, reply, tied


def main():
    d = development()[0]
    z = read()
    r = z["row"]
    t, g = inputs()
    np.testing.assert_array_equal(t["r"], r)
    live = z["live"]
    np.testing.assert_array_equal(live, g["live"])
    valid = live[:, I] & live[:, J]
    delay, pos, reply, tied = targets(r)
    n = len(r)
    for j in range(3):
        q = pos[:, j] < 50
        assert valid[q, pos[q, j]].all()
    row = np.arange(n)
    rev = J * 5 + I % 5

    def join(*cols):
        return np.stack(np.broadcast_arrays(*cols), axis=2).astype("f") * valid[:, :, None]

    with np.load(OUT / "edgeboard-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        np.testing.assert_array_equal(f["valid"], valid)
        base = f["state"]
        swing = f["side"]
        cue = f["cue"]

    def movement(k):
        a, b = z["line"][:, k][:, I, J], z["line"][:, k + 1][:, I, J]
        return join(
            a, b, a[:, rev], b[:, rev], a * base[:, :, 2], b * base[:, :, 2], a * base[:, :, 0], b * base[:, :, 0]
        )

    with np.load(OUT / "reticleraw-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        p = f["x"][:, -1]
        np.testing.assert_array_equal(p[:, :, 19] > 0, live)
        wait = np.nan_to_num(clocks(p))
        p = np.nan_to_num(p)
        aim, exact = alignment(p)
    with np.load(OUT / "costhurt-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        gun = family(f["held"])
        weapon = np.stack(
            [
                *(gun == k for k in range(1, 9)),
                f["helmet"],
                wait / 64,
                wait <= 1,
                wait > 8,
                np.minimum(p[:, :, 2] * 20, 2),
                p[:, :, 10],
                p[:, :, 11],
                np.minimum(p[:, :, 1] / 6, 2),
            ],
            2,
        )
    c = g["carrier"]
    path = g["route"][row, g["focus"]]
    near = g["near"]
    stay = np.exp(-path / 750)
    count = live.reshape(n, 2, 5).sum(2)
    site = join(
        c[:, I],
        c[:, J],
        stay[:, I],
        stay[:, J],
        near[:, None],
        np.exp(-(115 - d.seconds.to_numpy()[r, None]) / 20),
        count[:, I // 5] / 5,
        count[:, J // 5] / 5,
    )
    shot, step = z["emit"][:, 1].transpose(2, 0, 1).clip(0, 4)
    past = z["damage"][:, 1, I, J].astype("f") / 100
    gain = base[:, :, 2] - base[:, :, 7]
    response = join(
        shot[:, I],
        shot[:, J],
        step[:, I],
        step[:, J],
        past,
        past[:, rev],
        shot[:, J] * gain,
        step[:, J] * gain,
        past[:, rev] * gain,
        past * base[:, :, 2],
    )
    cue = np.concatenate([cue, response], 2)
    peer = rotate(live)
    swap = 5 * peer[:, I] + peer[:, J] % 5

    def equip(i, j):
        return np.concatenate([weapon[row[:, None], i], weapon[row[:, None], j]], 2).astype("f") * valid[:, :, None]

    y = dict(
        r=r,
        tick=z["tick"],
        valid=valid,
        pos=pos,
        delay=delay,
        reply=reply,
        near=near,
        carry=c,
        tied=tied,
        base=np.concatenate([base, join(aim, exact, aim[:, rev], exact[:, rev])], 2),
        front=movement(0),
        back=movement(2),
        swing=swing,
        site=site,
        cue=cue,
        wrong=cue[row[:, None], swap] * valid[:, :, None],
        weapon=equip(I, J),
        peer=equip(peer[:, I], peer[:, J]),
    )
    for split in SPLITS:
        use, groups = folds(d, r, len(load_forecasts()[0]), split)
        train, test = map(np.stack, zip(*[(a, b) for a, b in groups if b.any()], strict=True))
        assert not (train & test).any()
        np.testing.assert_array_equal(test.sum(0), use)
        y[split + "_train"] = train
        y[split + "_test"] = test
    np.savez(FILE, **y)
    rows = []
    for name, mask in dict(all=r >= 0, near=near, far=~near, blind=base[:, :, 24].any(1)).items():
        rows.append(
            dict(
                scope=name,
                n=mask.sum(),
                edges=valid[mask].sum(),
                early=(delay[mask, 0] < 64).sum(),
                late=((delay[mask, 0] >= 64) & (delay[mask, 0] <= 320)).sum(),
                hit=(pos[mask, 1] < 50).sum(),
                again=(reply[mask] == 1).sum(),
                traded=(reply[mask] == 2).sum(),
                reversed=(reply[mask] == 3).sum(),
                tied=tied[mask].sum(),
            )
        )
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "islegrid.csv", index=False)


if __name__ == "__main__":
    main()
