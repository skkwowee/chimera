"""Subset alternatives among living teammates at each preplant pause.

Observed subsets use the exact plant or the live 15s label from
anchorgrid. Features end at the pause, including half-second velocities,
positions, health, kit, C4, line probes and recent demo signals. Use
the same local indexing for both teams. Feature ownership in the
permutation check cycles only among the five positions of the same team.
"""

import numpy as np
import pandas as pd
from anchorgrid16 import labels
from commitjoint16 import data
from history16 import OUT, development

BITS = 2 ** np.arange(5)
CHOICE = ((np.arange(32)[:, None] & BITS) > 0).astype(float)
K = CHOICE.sum(1).astype(int)
A, B = np.triu_indices(5, 1)
PAIR = CHOICE[:, A] * CHOICE[:, B]
CODES = np.full((6, 10), -1, int)
for k in range(6):
    idx = np.flatnonzero(k == K)
    CODES[k, : len(idx)] = idx


def grid():
    with np.load(OUT / "rostergrid-local.npz") as f:
        return dict(f)


def make(g, h):
    r = g["r"]
    n = len(r)
    live = g["live"]
    team = np.arange(10) // 5
    idx = np.arange(n)[:, None]
    now = h[r, -1]
    kits = np.load(OUT / "kits-local.npy", mmap_mode="r")[r, -1]
    route = g["route"]
    access = np.exp(-route[:, 0] / 950)
    pos = now[:, :, :3]
    delta = pos[:, None] - pos[:, :, None]
    dist = np.linalg.norm(delta, axis=-1)
    sep = delta / dist.clip(min=1)[..., None]
    same = team[:, None] == team
    alive = live[:, :, None] & live[:, None, :]
    foe = alive & ~same
    ally = alive & same & ~np.eye(10, dtype=bool)
    near = np.exp(-dist / 900) * foe
    friend = np.exp(-dist / 700) * ally
    base = [
        g["health"],
        g["gear"],
        g["carrier"],
        kits,
        access,
        np.exp(-route[:, 1] / 950),
        near.sum(2),
        near.max(2),
        friend.sum(2),
        friend.max(2),
        1 / (near.max(2) * 6 + 1),
    ]
    with np.load(OUT / "edgeboard-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        s = f["state"].reshape(n, 10, 5, -1)
        opened = f["forward"][:, :, 0].reshape(n, 10, 5)
        flank = f["side"][:, :, :2].max(2).reshape(n, 10, 5)
    view = s[:, :, :, 10] * s[:, :, :, 17]
    both = s[:, :, :, 9] * s[:, :, :, 16]
    risk = s[:, :, :, 3] * (view + 0.4 * opened + 0.4 * flank)
    peak = risk.max(2)
    sight = [
        s[:, :, :, 16].max(2),
        s[:, :, :, 24].max(2),
        s[:, :, :, 13].max(2),
        s[:, :, :, 15].max(2),
        view.max(2),
        both.max(2),
        peak,
        peak * (1 - g["health"]),
        risk.sum(2),
        (s[:, :, :, 3] * s[:, :, :, 0]).max(2),
        opened.max(2),
        flank.max(2),
    ]

    def motion(lag):
        diff = h[r, -1 - 2 * lag, :, :3] - h[r, -3 - 2 * lag, :, :3]
        vel = diff / np.linalg.norm(diff, axis=2, keepdims=True).clip(min=230)
        closing = (sep * vel[:, :, None]).sum(3)
        rush = closing.transpose(0, 2, 1)
        step = g["step"][:, 0, 1 - lag]
        speed = np.linalg.norm(vel, axis=2)
        return [
            speed,
            step,
            g["align"][:, 0, :, 2 if lag else 0],
            (near * closing).sum(2),
            (near * rush).sum(2),
            (near * speed[:, None]).sum(2),
            (near * closing * rush).sum(2),
            (near * rush).max(2),
            step * access,
            *g["signals"][:, 1 - lag].transpose(2, 0, 1),
        ]

    def block(cols):
        x = np.stack(cols, axis=2) * live[:, :, None]
        assert np.isfinite(x).all()
        return x.reshape(n, 2, 5, -1).astype("f")

    first = block(base)
    eye = block(sight)
    move = block(motion(0))
    lag = block(motion(1))
    i = np.r_[A, A + 5]
    j = np.r_[B, B + 5]
    joint = [
        friend[:, i, j],
        np.minimum(near[:, i], near[:, j]).max(2),
        (near[:, i] * near[:, j]).sum(2),
        np.minimum(view[:, i], view[:, j]).max(2),
        np.minimum(risk[:, i], risk[:, j]).max(2),
        np.minimum(flank[:, i], flank[:, j]).max(2),
        np.minimum(access[:, i], access[:, j]),
        abs(access[:, i] - access[:, j]),
    ]
    pair = np.stack(joint, axis=2).reshape(n, 2, 10, -1).astype("f")
    seats = live.reshape(n, 2, 5).astype(float)
    valid = seats @ CHOICE.T == K
    other = g["peer"]
    assert (live[idx, other][live]).all()
    return dict(
        r=r,
        base=first,
        eye=eye,
        move=move,
        lag=lag,
        pair=pair,
        valid=valid,
        before=seats,
        peer=other.reshape(n, 2, 5) % 5,
    )


def target(z):
    out = z["before"] & ~z["alive"]
    code = out.reshape(-1, 2, 5).astype(int) @ BITS
    return code, K[code]


def main():
    _, h, _, _ = development()
    g, _ = data()
    z = labels()
    bank = make(g, h)
    np.testing.assert_array_equal(bank["r"], z["r"])
    code, k = target(z)
    m = z["valid"]
    assert np.take_along_axis(bank["valid"], code[:, :, None], axis=2).all()
    assert (k[m] < bank["before"].sum(2)[m]).all()
    np.savez(OUT / "rostergrid-local.npz", **bank)
    rows = []
    for tag, mask in dict(plant=z["plant"], live=z["cont"]).items():
        for j in [0, 1]:
            for size in range(5):
                u = (k[:, j] == size) & m & mask
                if not u.any():
                    continue
                num = bank["valid"][u, j][:, size == K].sum(1)
                rows.append(
                    dict(
                        scope=tag,
                        side=["T", "CT"][j],
                        loss=size,
                        n=u.sum(),
                        mean_options=num.mean(),
                        random=(1 / num).mean(),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "rostergrid.csv", index=False)
    print(df.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
