"""Nyssa. Opposing angles and the second casualty, development only.

For each live slot rank its five opponents by estimated threat from
their aim, current potential line, readiness and a projected line
16 and 32 ticks ahead. Measure the runner-up, angular separation
and strongest available teammate support against the primary shooter. Use
separate inbound and outbound channels. Features never use the next
event. Sight, smoke, flash, hearing and aim are estimates.

Use the Meranti scoring grid unchanged. First casualty of any cause
through three seconds followed by second through five or none.
Same-tick deaths ordered by slot as in Iroko. No future filter.
All other deaths feed a residual survival target. Count death through
the five-second cutoff even if it follows a plant. Stop at round end.
"""

import numpy as np
from estuarygrid16 import read
from history16 import OUT
from irokobank16 import BANK, K, V
from kauribank16 import FILE as KAURI
from kauribank16 import REV
from merantibank16 import FILE as MERANTI

FILE = OUT / "nyssabank-local.npz"


def make(t, g, pose, key):
    n = len(t["r"])
    e = t["state"].reshape(n, 50, -1)
    live = t["live"]
    valid = live[:, V] & live[:, K]
    r = np.arange(n)[:, None]
    first = t["forward"].reshape(n, 50, -1)
    if key == "reverse":
        first = t["back"].reshape(n, 50, -1)
    if key == "static":
        first = first * 0
    micro = g["micro"]
    view = e[..., 9]
    aim = e[..., 2]
    peak = (first[..., 0] + first[..., 1]) * 0.5
    gun = 0.6 + 0.4 * e[..., 16]
    if key == "old":
        view = t["old"][..., 4].reshape(n, 50)
        aim = e[..., 7]
        peak = view
    risk = (0.06 + 0.94 * aim) * (0.03 + 0.55 * view + 0.30 * peak + 0.12 * e[..., 13]) * gun
    if key != "old":
        risk = risk * (1 + 0.5 * micro[..., 2] + 0.5 * micro[..., 3])
    risk = risk * valid
    pos = pose[:, :, :3]
    vec = pos[:, K] - pos[:, V]
    vec = vec / np.linalg.norm(vec, axis=-1, keepdims=True).clip(min=1)
    direction = vec.reshape(n, 10, 5, 3)
    slots = np.arange(10)

    def block(rev):
        j = REV if rev else np.arange(50)

        def take(z):
            return z[:, j].reshape(n, 10, 5)

        w = take(risk)
        ids = np.argsort(-w, 2, kind="stable")
        i, k = ids[..., 0], ids[..., 1]
        one = w[r, slots, i]
        two = w[r, slots, k]
        primary = direction[r, slots, i]
        gap = np.clip((1 - (direction * primary[:, :, None]).sum(3)) / 2, 0, 1)
        # Potential help for the opponent of this slot's leading edge.
        who = i + 5 * (1 - slots // 5)
        other = take(risk)[r, who]
        side = direction[r, who]
        angle = np.clip((1 + (side * primary[:, :, None]).sum(3)) / 2, 0, 1)
        more = (np.arange(5) != slots[:, None] % 5)[None]
        help_ = (other * more).max(2)
        strongest = (angle * other * more).max(2)
        seen = take(view)
        return np.stack(
            [
                one,
                seen[r, slots, i],
                take(aim)[r, slots, i],
                take(peak)[r, slots, i],
                two,
                w.sum(2) - one,
                (seen.sum(2) - seen[r, slots, i]),
                (gap * w).max(2),
                np.sqrt(one * two),
                np.sqrt(one * (gap * w).max(2)),
                (seen * gap).max(2),
                help_,
                strongest,
                one * help_,
                one * strongest,
                one * take(risk[:, REV])[r, slots, i],
            ],
            2,
        )

    return np.concatenate([block(False), block(True)], 2).astype("f") * live[..., None]


def main():
    z = read()
    with np.load(BANK) as f:
        t = dict(f)
    with np.load(KAURI) as f:
        g = dict(f)
    with np.load(MERANTI) as f:
        a = dict(f)
    for v in (g, a):
        np.testing.assert_array_equal(t["r"], v["r"])
    np.testing.assert_array_equal(t["r"], z["row"])
    bank = {k: make(t, g, z["x"][:, -1], k) for k in ("now", "static", "reverse", "old")}
    for x in bank.values():
        assert np.isfinite(x).all()
    n = len(t["r"])
    loc = np.arange(n)
    lag = a["lag"]
    one, two = np.argsort(lag, 1, kind="stable")[:, :2].T
    active = t["start"] < 20
    np.testing.assert_array_equal(one[active], t["start"][active] // 2)
    idx = active & (lag[loc, two] < 999)
    second = np.where(idx, two, 10)
    delay = np.where(idx, lag[loc, two], 999)
    tied = idx & (delay == a["first"])
    assert (t["live"][loc[idx], two[idx]]).all()
    used = (np.arange(10) == second[:, None]) | (np.arange(10) == t["start"][:, None] // 2)
    assert np.array_equal(used.sum(1), active.astype(int) + idx)
    assert not (used & (lag == 999)).any()
    danger = (t["state"][..., 9].sum(2) >= 2) & t["live"]
    np.savez(FILE, r=t["r"], **bank, second=second, delay=delay, tied=tied, used=used, danger=danger)
    print(n, active.sum(), idx.sum(), tied.sum(), danger.sum(), danger.any(1).sum())


if __name__ == "__main__":
    main()
