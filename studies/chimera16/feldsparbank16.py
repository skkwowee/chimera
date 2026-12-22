"""Feldspar. First hit, finish, return and survival on Dolomite clocks.

Among the next 160 ticks find first opposing firearm HP > 0. Combine
simultaneous pellets on the same ordered pair. Two or more different
pairs on the first tick or no hit give null. Name the participant
on the forecast side and whether dealing or receiving. Over 128
additional ticks (or to round end), classify the pair from the
dealer's perspective. Personal gun finish and alive, personal gun
finish and subsequently traded, other personal finish with death,
dealer dies without a personal finish, recipient dies without a
personal finish while dealer survives, neither dies. Trade requires
a later opposing firearm kill against the dealer. Keep all clocks.
Roles describe the first observed damage only. An earlier shot may
already have happened. No future events or identities enter inputs.
"""

import numpy as np
from dolomitenet16 import dense
from epidotebank16 import OUT
from epidotebank16 import load as source

BANK = OUT / "feldsparbank-local.npz"
NULL = 180


def load():
    z = source()
    with np.load(BANK) as f:
        for k in ("r", "tick", "side"):
            np.testing.assert_array_equal(z[k], f[k])
        z.update(dict(f))
    return z


def labels(z):
    with np.load(OUT / "popfire-local.npz") as f:
        raw = f["events"]
    lo, hi = np.searchsorted(raw[:, 0], [z["r"], z["r"] + 1])
    code = np.full(len(lo), NULL)
    delay, finish, fall, recipient = np.full((4, len(lo)), 999)
    helper = np.full(len(lo), -1)
    tie = np.zeros(len(lo), bool)
    live = dense(z, np.ones(len(z["g"]), bool))
    history = np.zeros((len(lo), 5, 4, 3), "f")
    for h, (l, r) in enumerate(zip(lo, hi, strict=True)):
        _, tick, a, b, w, k, hp = raw[l:r].T
        dt = tick - z["tick"][h]
        side = z["side"][h]
        back = (dt > -32) & (dt <= 0)
        for col, (who, flag) in enumerate([(a, (k == 2) & (w == 1)), (a, k == 3), (b, (k == 0) & (hp > 0))]):
            j = back & (who // 5 == side) & flag
            np.add.at(history[h, :, :, col], (who[j] % 5, 3 - (-dt[j] // 8)), 1)
        gun = (a >= 0) & (b >= 0) & (a // 5 != b // 5) & (w == 1)
        hurt = (k == 0) & (hp > 0) & gun & (dt > 0) & (dt <= 160)
        when = dt[hurt].min(initial=999)
        if when == 999:
            continue
        first = hurt & (dt == when)
        pair = np.unique(a[first] * 10 + b[first])
        if len(pair) > 1:
            tie[h] = True
            continue
        shooter, victim = divmod(pair.item(), 10)
        lost = int(shooter // 5 != side)
        actor = victim if lost else shooter
        assert actor // 5 == side and live[h, actor % 5]
        delay[h] = when
        dead = (k == 1) & (dt >= when) & (dt <= when + 128)
        down = dead & (b == shooter)
        out = dead & (b == victim)
        done = out & gun & (a == shooter)
        finish[h] = dt[done].min(initial=999)
        fall[h] = dt[down].min(initial=999)
        recipient[h] = dt[out].min(initial=999)
        if done.any():
            traded = down & gun & (dt > finish[h])
            fate = 0 if not down.any() else 1 if traded.any() else 2
            if lost and fate == 1:
                u = a[traded].item()
                assert u // 5 == side and live[h, u % 5] and u != actor
                helper[h] = u % 5
        else:
            fate = 3 if down.any() else 4 if out.any() else 5
        code[h] = ((actor % 5 * 3 + np.searchsorted([32, 80], when)) * 2 + lost) * 6 + fate
    assert (delay >= z["lead"]).all()
    print(
        "events, ties, fates, helpers",
        sum(code < NULL),
        sum(tie),
        np.bincount(code[code < NULL] % 12),
        sum(helper >= 0),
        flush=True,
    )
    return dict(
        code=code,
        delay=delay,
        finish=finish,
        fall=fall,
        recipient=recipient,
        helper=helper,
        tie=tie,
        history4=history[z["g"], z["slot"] % 5],
    )


def main():
    z = source()
    result = labels(z)
    result.update({k: z[k] for k in ("r", "tick", "side")})
    if BANK.exists():
        with np.load(BANK) as f:
            assert set(f) == set(result)
            for k, v in result.items():
                np.testing.assert_array_equal(f[k], v)
    else:
        np.savez(BANK, **result)


if __name__ == "__main__":
    main()
