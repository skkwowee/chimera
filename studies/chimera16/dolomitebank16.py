"""Dolomite. Friendly first-kill paths and public ledger at Beryl clocks.

Start half a second after a kill, no current friendly screen. First
opposing gun death by five seconds. Name the friendly participant,
time bin (up to 1, 2.5 or 5 seconds), direction and killer fate by
two seconds after the kill. A gun response against the killer must
be strictly later. Other deaths of the killer use a separate class.
Ties for first gun death and no gun death are null. End of round
freezes all results. Record duration to first discharge or opposing
gun HP anywhere only for evaluation. Never use hidden identity or
position in the model. Public kill feed and own ledger only.
"""

import numpy as np
from citrinenet16 import SPLITS, dense
from citrinenet16 import load as source
from citrinevalue16 import OUT, development, feed, ingredients, logistic, scale
from scipy.special import expit

BANK = OUT / "dolomitebank-local.npz"


def labels(z):
    with np.load(OUT / "popfire-local.npz") as f:
        raw = f["events"]
    lo, hi = np.searchsorted(raw[:, 0], [z["r"], z["r"] + 1])
    code = np.full(len(lo), 90)
    lag, lead, fall, own = np.full((4, len(lo)), 999)
    reply = np.full(len(lo), -1)
    margin = np.zeros((len(lo), 3), int)
    live = dense(z, np.ones(len(z["g"]), bool))
    for h, (left, right) in enumerate(zip(lo, hi, strict=True)):
        _, tick, a, b, w, k, hp = raw[left:right].T
        dt = tick - z["tick"][h]
        friend = z["side"][h]
        opposing = (w == 1) & (a >= 0) & (b >= 0) & (a // 5 != b // 5)
        death = (k == 1) & (b >= 0) & (dt > 0)
        gun = opposing & death
        action = ((k == 2) & (w == 1)) | (opposing & (k == 0) & (hp > 0))
        lead[h] = dt[action & (dt > 0)].min(initial=999)
        for j, stop in enumerate([64, 160, 320]):
            victims = b[death & (dt <= stop)] // 5
            margin[h, j] = np.sign((victims != friend).sum() - (victims == friend).sum())
        first = dt[gun & (dt <= 320)].min(initial=999)
        take = np.flatnonzero(gun & (dt == first))
        if first == 999 or len(take) != 1:
            continue
        lag[h] = first
        j = take[0]
        lost = int(b[j] // 5 == friend)
        who = b[j] if lost else a[j]
        assert live[h, who % 5] and who // 5 == friend
        act = ((k == 2) & (w == 1) & (a == who)) | (opposing & (k == 0) & (hp > 0) & ((a == who) | (b == who)))
        own[h] = dt[act & (dt > 0)].min(initial=999)
        end = np.flatnonzero(death & (b == a[j]) & (dt >= first) & (dt <= first + 128))
        fate = 0
        if len(end):
            assert len(end) == 1
            f = end[0]
            fall[h] = dt[f]
            fate = 1 if gun[f] and dt[f] > first else 2
            if fate == 1 and lost:
                reply[h] = a[f] % 5
        code[h] = ((who % 5 * 3 + np.searchsorted([64, 160, 320], first)) * 2 + lost) * 3 + fate
    print("outcomes", np.bincount(code[code < 90] % 6, minlength=6), sum(code == 90), flush=True)
    return dict(code=code, delay=lag, lead=lead, killer_fall=fall, actor_lead=own, reply=reply, margin=margin + 1)


def load():
    z = source()
    with np.load(BANK) as f:
        for k in ("r", "tick", "side"):
            np.testing.assert_array_equal(z[k], f[k])
        z.update(dict(f))
    return z


def prices(z, x, code, s):
    y = z["win"].astype("f")
    y0 = np.zeros(len(x))
    branch = np.zeros((len(x), 19))
    v = np.eye(19, dtype="f")[np.where(code == 90, 18, code % 18)]
    offset = np.zeros((len(z["train_" + s]), len(x)), "f")
    for h, (tr, te) in enumerate(zip(z["train_" + s], z["test_" + s], strict=True)):
        design = scale(x, tr)(x)
        coef = logistic(design[tr], y[tr])
        offset[h] = design @ coef
        y0[te] = expit(offset[h, te])
        beta = logistic(np.c_[design[tr], 4 * v[tr]], y[tr])
        branch[te] = expit((design[te] @ beta[:-19])[:, None] + 4 * beta[None, -19:])
    print(s, "ledger", ((y0 - y) ** 2).mean(), flush=True)
    return {"offset_" + s: offset, "prior_" + s: y0, "prices_" + s: branch}


def main():
    z = source()
    d = development()[0]
    counts, balance = feed(z)
    result = labels(z)
    np.testing.assert_array_equal(result["margin"][:, 1], balance)
    ledger = ingredients(d, z, counts)["ledger"].astype("f")
    result.update(ledger=ledger, counts=counts, **{k: z[k] for k in ("r", "side", "tick")})
    for s in SPLITS:
        result.update(prices(z, ledger, result["code"], s))
    if BANK.exists():
        with np.load(BANK) as f:
            for k, v in result.items():
                np.testing.assert_array_equal(f[k], v)
    else:
        np.savez(BANK, **result)


if __name__ == "__main__":
    main()
