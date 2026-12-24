"""Forecast the victim's next discharge and return damage with and without firing cadence."""

import numpy as np
from crocoiteeuclasecanthistory16 import data, flint, read, store
from crocoiteeuclaseflintrace16 import folds, inputs, predict


def times(v):
    seq = np.where(v[:, ::-1], np.arange(v.shape[1]), 9999)
    first, second, third = np.sort(seq)[:, :3].T
    gap = np.where(second < 9999, second - first, 9999)
    last = np.where(third < 9999, third - second, 9999)
    return first, gap, last


def phase(v):
    age, gap, last = times(v)
    fast = (age <= 8) & (gap <= 8)
    due = np.where(fast, gap - age, 99)
    return np.c_[age <= 8, age <= 16, v.sum(1), fast, last <= 8, age == 0, np.exp(-age / 5), aone(due)]


def aone(t):
    return np.column_stack([t <= 1, t == 2, t == 3, (t >= 4) & (t <= 5), (t >= 6) & (t <= 8)])


def main():
    b, d, src, n, f, a, count, route = data()
    z = read("anchor", flint)
    q = read("reply", flint)
    e = read("events", flint)
    u = q["u"]
    i = z["i"]
    rows = np.arange(len(u))
    reports = read("history", store)["reports"]
    victim = reports[rows, :, z["h"], 0]
    attacker = reports[rows, :, z["j"], 0]
    age, gap, last = times(victim)
    np.testing.assert_array_equal(age.clip(0, 32), q["warm"].clip(0, 32))
    burst = (age <= 8) & (gap <= 8)
    shot = e["respond"][u] - z["dt"]
    print(burst.sum(), (burst & (shot <= 8)).sum(), (burst & (shot <= 8) & (abs(shot + age - gap) <= 1)).sum())
    data0 = inputs(z, n)
    start = data0["view"]
    before = np.c_[start, age <= 8, victim.sum(1), burst]
    x = np.c_[start, phase(victim)]
    fake = phase(victim)
    fake[:, -5:] = aone(np.where(burst, gap - (8 - age), 99))
    options = dict(
        view=start,
        status=before,
        phase=x,
        reverse=np.c_[start, fake],
        both=np.c_[x, phase(attacker)],
        lag=np.c_[data0["lag"], phase(victim)],
        wrong=np.c_[data0["swap"], phase(victim)],
    )
    out = dict(age=age, gap=gap, last=last, burst=burst, shot=shot)
    for tag, m in options.items():
        for k, tr, te in folds(b, src):
            for task, y in dict(
                fire2=shot <= 2,
                fire8=shot <= 8,
                damage8=q["returned"] & (q["reverse"] <= 8),
                damage=q["returned"],
                death=q["killed"],
                win=q["win"],
            ).items():
                out[k + tag + task] = predict(m, y, tr[:, i], te[i], 40)
        print(tag)
    np.savez(store("cadence"), **out)


if __name__ == "__main__":
    main()
