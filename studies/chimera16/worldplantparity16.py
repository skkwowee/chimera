"""First positive manpower parity versus plant in 15 seconds. Development only."""

from functools import partial

import numpy as np
from history16 import OUT
from scipy.special import expit
from worldplantwindow16 import assign, audit, compare, evaluate, main, study


def race(
    rows,
    calls,
    t,
    ix,
    k,
    q,
    d,
    r,
    use,
    split,
    train,
    fold,
    model,
    win,
    rich,
    dt,
    base,
    bomb,
    side,
    route,
    live,
    *,
    extension=None,
    identity=False,
):
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    parity = np.full(len(r), 961)
    traded = np.zeros(len(r), bool)
    trader = np.full(len(r), -1)
    later = np.zeros(len(r), bool)
    for j, key in enumerate(r):
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, stamp, attacker, victim, _, kind, _ = log[lo:hi].T
        delay = stamp - t["tick"][ix[j]] - 64
        sel = (kind == 1) & (delay > 0) & (delay <= 960) & (victim >= 0) & (victim < 10)
        alive = live[j].copy()
        assert alive.reshape(2, 5).sum(1)[k[j] // 5] == 5 and alive.sum() == 9
        for h, time in enumerate(np.unique(delay[sel])):
            alive[victim[sel & (delay == time)]] = False
            if alive[:5].sum() == alive[5:].sum() > 0:
                parity[j] = time
                matches = (
                    (delay == time)
                    & sel
                    & (victim == k[j])
                    & (attacker >= 0)
                    & (attacker < 10)
                    & (attacker // 5 != k[j] // 5)
                )
                traded[j] = matches.any()
                if traded[j]:
                    trader[j] = attacker[matches].item()
                later[j] = h > 0
                break
    plant = np.where((dt > 0) & (dt <= 960), dt, 961)
    tied = (plant == parity) & (plant <= 960)
    labels = np.c_[(plant < parity) + 0.5 * tied, (parity < plant) + 0.5 * tied]
    assert (labels.sum(1) <= 1).all()
    x = t["now"][ix]
    foe = (np.arange(10) // 5 != k[:, None] // 5) & live
    clear = t["wall"][ix] & ~t["smoke"][ix] & (x[:, :, 14, None] < 0.1)
    aim = clear * np.exp(-t["angle"][ix] / 16)

    def features(mode):
        mat = np.zeros_like(t["wall"])
        mat[t["e"], t["i"], t["j"]] = t["options"][:, mode, :, 2].any(1)
        paths = mat[ix]
        danger = paths & foe[:, :, None] & ~foe[:, None, :] & live[:, None, :]
        return np.c_[
            (aim[q, :, k] * foe).max(1),
            (aim[q, k] * foe).max(1),
            danger.sum((1, 2)),
            (paths[q, :, k] & foe).sum(1),
            (paths[q, k] & foe).sum(1),
        ]

    if extension is not None:
        return extension(
            rows,
            calls,
            d,
            r,
            q,
            use,
            split,
            train,
            fold,
            model,
            win,
            base,
            bomb,
            side,
            features,
            labels,
            plant,
            parity,
            traded,
            tied,
            *((t, ix, k, foe, trader) if identity else ()),
        )
    u = np.repeat(q, 2)
    arm = np.tile([0, 1], len(q))

    def predict(z):
        design = np.c_[z[u] * (arm == 0)[:, None], z[u] * (arm == 1)[:, None]]
        co = model(design, labels.ravel(), u)
        rates = np.exp((design * co[fold[u]]).sum(1)).reshape(-1, 2)
        return rates / (1 + rates.sum(1, keepdims=True))

    site = np.c_[base, bomb]
    scene = np.c_[site, features(0)]

    def binary(z, label):
        return expit((z * model(z, 0.998 * label + 0.001, q)[fold]).sum(1))

    sep = np.column_stack([binary(scene, label) for label in labels.T])
    sep /= sep.sum(1, keepdims=True).clip(1)
    direct = binary(np.c_[base, side[:, None] * bomb], win)
    context = np.c_[base, side[:, None] * bomb, features(0)]
    target = 0.998 * win + 0.001
    co = model(np.c_[context, labels[:, 0] * side, labels[:, 1]], target, q)[fold]
    raw = (context * co[:, :-2]).sum(1)
    shift = expit(raw[:, None] + co[:, -2:] * np.c_[side, np.ones(len(r))]) - expit(raw)[:, None]
    winners = dict(direct=((direct - win) ** 2)[:, None], matched=((binary(context, win) - win) ** 2)[:, None])
    scores = {}
    freq = (train @ labels) / train.sum(1, keepdims=True)
    bank = dict(
        frequency=freq[fold],
        base=predict(base),
        site=predict(site),
        full=predict(scene),
        peer=predict(np.c_[site, features(2)]),
        separate=sep,
    )
    for name, p in bank.items():
        err = p - labels
        scores[name] = np.c_[(err**2).sum(1) + err.sum(1) ** 2, err**2]
        winners[name] = ((expit(raw) + (shift * p).sum(1) - win) ** 2)[:, None]
        for j, role in enumerate(["plant", "parity"]):
            for cutoff in [0.35, 0.5]:
                take = use & ~tied & (p[:, j] >= cutoff) & (p.argmax(1) == j)
                ok = take & (labels[:, j] == 1)
                calls.append(
                    dict(
                        split=split,
                        model=name,
                        role=role,
                        threshold=cutoff,
                        reads=use.sum(),
                        events=labels[use, j].sum(),
                        ties=(tied & use).sum(),
                        later=(later & use & (parity < plant)).sum(),
                        expected=p[use, j].sum(),
                        calls=take.sum(),
                        correct=ok.sum(),
                        false=(take & ~ok).sum(),
                        forecast=p[take, j].sum(),
                        five=(ok & (np.minimum(plant, parity) >= 320)).sum(),
                    )
                )
    tests = [("full", name) for name in bank if name != "full"]
    compare(rows, d, r, use, 64, "race", split, scores, tests, ["joint", "plant", "parity"])
    compare(rows, d, r, use, 64, "value", split, winners, tests + [("full", "direct"), ("full", "matched")], ["winner"])
    print(split, calls[-10], flush=True)


if __name__ == "__main__":
    main(
        partial(
            study,
            analysis=partial(evaluate, extension=partial(assign, extension=partial(audit, extension=race))),
            prefix="worldplantparity16",
        )
    )
