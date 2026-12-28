"""Race sensitivity and timing of opener revenge kills. Development only."""

from functools import partial

import numpy as np
import torch
from scipy.special import expit
from worldplantparity16 import assign, audit, compare, evaluate, main, race, study
from worldregroup16 import fit


def timed(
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
):
    # +64 reads exclude first-second trades. Time windows measured from opening kill.
    immediate = traded & (parity <= 64)
    delayed = traded & (parity > 64) & (parity <= 256)
    y = np.c_[labels[:, 0], labels[:, 1, None] * np.c_[immediate, delayed, ~(immediate | delayed)]]
    np.testing.assert_array_equal(y[:, 1:].sum(1), labels[:, 1])

    def joint(z, response):
        m = response.shape[1]
        u = np.repeat(q, m)
        design = (z[u, None, :] * np.eye(m)[np.arange(len(u)) % m, :, None]).reshape(len(u), -1)
        penalty = torch.full((design.shape[1],), 30.0, device="cuda")
        penalty[:: z.shape[1]] = 0
        co = np.vstack(
            [
                fit(design, response.ravel(), u, train[l : l + 3].astype(float), True, pen=penalty)
                for l in range(0, len(train), 3)
            ]
        )
        rates = np.exp((design * co[fold[u]]).sum(1)).reshape(-1, m)
        return rates / (1 + rates.sum(1, keepdims=True))

    site = np.c_[base, bomb]
    scene = np.c_[site, features(0)]
    coarse = joint(scene, labels)
    np.testing.assert_allclose(coarse, joint(scene, labels[:, ::-1])[:, ::-1], atol=1e-6)

    def binary(z, label):
        return expit((z * model(z, label, q)[fold]).sum(1))

    sep = np.column_stack([binary(scene, label) for label in labels.T])
    sep /= sep.sum(1, keepdims=True).clip(1)
    context = np.c_[base, side[:, None] * bomb, features(0)]
    target = 0.998 * win + 0.001

    def integrate(obs, p):
        signs = np.ones_like(obs)
        signs[:, 0] = side
        co = model(np.c_[context, obs * signs], target, q)[fold]
        raw = (context * co[:, : context.shape[1]]).sum(1)
        shift = expit(raw[:, None] + co[:, context.shape[1] :] * signs) - expit(raw)[:, None]
        return expit(raw) + (shift * p).sum(1)

    def loss(p):
        return ((p - win) ** 2)[:, None]

    def error(p, obs):
        err = p - obs
        return np.c_[(err**2).sum(1) + err.sum(1) ** 2, err**2]

    full = joint(scene, y)
    collapsed = np.c_[full[:, 0], full[:, 1:].sum(1)]
    bank = dict(
        full=full,
        aim=joint(np.c_[site, features(0)[:, :2]], y),
        paths=joint(np.c_[site, features(0)[:, 2:]], y),
        site=joint(site, y),
        peer=joint(np.c_[site, features(2)], y),
        base=joint(base, y),
    )
    scores = {name: error(p, y) for name, p in bank.items()}
    names = ["plant", "one_two", "two_five", "other_parity"]
    for name, p in bank.items():
        for j, role in enumerate(names):
            for cutoff in [0.1, 0.25, 0.5]:
                take = use & ~tied & (p[:, j] >= cutoff)
                ok = take & (y[:, j] == 1)
                lead = np.minimum(plant, parity)
                calls.append(
                    dict(
                        split=split,
                        model=name,
                        role=role,
                        threshold=cutoff,
                        reads=use.sum(),
                        events=y[use, j].sum(),
                        expected=p[use, j].sum(),
                        calls=take.sum(),
                        correct=ok.sum(),
                        false=(take & ~ok).sum(),
                        forecast=p[take, j].sum(),
                        half=(ok & (lead >= 32)).sum(),
                        one=(ok & (lead >= 64)).sum(),
                    )
                )
    compare(
        rows,
        d,
        r,
        use,
        64,
        "timed",
        split,
        scores,
        [("full", n) for n in ("site", "peer", "base", "aim", "paths")],
        ["joint"] + names,
    )
    pooled = dict(coarse=coarse, separate=sep, timed=collapsed, site=joint(site, labels), base=joint(base, labels))
    compare(
        rows,
        d,
        r,
        use,
        64,
        "pooled",
        split,
        {n: error(p, labels) for n, p in pooled.items()},
        [("coarse", n) for n in pooled if n != "coarse"],
        ["joint", "plant", "parity"],
    )
    winners = dict(
        timed=loss(integrate(y, full)), coarse=loss(integrate(labels, coarse)), matched=loss(binary(context, target))
    )
    compare(rows, d, r, use, 64, "value", split, winners, [("timed", "coarse"), ("timed", "matched")], ["winner"])
    print(split, y[use].sum(0), flush=True)


if __name__ == "__main__":
    main(
        partial(
            study,
            analysis=partial(
                evaluate, extension=partial(assign, extension=partial(audit, extension=partial(race, extension=timed)))
            ),
            prefix="worldtradetime16",
        )
    )
