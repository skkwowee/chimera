"""Estimate three-second casualty risk for the sole defender near the carrier region."""

import numpy as np
import pandas as pd
from competition16 import degrees
from history16 import DEST, OUT, development, folds, load_forecasts
from order16 import interval, score, weights
from sklearn.linear_model import LogisticRegression
from social16 import peer_index
from splitrace16 import build


def design(d, h):
    ix, ct, state, models = build(d, h)
    s = h[ix, -1]
    live = s[:, :, 5] > 0
    r = np.arange(len(ix))[:, None]
    anchor = ct & (models["state"][:, :5, state.shape[1] + 1] <= 0.375)
    sole = anchor.sum(1) == 1
    j = anchor.argmax(1)
    peer = peer_index(live)
    seen = np.load(OUT / "pastview-local.npz")["possible"][ix, -3:]
    vis = (seen[:, :, :5, 5:] | seen[:, :, 5:, :5].transpose(0, 1, 3, 2)).any(1)
    hit = np.load(DEST / "contact_local.npy", mmap_mode="r")[ix, -4:].any(1)
    quiet = ~(vis | hit[:, :5, 5:] | hit[:, 5:, :5].transpose(0, 2, 1)).any(1)
    kind, ammo, reload = np.load(OUT / "readystate-local.npy")[ix, -1].transpose(2, 0, 1)
    ready = (kind >= 4) & (ammo > 0) & (reload == 0)
    past = np.load(OUT / "fireclock-local.npz")["counts"][ix].sum(1) > 0
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[ix, -1]
    distance = np.load(OUT / "pairpaths-local.npy", mmap_mode="r")[ix, -1, :, :, 3]
    aim = np.exp(-degrees(s) / 20)
    helpdist = np.exp(-distance[:, 5:, 5:] / 700) * ct[:, :, None] * ~np.eye(5, dtype=bool)
    near = np.exp(-distance[:, :5, 5:] / 700) * live[:, :5, None]
    fire = near * past[:, :5, None]
    common = np.dstack(
        [
            models["state"][:, :5],
            ready[:, 5:],
            past[:, 5:],
            inv[:, 5:, 1:6].sum(2) / 4,
            helpdist.max(1),
            near.max(1),
            near.sum(1),
            fire.max(1),
            vis.sum(1),
            quiet,
        ]
    )
    flow = np.load(OUT / "forkflow-local.npy", mmap_mode="r")[ix]

    def pressure(which, channel, rotate=False):
        # Pair exposure from extrapolated poses only, never from later demo frames.
        rays = flow[:, :, which, :2, channel].any(2)
        threat = rays[:, :25].reshape(-1, 5, 5) & live[:, :5, None]
        reply = rays[:, 25:].reshape(-1, 5, 5).transpose(0, 2, 1) & ct[:, None, :]
        helper = (reply & ready[:, None, 5:]).astype(float)
        backup = (helper.sum(2, keepdims=True) - helper) > 0
        active = threat & ready[:, :5, None]
        if rotate:
            backup = backup[r, peer[:, :5]]
        open_shot = active & ~backup
        return np.stack(
            [
                threat.sum(1),
                active.sum(1),
                reply.sum(1),
                open_shot.sum(1),
                (active & ~reply).sum(1),
                (active * aim[:, :5, 5:]).max(1),
                (reply * aim[:, 5:, :5].transpose(0, 2, 1)).max(1),
            ],
            2,
        )

    forward = pressure(2, 1)
    fields = dict(
        base=common,
        forward=np.dstack([common, forward]),
        reverse=np.dstack([common, pressure(3, 1)]),
        facing=np.dstack([common, pressure(2, 2)]),
        helper=np.dstack([common, pressure(2, 1, True)]),
        peer=np.dstack([common, forward[r, peer[:, 5:] - 5]]),
    )
    return ix, ct, state, sole, j, quiet, fields


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    ix, live, state, sole, j, quiet, fields = design(d, h)
    times = np.load(OUT / "outcomes-local.npz")["when"][ix, 5:]
    death = (times > 0) & (times <= 192)
    assert not death[~live].any()
    row = np.arange(len(ix))
    y = death[row, j].astype(float)
    win = d.win.to_numpy()[ix]
    test = np.flatnonzero(sole & (ix < len(dev)))
    rows = []
    for split in ("teams", "maps"):
        pred = {k: np.full(len(ix), np.nan) for k in fields}
        value = np.full((len(ix), 2), np.nan)
        for _, _, tr, te in folds(d, split == "maps"):
            train = np.isin(ix, tr)
            b = np.flatnonzero(sole & np.isin(ix, te))
            if not len(b):
                continue
            a, i = np.where(train[:, None] & live)
            for key, x in fields.items():
                reg = LogisticRegression(C=0.15, max_iter=300).fit(x[a, i], death[a, i])
                pred[key][b] = reg.predict_proba(x[b, j[b]])[:, 1]
            a = np.flatnonzero(train & sole)
            reg = LogisticRegression(C=0.15, max_iter=400).fit(np.c_[state[a], y[a]], win[a])
            for t in (0, 1):
                value[b, t] = reg.predict_proba(np.c_[state[b], np.full(len(b), t)])[:, 1]
        ref = np.load(OUT / f"forkmix-{split}-local.npz")["both"]
        duel = np.load(OUT / f"replyduel-{split}-local.npz")["duel"][ix[test], :25].reshape(-1, 5, 5).sum(1)
        pred["first"] = np.full(len(ix), np.nan)
        pred["first"][test] = duel[np.arange(len(test)), j[test]]
        np.savez(
            OUT / f"splitdanger-{split}-local.npz",
            ix=ix[test],
            value=value[test],
            **{k: v[test] for k, v in pred.items()},
        )
        for key in pred:
            if key == "forward":
                continue
            for task in ("death", "quiet", "win"):
                sub = test[quiet[test, j[test]]] if task == "quiet" else test
                t = y[sub]
                u = pred[key][sub]
                v = pred["forward"][sub]
                f = dev.iloc[ix[sub]]
                if task == "win":
                    delta = 0.5 * (v - u) * (value[test, 1] - value[test, 0])
                    u = ref
                    v = ref.copy()
                    v[ix[test]] = (ref[ix[test]] + delta).clip(0, 1)
                    t = dev.win.to_numpy()
                    f = dev
                w = weights(f)
                a, b = (u - t) ** 2, (v - t) ** 2
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        control=key,
                        n=len(t),
                        positive=t.sum(),
                        baseline=w @ a,
                        brier=w @ b,
                        ece=score(v, t, w)["ece"],
                        **interval(f, w, a - b),
                    )
                )
        pd.DataFrame(rows).to_csv(OUT / "splitdanger.csv", index=False)


if __name__ == "__main__":
    main()
