"""Forecast equipment exposed to a first casualty and value within-side differences."""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from order16 import context, interval, score, weights
from replyedge16 import J, labels
from sklearn.linear_model import LogisticRegression
from social16 import peer_index


def design(d, h):
    s = h[:, -1]
    live = s[:, :, 5] > 0
    side = np.arange(10) // 5
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:, -1]
    gun = inv[:, :, 6:10].any(2)
    kit = np.load(OUT / "kits-local.npy")[:, -1] > 0
    kind, ammo, reload = np.load(OUT / "readystate-local.npy")[:, -1].transpose(2, 0, 1)
    ready = (kind >= 4) & (ammo > 0) & (reload == 0)
    player = np.dstack(
        [s[:, :, 5:9] / [100, 100, 5000, 5000], ready, gun, inv[:, :, 6], inv[:, :, 1:6].sum(2) / 4, kit, inv[:, :, 0]]
    )
    player *= live[..., None]
    total = player.reshape(len(h), 2, 5, -1).sum(2)
    count = live.reshape(len(h), 2, 5).sum(2).clip(min=1)
    relative = player - (total / count[..., None])[:, side]
    route = np.load(OUT / "pairpaths-local.npy", mmap_mode="r")[:, -1, :, :, 3]
    same = side[:, None] == side
    potential = np.exp(-route / 500) * live[:, :, None] * ~np.eye(10, dtype=bool)
    fields = []
    for team in (same, ~same):
        near = potential * team
        access = (near * (~gun)[:, :, None]).max(1)
        fields.extend([near.max(1), access, access * gun])
    x = context(d, h)[0]
    shared = np.c_[x, total[:, :, 3:].reshape(len(h), -1)]
    state = np.broadcast_to(shared[:, None, :], (*live.shape, shared.shape[1]))
    sign = (side * 2 - 1)[None, :, None]
    common = np.concatenate([state, np.broadcast_to(side, live.shape)[..., None], relative[:, :, :2] * sign], 2)
    gear = relative[:, :, 2:] * sign
    full = np.concatenate([gear, np.stack(fields, 2) * sign], 2)
    return (
        live,
        relative,
        dict(base=common, gear=np.concatenate([common, gear], 2), access=np.concatenate([common, full], 2)),
    )


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    live, relative, x = design(d, h)
    first = labels(live)[0]
    lost = first[:, :50].astype(float) @ np.eye(10)[J]
    eligible = lost.any(1)
    victim = lost.argmax(1)
    win = d.win.to_numpy()
    peer = peer_index(live)
    rows = []
    for split in ("teams", "maps"):
        q = np.load(OUT / f"replyduel-{split}-local.npz")["duel"][:, :50] @ np.eye(10)[J]
        assert q[~live[:n]].max() < 1e-8
        mass = q.reshape(n, 2, 5).sum(2)
        uniform = (mass / live[:n].reshape(n, 2, 5).sum(2).clip(min=1)).repeat(5, 1) * live[:n]
        rotated = np.take_along_axis(q, peer[:n], 1)
        base = np.load(OUT / f"forkmix-{split}-local.npz")["both"]
        val = {k: np.full((n, 10), np.nan) for k in x}
        for _, _, tr, te in folds(d, split == "maps"):
            train = tr[eligible[tr]]
            for key, z in x.items():
                model = LogisticRegression(C=0.15, max_iter=500).fit(z[train, victim[train]], win[train])
                val[key][te] = model.predict_proba(z[te].reshape(-1, z.shape[2]))[:, 1].reshape(-1, 10)
        w = weights(dev)

        def compare(task, control, ref, p, y, w=w, frame=dev, split=split):
            u = (ref - y) ** 2
            v = (p - y) ** 2
            rows.append(
                dict(
                    split=split,
                    task=task,
                    control=control,
                    n=len(w),
                    reference=w @ u,
                    error=w @ v,
                    ece=score(p, y, w)["ece"] if task.startswith("win") else None,
                    **interval(frame, w, u - v),
                )
            )

        basic = np.load(OUT / f"replyedge-{split}-local.npz")["state"][:, :50] @ np.eye(10)[J]
        basic *= (mass / basic.reshape(n, 2, 5).sum(2).clip(min=1e-30)).repeat(5, 1)
        for name, a in [("uniform", uniform), ("rotated", rotated), ("no_grid", basic)]:
            np.testing.assert_allclose(a.reshape(n, 2, 5).sum(2), mass, atol=1e-7)
            for j, key in [(2, "gear"), (5, "rifle"), (7, "utility"), (8, "kit")]:
                diff = relative[:n, :, j]

                def risk(prob, diff=diff):
                    return (prob * diff).sum(1)

                compare(key, name, risk(a), risk(q), risk(lost[:n]))
        idx = np.flatnonzero(eligible[:n])
        f = dev.iloc[idx]
        for key in ("gear", "access"):
            compare(
                "win_given_" + key,
                "base",
                val["base"][idx, victim[idx]],
                val[key][idx, victim[idx]],
                win[idx],
                weights(f),
                f,
            )
            delta = val[key] - val["base"]

            def adjust(a, delta=delta, base=base, uniform=uniform):
                return (base + ((a - uniform) * delta).sum(1)).clip(0, 1)

            compare("win_" + key, "incumbent", base, adjust(q), win[:n])
            compare("win_" + key, "rotated", adjust(rotated), adjust(q), win[:n])
    pd.DataFrame(rows).to_csv(OUT / "replysalvage.csv", index=False)


if __name__ == "__main__":
    main()
