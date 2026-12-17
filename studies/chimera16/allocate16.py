"""Competing CT defuse flags and their incremental forecast value."""

import sys

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, folds, load_forecasts
from perception16 import channels, peer_index
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from triad16 import fit, interval, predict, score, weights


def design(h):
    x = h[:, -1, 5:]
    live = x[..., 5] > 0
    clock = np.load(DEST / "clock_local.npy")
    elapsed = clock[:, 0, None]
    obs = np.load(DEST / "observed_local.npy", mmap_mode="r")[:, -5:, 5:, 3] > 0
    keep = (h[:, -1, 0, 13] > 0) & live.any(1) & ~obs[:, -1].any(1)
    bomb = clock[:, None, 1:]
    dist = np.linalg.norm(x[..., :3] - bomb, axis=-1)
    near = np.exp(-dist / 400)
    kits = np.load(OUT / "kits-local.npy")[:, -1, 5:]
    nt = (h[:, -1, :5, 5] > 0).sum(1, keepdims=True)
    nc = live.sum(1, keepdims=True)
    best = np.where(live, dist, np.inf).min(1, keepdims=True)

    def stack(*cols):
        return np.stack(np.broadcast_arrays(*cols), -1).astype(float)

    base = stack(
        np.ones_like(near),
        dist.clip(max=2000) / 1000,
        near,
        np.exp(-dist / 100),
        dist == best,
        kits,
        elapsed / 40,
        nt / 5,
        nc / 5,
        x[..., 5] / 100,
    )
    since = np.minimum(2, elapsed)
    before = np.linalg.norm(h[:, -5:, 5:, :3] - bomb[:, None], axis=-1)
    start = np.ceil(4 - 2 * since).astype(int).clip(0, 4)
    approach = (np.take_along_axis(before, start[..., None], 1)[:, 0] - dist) / 400
    speed = np.linalg.norm(x[..., :3] - h[:, -2, 5:, :3], axis=-1) / 120
    yaw, pitch = np.deg2rad(x[..., 3:5]).transpose(2, 0, 1)
    facing = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], -1)
    aim = ((bomb - x[..., :3]) * facing).sum(-1) / dist.clip(min=1)
    view = channels(h, True)["unimpaired"][:, -1]
    covering = view[:, 5:, :5].any(2)
    risk = view[:, :5, 5:].any(1)
    extra = stack(approach, speed, aim, obs.any(1), covering, risk, covering.sum(1, keepdims=True) - covering)
    perm = peer_index(np.column_stack([np.zeros_like(live), live]))[:, 5:] - 5
    rotated = np.take_along_axis(extra, perm[..., None], 1)
    state = np.column_stack(
        [
            nt,
            nc,
            elapsed / 40,
            (near * live).max(1),
            (kits * live).sum(1),
            h[:, -1, :5, 5].sum(1) / 500,
            x[..., 5].sum(1) / 500,
        ]
    )
    return (
        keep,
        live,
        kits,
        state,
        dict(distance=base, behavior=np.dstack([base, extra]), peer=np.dstack([base, rotated])),
    )


def main():
    d, h, _, _ = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    keep, live, kits, state, features = design(h)
    sustained = "--sustained" in sys.argv
    if sustained:
        # Require a full second observed within the horizon. No extrapolation at the boundary.
        flags = np.load(OUT / "defuseticks-local.npy", mmap_mode="r")
        t = np.zeros((len(d), 5), dtype=int)
        r = np.where(keep)[0]
        total = np.pad(flags[r].cumsum(1, dtype=np.int16), ((0, 0), (1, 0), (0, 0)))
        complete = total[:, 65:] - total[:, :-65] == 65
        t[r] = np.where(complete.any(1), complete.argmax(1) + 1, 0)
    else:
        t = np.load(OUT / "defusestart-local.npy")
    t = np.where(t > 0, t, 999)
    first = t.min(1, keepdims=True)
    labels = np.column_stack([(t == first) & (first < 999), first == 999]).astype(float)
    labels /= labels.sum(1, keepdims=True)
    assert not labels[:, :5][~live].any()
    attempted = 1 - labels[:, -1]
    event = np.column_stack([attempted, (labels[:, :5] * kits).sum(1)])
    ix = np.where(keep[:n])[0]
    print(len(ix), attempted[ix].sum())
    frame = dev.iloc[ix]
    w = weights(frame)
    y = dev.win.to_numpy()[ix]
    rows = []
    for split in ("teams", "maps"):
        probs = {k: np.full((n, 6), np.nan) for k in features}
        values = np.full((n, 5), np.nan)
        for _, _, tr, te in folds(d, split == "maps"):
            tr, te = tr[keep[tr]], te[keep[te]]
            assert not np.intersect1d(tr, te).size
            for key, x in features.items():
                beta = fit(x[tr], live[tr], labels[tr])
                probs[key][te] = predict(x[te], live[te], beta)
            model = LogisticRegression(C=0.5, max_iter=250).fit(
                np.column_stack([state[tr], event[tr]]), d.win.to_numpy()[tr]
            )
            b = model.coef_[0]
            z = (state[te] @ b[:-2] + model.intercept_[0])[:, None]
            values[te] = expit(z + b[-2] + kits[te] * b[-1]) - expit(z)
        old = np.load(OUT / f"order-{split}-local.npz")
        count = np.load(OUT / f"readyorder-{split}-local.npz")["counts"]
        base = np.clip(old["base"] + ((count - old["geometry"]) * old["values"]).sum(1), 0, 1)[ix]
        # Hold total attempt probability fixed and restore distance-only player shares.
        mix = probs["behavior"].copy()
        prior = probs["distance"][ix, :5]
        mix[ix, :5] = prior * mix[ix, :5].sum(1, keepdims=True) / prior.sum(1, keepdims=True)
        probs["shares"] = mix
        loss = {}
        win = {}
        for key, p in probs.items():
            np.testing.assert_allclose(p[ix].sum(1), 1, atol=1e-10)
            loss[key] = ((p[ix] - labels[ix]) ** 2).sum(1)
            win[key] = np.clip(base + ((p[ix, :5] - probs["distance"][ix, :5]) * values[ix]).sum(1), 0, 1)
        for ref in ("distance", "peer", "shares"):
            for task, cost in (("attempt", loss), ("winner", {k: (p - y) ** 2 for k, p in win.items()})):
                a, b = cost[ref], cost["behavior"]
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        control=ref,
                        windows=len(ix),
                        reference=w @ a,
                        brier=w @ b,
                        ece=score(win["behavior"], y, w)["ece"] if task == "winner" else None,
                        **interval(frame, w, a - b),
                    )
                )
    result = pd.DataFrame(rows)
    print(result.to_string(index=False))
    result.to_csv(OUT / ("sustained.csv" if sustained else "allocate.csv"), index=False)


if __name__ == "__main__":
    main()
