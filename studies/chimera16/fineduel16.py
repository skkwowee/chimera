"""Use pre-cutoff 8 Hz movement to predict which member of a pair gets the first kill."""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, score, weights
from replyduel16 import I, J, build, labels, peer_index
from sklearn.linear_model import LogisticRegression


def features(h):
    z = np.load(OUT / "finepose-local.npy", mmap_mode="r")
    valid = (z[..., 5] > 0).all(1)
    live = h[:, -1, :, 5] > 0
    assert (valid <= live).all()
    a, b = I[:25], J[:25]
    peer = peer_index(live)
    steps = np.diff(z[..., :2], axis=1) / 31.25

    def motion(v):
        speed = np.linalg.norm(v, axis=-1)
        s = speed[:, -1]
        old = speed[:, -3]
        stop = (s < 0.18) & (old > 0.45)
        dot = (v[:, -1] * v[:, -3]).sum(2)
        reverse = (dot < -0.5 * s * old) & (s > 0.2) & (old > 0.2)
        wasted = speed[:, -4:].mean(1) - np.linalg.norm(v[:, -4:].mean(1), axis=-1)
        return np.stack([s, old, stop, reverse, wasted, (old - s).clip(0, 1)], 2).clip(0, 1.5) * valid[..., None]

    now = motion(steps)
    prior = motion(steps[:, :-8])
    r = np.arange(len(z))[:, None]
    x = build(h)["duel"]

    def add(v):
        return np.dstack([x, v[:, a] - v[:, b]])

    paired = now[r, peer]
    fire = np.load(OUT / "fireclock-local.npz")["counts"][:, 2] > 0
    step = np.load(OUT / "demosound-local.npz")["events"][:, -2, :, 1]

    def response(i, j):
        pos = z[:, -5, i, :3] + (z[:, -9, i, :3] - z[:, -5, i, :3]) * step[:, j, 1:2] / 32
        reach = (step[:, j, 0] > 0) & (np.linalg.norm(pos - step[:, j, 3:], axis=2) <= step[:, j, 2])
        dist = np.linalg.norm(z[:, -5, j, :3] - z[:, -5, i, :3], axis=2)
        return np.stack([reach, fire[:, j] * np.exp(-dist / 1200)], axis=2)

    p, q = response(a, b), response(b, a)
    cues = np.dstack([add(now), p - q])

    def bind(v):
        return np.dstack([cues, *[v[:, a] * p[:, :, i : i + 1] - v[:, b] * q[:, :, i : i + 1] for i in (0, 1)]])

    print("missing living", int((live & ~valid).sum()), "of", live.sum(), flush=True)
    return dict(
        base=x, fine=add(now), peer=add(paired), prior=add(prior), cue=cues, response=bind(now), earlier=bind(prior)
    )


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    fields = features(h)
    y = labels(h[:, -1, :, 5] > 0)[0]
    rev = J[:25] * 5 + I[:25]
    pair = y[:, :25] | y[:, rev]
    active = pair.any(1)
    idx = np.flatnonzero(active[:n])
    col = pair.argmax(1)
    t = y[:, :25].any(1).astype(float)
    rows = []
    for split in ("teams", "maps"):
        old = np.load(OUT / f"replyduel-{split}-local.npz")
        mass = old["duel"][:, :25] + old["duel"][:, rev]
        value = old["value"][:, 1] - old["value"][:, 2]
        ref = np.load(OUT / f"forkmix-{split}-local.npz")["both"]
        pred = {k: np.full((n, 25), np.nan) for k in fields}
        for _, _, tr, te in folds(d, split == "maps"):
            train = tr[active[tr]]
            if not len(te):
                continue
            for k, x in fields.items():
                reg = LogisticRegression(C=0.25, max_iter=300).fit(x[train, col[train]], t[train])
                pred[k][te] = reg.predict_proba(x[te].reshape(-1, x.shape[-1]))[:, 1].reshape(-1, 25)
        np.testing.assert_allclose(mass * pred["base"], old["duel"][:, :25], atol=1e-6)
        for model, control in [
            ("fine", "base"),
            ("fine", "peer"),
            ("fine", "prior"),
            ("response", "cue"),
            ("response", "earlier"),
            ("response", "base"),
        ]:
            u, v = pred[control], pred[model]
            delta = (mass * (v - u)).sum(1) * value
            for task, f, target, p, q in (
                ("pair", dev.iloc[idx], t[idx], u[idx, col[idx]], v[idx, col[idx]]),
                ("win", dev, dev.win.to_numpy(), ref, (ref + 0.5 * delta).clip(0, 1)),
            ):
                w = weights(f)
                loss = (p - target) ** 2
                new = (q - target) ** 2
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        model=model,
                        control=control,
                        n=len(f),
                        baseline=w @ loss,
                        brier=w @ new,
                        ece=score(q, target, w)["ece"],
                        **interval(f, w, loss - new),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "fineduel.csv", index=False)


if __name__ == "__main__":
    main()
