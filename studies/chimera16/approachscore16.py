"""Compare hypothetical route coverage against straight-line and reassigned exposure."""

import numpy as np
import pandas as pd
from allocate16 import design, fit, predict
from firstrike16 import I, J, labels
from gunrace16 import outcomes
from gunvalue16 import values
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, score, weights
from social16 import peer_index


def defuse(d, h, data, n):
    keep, live, _, _, feat = design(h)
    ix = data["ix"]
    t = np.load(OUT / "defusestart-local.npy")
    first = np.where(t > 0, t, 999).min(1)
    target = np.column_stack([t == first[:, None], first == 999]).astype(float)
    target /= target.sum(1, keepdims=True)
    guard = np.load(OUT / "guardray-local.npz")["possible"][ix, -1, :, 0].sum(1)
    length = data["length"]
    base = np.dstack([feat["behavior"][ix], length / 1500, np.broadcast_to(guard[:, None], length.shape)])
    perm = peer_index(h[ix, -1, :, 5] > 0)[:, 5:] - 5
    features = {"base": base}
    for key, m in [("route", 0), ("straight", 1), ("swapCT", 0)]:
        extra = np.concatenate([data[name][:, :, :, m].sum(1) for name in ("rays", "possible", "aim")], 2)
        if key == "swapCT":
            extra = np.take_along_axis(extra, perm[..., None], 1)
        features[key] = np.dstack([base, extra])
    sel = keep[ix] & (ix < n)
    for split in ("maps", "teams"):
        loss = {}
        for key, z in features.items():
            q = np.full((len(ix), 6), np.nan)
            for _, _, tr, te in folds(d, split == "maps"):
                a = np.isin(ix, tr) & keep[ix]
                b = np.isin(ix, te) & keep[ix]
                if b.any():
                    q[b] = predict(z[b], live[ix[b]], fit(z[a], live[ix[a]], target[ix[a]]))
            loss[key] = ((q[sel] - target[ix[sel]]) ** 2).sum(1)
        yield split, ix[sel], loss


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    data = np.load(OUT / "approachray-local.npz")
    ix = data["ix"]
    ix = ix[ix < n]
    live = h[:, -1, :, 5] > 0
    valid = live[:, I] & live[:, J]
    target = labels(valid, 192)[ix]
    full = outcomes(valid, 192)
    rows = []

    def record(split, task, index, loss, p=None):
        frame = dev.iloc[index]
        w = weights(frame)
        for key, ref in loss.items():
            if key == "route":
                continue
            rows.append(
                dict(
                    split=split,
                    task=task,
                    control=key,
                    windows=len(frame),
                    brier=w @ loss["route"],
                    reference=w @ ref,
                    ece=score(p, frame.win.to_numpy(), w)["ece"] if p is not None else np.nan,
                    **interval(frame, w, ref - loss["route"]),
                )
            )

    for split, index, loss in defuse(d, h, data, n):
        record(split, "defuse", index, loss)
    for split in ("maps", "teams"):
        z = dict(np.load(OUT / f"approachhit-{split}-local.npz"))
        inc = np.load(OUT / f"fallcredit-{split}-local.npz")["pred"]
        v = values(d, h, valid, full, split, n)[ix]
        q = np.load(OUT / f"gunearly-{split}-local.npz")["hidden"][ix, :100].reshape(len(ix), 50, 2)
        effect = (v * q / q.sum(2, keepdims=True).clip(min=1e-30)).sum(2) - inc[ix, None]
        record(split, "damage", ix, {k: ((p - target) ** 2).sum(1) for k, p in z.items()})
        out = {}
        for key, p in z.items():
            out[key] = inc.copy()
            out[key][ix] = np.clip(inc[ix] + ((p[:, :50] - z["base"][:, :50]) * effect).sum(1), 0, 1)
        for task, index in [("postplant", ix), ("all", np.arange(n))]:
            record(
                split,
                task,
                index,
                {k: (p[index] - dev.win.to_numpy()[index]) ** 2 for k, p in out.items()},
                out["route"][index],
            )
    t = pd.DataFrame(rows)
    print(t[t.split == "maps"].to_string(index=False))
    t.to_csv(OUT / "approachscore.csv", index=False)


if __name__ == "__main__":
    main()
