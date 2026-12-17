"""Test whether potential sight changes conversion of predicted opening damage."""

import numpy as np
import pandas as pd
from convert16 import I, J, LogisticRegression, design, interval, outcomes, peer_index, score, weights
from history16 import OUT, development, folds, load_forecasts
from perception16 import channels


def extra(h):
    info = channels(h, True)
    opp = np.arange(10) // 5
    v = info["unimpaired"] & (opp[:, None] != opp)
    direct = []
    support = []
    for a, b in ((I, J), (J, I)):
        direct.extend([info["available"][:, -1, a, b], info["clear"][:, -1, a, b], info["flash"][:, -1, a].clip(0, 2)])
        for k in (-2, -1):
            x = v[:, k]
            seen = x[:, a, b]
            direct.append(seen)
            support.extend([x.sum(1)[:, b] - seen, x.sum(2)[:, a] - seen])
        direct.append(v[:, -1, a, b] & ~v[:, -1, b, a])
    return np.stack(direct, -1).astype("f"), np.stack(support, -1).astype("f")


def main():
    d, h, _, _ = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    valid, features = design(h)
    base = features["social"]
    del features
    mass, target = outcomes(valid)
    r, e = np.where(mass)
    direct, support = extra(h)
    idx = peer_index(h[:, -1, :, 5] > 0)
    order = idx[:, I] * 5 + idx[:, J] % 5
    np.testing.assert_array_equal(valid, np.take_along_axis(valid, order, 1))
    control = np.take_along_axis(support, order[..., None], 1)
    y = dev.win.to_numpy()
    w = weights(dev)
    hit = mass[:n].sum(1) > 0
    wh = weights(dev[hit])
    truth = np.eye(3)[target[:n][hit]]
    rows = []
    for split in ("teams", "maps"):
        q = np.load(OUT / f"obscure-{split}-local.npz")["both"][:, :-1]
        raw = np.load(OUT / f"full-{split}-events.npz")["person"].astype(float)
        effect = (raw[..., 23] - raw[:, :, 0, 24, None]).mean(0)
        old = np.load(OUT / f"order-{split}-local.npz")
        prior = np.load(OUT / f"conversion-{split}-local.npz")["social"]
        losses = {}
        forecasts = {}
        for name, cols in (
            ("social", []),
            ("sight", [direct]),
            ("rotated", [direct, control]),
            ("support", [direct, support]),
        ):
            z = prior.copy()
            if cols:
                x = np.concatenate([base, *cols], -1)
                z.fill(np.nan)
                for _, _, tr, te in folds(d, split == "maps"):
                    ok = np.isin(r, tr)
                    a, b = r[ok], e[ok]
                    assert not np.isin(a, te).any()
                    model = LogisticRegression(C=0.3, max_iter=200).fit(x[a, b], target[a, b], sample_weight=mass[a, b])
                    z[te] = model.predict_proba(x[te].reshape(-1, x.shape[-1])).reshape(-1, 50, 3)
            np.testing.assert_allclose(z.sum(-1), 1, atol=1e-8)
            losses[name] = (mass[:n][hit] * ((z[hit] - truth) ** 2).sum(-1)).sum(1)
            diff = z - prior
            change = q * (diff[..., 1] * effect[:, J] + diff[..., 2] * effect[:, I])
            forecasts[name] = np.clip(old["behavior"] + change.sum(1), 0, 1)
            if name == "support":
                np.save(OUT / f"visionchange-{split}-local.npy", change)
        forecasts["inc"] = old["inc"]
        for task, frame, wt, loss in (
            ("conditional", dev[hit], wh, losses),
            ("winner", dev, w, {k: (p - y) ** 2 for k, p in forecasts.items()}),
        ):
            for key, ref in [
                ("sight", "social"),
                ("support", "social"),
                ("support", "sight"),
                ("support", "rotated"),
                ("support", "inc"),
            ]:
                if ref not in loss:
                    continue
                a, b = loss[ref], loss[key]
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        recipe=key,
                        control=ref,
                        windows=len(frame),
                        reference=wt @ a,
                        brier=wt @ b,
                        ece=score(forecasts[key], y, w)["ece"] if task == "winner" else None,
                        **interval(frame, wt, a - b),
                    )
                )
    t = pd.DataFrame(rows)
    np.testing.assert_allclose(t.reference - t.brier, t.gain)
    print(t.round(7).to_string(index=False))
    t.to_csv(OUT / "visionconvert.csv", index=False)


if __name__ == "__main__":
    main()
