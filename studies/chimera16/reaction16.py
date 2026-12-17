"""Opening damage to first elimination, split by instant versus delayed outcomes."""

import numpy as np
import pandas as pd
from convert16 import I, J, design, interval, outcomes, score, weights
from gazeedge16 import attention
from history16 import OUT, development, folds, load_forecasts
from sklearn.linear_model import LogisticRegression
from visionconvert16 import extra


def main():
    d, h, _, _ = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    valid, features = design(h)
    base = features["social"]
    del features
    mass, target = outcomes(valid, 320)
    data = np.load(OUT / "outcomes-local.npz")
    instant = (target == 1) & (data["when"][:, J] == data["damage"][:, I, J])
    target[instant] = 3
    r, e = np.where(mass)
    direct, support = extra(h)
    focus, peer = attention(h)
    y = dev.win.to_numpy()
    w = weights(dev)
    hit = mass[:n].sum(1) > 0
    wh = weights(dev[hit])
    truth = np.eye(4)[target[:n][hit]]
    obs = np.column_stack([mass[:n], 1 - mass[:n].sum(1)])
    rows = []
    for split in ("teams", "maps"):
        q = dict(np.load(OUT / f"gazeedge-{split}-local.npz"))
        q["sight"] = np.load(OUT / f"longhit-{split}-local.npz")["both"]
        raw = np.load(OUT / f"full-{split}-events.npz")["person"].astype(float)
        effect = (raw[..., 23] - raw[:, :, 0, 24, None]).mean(0)
        old = np.load(OUT / f"order-{split}-local.npz")
        losses = {}
        damage = {}
        forecasts = {}
        values = {}
        for name, cols in (("sight", []), ("peer", [peer]), ("focus", [focus])):
            x = np.concatenate([base, direct, support, *cols], -1)
            z = np.full((n, 50, 4), np.nan)
            for _, _, tr, te in folds(d, split == "maps"):
                ok = np.isin(r, tr)
                a, b = r[ok], e[ok]
                assert not np.isin(a, te).any()
                model = LogisticRegression(C=0.3, max_iter=300).fit(x[a, b], target[a, b], sample_weight=mass[a, b])
                np.testing.assert_array_equal(model.classes_, np.arange(4))
                z[te] = model.predict_proba(x[te].reshape(-1, x.shape[-1])).reshape(-1, 50, 4)
            np.testing.assert_allclose(z.sum(-1), 1, atol=1e-8)
            np.testing.assert_allclose(q[name].sum(-1), 1, atol=1e-6)
            damage[name] = ((q[name] - obs) ** 2).sum(1)
            losses[name] = (mass[:n][hit] * ((z[hit] - truth) ** 2).sum(-1)).sum(1)
            values[name] = (z[..., 1] + z[..., 3]) * effect[:, J] + z[..., 2] * effect[:, I]
            change = q[name][:, :-1] * values[name] - q["sight"][:, :-1] * values["sight"]
            forecasts[name] = np.clip(old["behavior"] + change.sum(1), 0, 1)
            if name == "focus":
                np.savez(OUT / f"reaction-{split}-local.npz", change=change, conditional=z)
                for key, delta in dict(
                    pair=(q[name][:, :-1] - q["sight"][:, :-1]) * values["sight"],
                    conversion=q["sight"][:, :-1] * (values[name] - values["sight"]),
                ).items():
                    forecasts[key] = np.clip(old["behavior"] + delta.sum(1), 0, 1)
        forecasts["inc"] = old["inc"]
        for task, frame, wt, loss in (
            ("damage", dev, w, damage),
            ("conditional", dev[hit], wh, losses),
            ("winner", dev, w, {k: (p - y) ** 2 for k, p in forecasts.items()}),
        ):
            for key, ref in [
                ("focus", "sight"),
                ("focus", "peer"),
                ("focus", "inc"),
                ("pair", "sight"),
                ("conversion", "sight"),
            ]:
                if ref not in loss or key not in loss:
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
    t.to_csv(OUT / "reaction.csv", index=False)


if __name__ == "__main__":
    main()
