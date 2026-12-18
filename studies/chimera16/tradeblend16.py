"""Integrate projected two-second trade risk into first-loss winner forecasts."""

import numpy as np
import pandas as pd
from fallvalue16 import value_inputs
from firstrike16 import I
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, score, weights
from pathtrade16 import C, truth
from sklearn.linear_model import LogisticRegression


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    w = weights(dev)
    y = d.win.to_numpy()
    valid, r, e, state, extra = value_inputs(d, h)
    live = h[:, -1, :, 5] > 0
    a, b, label = truth(valid, valid[..., None] & live[:, C])
    np.testing.assert_array_equal(a, r)
    np.testing.assert_array_equal(b, e)
    sign = np.where(I < 5, 1.0, -1.0)
    features = np.concatenate(
        [
            np.broadcast_to(state[:, None], (len(d), 50, state.shape[1])),
            np.dstack([extra, extra * sign[None, :, None]]),
        ],
        2,
    )
    trade = label[r, e, :4].sum(1)
    rows = []
    for split in ("teams", "maps"):
        data = np.load(OUT / f"fallcredit-{split}-local.npz")
        v = np.full((n, 50, 2), np.nan)
        for _, _, tr, te in folds(d, split == "maps"):
            train = np.isin(r, tr)
            x = features[r[train], e[train]]
            indicator = trade[train] * sign[e[train]]
            model = LogisticRegression(C=0.25, max_iter=400).fit(np.column_stack([x, indicator]), y[r[train]])
            for kind in (0, 1):
                test = np.column_stack([features[te].reshape(-1, x.shape[1]), np.tile(sign * kind, len(te))])
                v[te, :, kind] = model.predict_proba(test)[:, 1].reshape(-1, 50)
        assert np.isfinite(v).all()
        joint = data["joint"].reshape(n, 50)
        centered = joint - data["uniform"].reshape(n, 50)
        np.testing.assert_allclose(
            np.clip(data["base"] + (centered * data["value"]).sum(1), 0, 1), data["pred"], atol=1e-10
        )
        reply = np.load(OUT / f"pathtrade-{split}-local.npz")
        effect = v[:, :, 1] - v[:, :, 0]
        conditional = {key: v[:, :, 0] + reply[key].sum(2) * effect for key in reply.files}
        conditional["incumbent"] = data["value"]
        for change, mass in [("centered", centered), ("joint", joint)]:
            raw = data["base"] + (centered * data["value"]).sum(1)
            forecast = {k: np.clip(raw + ((q - data["value"]) * mass).sum(1), 0, 1) for k, q in conditional.items()}
            risk = forecast["forward"]
            for key, z in forecast.items():
                if key == "forward":
                    continue
                rows.append(
                    dict(
                        split=split,
                        change=change,
                        control=key,
                        brier=score(risk, y[:n], w)["brier"],
                        reference=w @ ((z - y[:n]) ** 2),
                        ece=score(risk, y[:n], w)["ece"],
                        **interval(dev, w, (z - y[:n]) ** 2 - (risk - y[:n]) ** 2),
                    )
                )
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    t.to_csv(OUT / "tradeblend.csv", index=False)


if __name__ == "__main__":
    main()
