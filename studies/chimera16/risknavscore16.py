"""Test route corrections after doubling navigation cost in potentially visible areas."""

import numpy as np
import pandas as pd
from escapescore16 import health
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, score, sequence, weights
from retakeintent16 import design
from routescore16 import forecast
from sklearn.linear_model import LogisticRegression
from social16 import peer_index


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    ix, x = design(h, True)
    data = np.load(OUT / "risknav-local.npz")
    route = np.load(OUT / "approachray-local.npz")
    np.testing.assert_array_equal(data["ix"], route["ix"])
    sel = np.searchsorted(data["ix"], ix)
    np.testing.assert_array_equal(data["ix"][sel], ix)
    cost = data["cost"][sel]
    dist = route["length"][sel]
    live = h[ix, -1, :, 5] > 0
    ct = live[:, 5:]
    names = ["geometry", "sight", "turned", "recent", "other", "fixed"]
    variants = {k: x[k] for k in ("team", "state")}
    perm = peer_index(live)[:, 5:] - 5
    alt = np.take_along_axis(cost[:, :, 1], perm, 1)
    np.testing.assert_allclose(alt.sum(1), cost[:, :, 1].sum(1))
    for key, c in zip(names + ["peer"], [*cost.transpose(2, 0, 1), alt], strict=True):
        v = dist + c
        z = x["state"].copy()
        z[:, 4] = -np.where(ct, v, np.inf).min(1) / 1000
        z[:, 5] = (v * ct).sum(1) / ct.sum(1) / 1000
        z[:, 6] = (np.exp(-v / 500) * ct).sum(1) / ct.sum(1)
        variants[key] = z
    test = ix[ix < n]
    exposed = test[cost[ix < n, :, 1].max(1) > 1]
    detour = test[(cost[ix < n, :, 5] - cost[ix < n, :, 1]).max(1) > 1]
    print(len(test), len(exposed), len(detour))
    rows = []
    for split in ("maps", "teams"):
        pred = {"hp": forecast(split, {"hp": health(split)}, np.arange(n), np.eye(8)[sequence()[:n]])[0]["hp"]}
        raw = {k: np.full(n, np.nan) for k in variants}
        for _, _, tr, te in folds(d, split == "maps"):
            a = np.isin(ix, tr)
            b = np.isin(ix, te)
            if not b.any():
                continue
            assert not np.intersect1d(tr, te).size
            for k, f in variants.items():
                model = LogisticRegression(C=0.5, max_iter=500).fit(f[a], d.win.to_numpy()[ix[a]])
                raw[k][ix[b]] = model.predict_proba(f[b])[:, 1]
        for k, v in raw.items():
            assert np.isfinite(v[test]).all()
            if k == "team":
                continue
            pred[k] = pred["hp"].copy()
            pred[k][test] = np.clip(pred[k][test] + 0.5 * (v[test] - raw["team"][test]), 0, 1)
        ref = pd.read_csv(OUT / "retakebroad.csv")
        expected = ref[
            (ref.split == split) & (ref.scope == "all") & (ref.control == "hp") & (ref.model == "delta_state")
        ].brier.item()
        np.testing.assert_allclose(
            weights(dev) @ ((pred["state"] - dev.win.to_numpy()) ** 2), expected, atol=1e-10, rtol=0
        )
        for group, idx in [
            ("all", np.arange(n)),
            ("post", test),
            ("exposed", exposed),
            ("detour", detour),
            ("outside_nuke", test[dev.iloc[test]["map"].to_numpy() != "nuke"]),
        ]:
            frame = dev.iloc[idx]
            w = weights(frame)
            y = frame.win.to_numpy()
            for a, b in [("hp", "state"), ("hp", "sight"), ("state", "recent"), ("state", "other")] + [
                (k, "sight") for k in ("state", "geometry", "turned", "fixed", "peer", "recent", "other")
            ]:
                u = pred[a][idx]
                v = pred[b][idx]
                rows.append(
                    dict(
                        split=split,
                        group=group,
                        windows=len(idx),
                        control=a,
                        model=b,
                        reference=w @ ((u - y) ** 2),
                        brier=w @ ((v - y) ** 2),
                        ece=score(v, y, w)["ece"],
                        **interval(frame, w, (u - y) ** 2 - (v - y) ** 2),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "risknavscore.csv", index=False)


if __name__ == "__main__":
    main()
