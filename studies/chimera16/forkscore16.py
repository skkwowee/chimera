"""Two previously observed objective regions. Predict a plant within ten seconds and round winner."""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from navscore16 import correction, health
from order16 import interval, score, sequence, weights
from plantvalue16 import future_plant
from routescore16 import forecast
from sklearn.linear_model import LogisticRegression
from social16 import peer_index


def build(d, h):
    z = np.load(OUT / "forkpath-local.npz")
    ix = np.flatnonzero(z["source"] > 0)
    assert (z["source"][ix] < d["round"].to_numpy()[ix]).all()
    dist = z["dist"][ix]
    x = h[ix, -1]
    live = x[:, :, 5] > 0
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[ix, -1, :5, 0]
    c = inv.argmax(1)
    r = np.arange(len(ix))
    assert live[r, c].all() and (inv.sum(1) == 1).all() and not x[:, 0, 13].any()
    zone = np.load(OUT / "zones-local.npy", mmap_mode="r")[ix, -1]
    clock = d.seconds.to_numpy()[ix] / 100
    seen = np.load(OUT / "pastview-local.npz")["possible"][ix, -5:-2, 5:, :5].any(1)
    spotted = seen.any(1)
    carrier_seen = spotted[r, c]
    seen[r, :, c] = False
    extra = seen.any(2) & live[:, 5:]
    team = [clock, clock**2, zone[r, c], carrier_seen, extra.sum(1), x[r, c, 5] / 100]
    for sl in (slice(0, 5), slice(5, 10)):
        team.extend([live[:, sl].sum(1), zone[:, sl].sum(1)])
        for j, scale in [(5, 100), (6, 100), (7, 5000)]:
            team.append((x[:, sl, j] * live[:, sl]).sum(1) / scale)
    base = np.column_stack(team)
    peer = peer_index(live)
    choices = {}

    def recipe(channel, carrier, mirror=False, mode="full", rotate=False):
        length = dist[..., channel]
        order = length[r, :, -1, carrier].argsort(1)
        a = length[r[:, None], order].copy()
        if mirror:
            a[:, :, :, 5:] = a[:, ::-1, :, 5:].copy()
        v = a[:, :, 2]
        proximity = np.exp(-v / 700) * live[:, None, :]
        fields = [base]
        for k in range(2):
            t = proximity[:, k, :5]
            ct = proximity[:, k, 5:]
            bomb = v[r, k, carrier]
            fields.extend([bomb / 2000, t[r, carrier], t.sum(1), t.max(1)])
            if mode == "carrier":
                continue
            first = np.where(live[:, 5:], v[:, k, 5:], np.inf).min(1)
            fields.extend([ct.sum(1), ct.max(1), (first - bomb).clip(-1500, 1500) / 1000, t.sum(1) * ct.sum(1) / 5])
            if mode == "position":
                continue
            move = (a[:, k, 0] - v[:, k]).clip(-500, 500) / 500 * live
            fields.extend([move[r, carrier], move[:, :5].sum(1), move[:, 5:].sum(1), (move[:, 5:] * ct).sum(1)])
            if mode == "full":
                obs = np.take_along_axis(extra, peer[:, 5:] - 5, 1) if rotate else extra
                fields.extend([(move[:, 5:] * obs).sum(1), (move[:, 5:] * obs).sum(1) * ~carrier_seen])
        return np.column_stack(fields)

    choices["base"] = base
    choices["carrier"] = recipe(0, c, mode="carrier")
    choices["position"] = recipe(0, c, mode="position")
    choices["motion"] = recipe(0, c, mode="motion")
    choices["actual"] = recipe(0, c)
    choices["direct"] = recipe(1, c)
    choices["mirror"] = recipe(0, c, mirror=True)
    choices["peer"] = recipe(0, peer[r, c])
    choices["observer"] = recipe(0, c, rotate=True)
    return ix, choices


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    ix, x = build(d, h)
    test = ix[ix < n]
    rows = []
    plant = np.load(OUT / "objective-labels-local.npy")[:, :, 0].any(1) | future_plant(d).astype(bool)
    for split in ("teams", "maps"):
        base = forecast(split, {"hp": health(split)}, np.arange(n), np.eye(8)[sequence()[:n]])[0]["hp"]
        post = np.load(OUT / f"navvictim-{split}-local.npz")["ix"]
        assert not np.intersect1d(test, post).size
        base[post] = np.clip(base[post] + correction(d, h, split, post), 0, 1)
        for task, y in [("plant", plant), ("winner", d.win.to_numpy())]:
            pred = {k: np.full(len(test), np.nan) for k in x}
            for _, _, tr, te in folds(d, split == "maps"):
                a = np.isin(ix, tr)
                b = np.flatnonzero(np.isin(ix, te))
                if not len(b):
                    continue
                assert not np.intersect1d(tr, te).size
                for key, v in x.items():
                    model = LogisticRegression(C=0.25, max_iter=500).fit(v[a], y[ix[a]])
                    pred[key][b] = model.predict_proba(v[b])[:, 1]
            assert all(np.isfinite(v).all() for v in pred.values())
            for scope in [task, "delta"] if task == "winner" else [task]:
                p = pred
                idx = test
                if scope == "delta":
                    idx = np.arange(n)
                    p = {k: base.copy() for k in pred}
                    for k, v in pred.items():
                        p[k][test] = np.clip(base[test] + 0.5 * (v - pred["base"]), 0, 1)
                f = dev.iloc[idx]
                w = weights(f)
                target = y[idx].astype(float)
                for a, b in [("base", "carrier"), ("carrier", "position"), ("position", "motion")] + [
                    (k, "actual") for k in ("base", "motion", "direct", "mirror", "peer", "observer")
                ]:
                    u = (p[a] - target) ** 2
                    v = (p[b] - target) ** 2
                    rows.append(
                        dict(
                            split=split,
                            task=scope,
                            windows=len(f),
                            control=a,
                            model=b,
                            reference=w @ u,
                            brier=w @ v,
                            ece=score(p[b], target, w)["ece"],
                            **interval(f, w, u - v),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "forkscore.csv", index=False)


if __name__ == "__main__":
    main()
