"""At the first sampled pose after a kill, forecast every living rival's
chance of the return gun kill. The no-response outcome stays in sample."""

import numpy as np
import pandas as pd
from crocoiteeuclaseduelistscore16 import score, units
from crocoiteeuclaseechoexposure16 import GRID, OUT, RAW, RAY, development, extract, sample
from crocoiteeuclaseechotrade16 import g
from scipy.special import expit


def fit(x, y, train, test):
    # Independent Bernoulli ridge. No normalization on held actors.
    w = np.zeros(x.shape[1])
    penalty = np.eye(len(w)) * 3
    penalty[0, 0] = 0
    a, b = x[train], y[train]
    assert 0 < b.sum() < len(b)
    for _ in range(20):
        p = expit(a @ w)
        h = a.T @ (a * (p * (1 - p))[:, None]) + penalty
        grad = a.T @ (p - b) + penalty @ w
        step = np.linalg.solve(h, grad)
        w -= step
        if np.linalg.norm(step) < 1e-7:
            break
    assert np.linalg.norm(step) < 1e-6
    return expit(x[test] @ w)


def main():
    rows = []
    alerts = []
    z = sample()
    d = development()[0]
    with np.load(GRID) as b, np.load(RAW) as a, np.load(RAY) as r, np.load(OUT / "popfire-local.npz") as e:
        q, u, _, h, _, rivals, now, _, _, trade, who, first, f = extract(z, b, a, r, e)
        ix = np.flatnonzero(first & f["alive"] & rivals.any(1))
        row, v = np.where(rivals[ix])
        m = ix[row]
        i = b["s"][q[ix]]
        y = trade[m] & (v == who[m])
        assert y.sum() == trade[ix].sum()
        x = a["x"]
        gaze = r["gaze"]

        def measures(time):
            pose = x[q[m], time, v]
            enemy = x[q[m], time, u[m]]
            dist = np.linalg.norm(pose[:, :3] - enemy[:, :3], axis=1)
            angle = gaze[q[m], time, v, u[m]]
            seen = r["seen"][q[m], time, v, u[m]]
            return dist, angle, seen

        dist, angle, seen = measures(h[m])
        old, prior, last = measures(h[m] - 1)
        alt = np.arange(len(v))
        for j in range(len(ix)):
            it = np.flatnonzero(row == j)
            alt[it] = np.roll(it, 1)
        base = np.c_[np.ones(len(m)), rivals[m].sum(1) / 5]
        near = np.c_[base, np.log1p(dist / 300)]
        aim = np.c_[near, np.log1p(angle / 10)]
        full = np.c_[aim, seen]
        change = np.c_[((old - dist) / 30).clip(-2, 2), ((prior - angle) / 20).clip(-2, 2)]
        features = dict(
            base=base,
            near=near,
            aim=aim,
            full=full,
            wrong=np.c_[near, np.log1p(angle[alt] / 10), seen[alt]],
            prior=np.c_[base, np.log1p(old / 300), np.log1p(prior / 10), last],
            move=np.c_[full, change],
            rotated=np.c_[full, change[alt]],
        )
        meta = dict(r=z["r"][b["s"]])
        plan = units(meta, q[ix], dict(all=ix >= 0, hidden=~now[ix].any(1)))
        known = units(meta, q[ix], dict(reply=trade[ix]))
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            costs = {}
            rank = {}
            for name, values in features.items():
                pred = np.full(len(v), np.nan)
                for left, right in zip(tr[:, i[row]], te[:, i[row]], strict=True):
                    assert not np.any(left & right)
                    pred[right] = fit(values, y, left, right)
                assert np.isfinite(pred).all()
                anyreply = np.bincount(row, pred).clip(max=1)
                per = np.bincount(row, (pred - y) ** 2)
                costs[name] = np.c_[per, (anyreply - trade[ix]) ** 2]
                top = np.zeros(len(ix))
                np.maximum.at(top, row, pred)
                best = pred == top[row]
                rank[name] = (1 - np.bincount(row, best & y) / np.bincount(row, best))[:, None]
                if name in ("move", "full", "near"):
                    lead = f["reply"][ix] - ((-b["kill"][ix]) % 8)
                    assert (lead[trade[ix]] > 0).all()
                    for cut in (0.2, 0.35, 0.5, 0.65):
                        flag = anyreply >= cut
                        if not flag.any():
                            continue
                        correct = flag & trade[ix]
                        alerts.append(
                            dict(
                                split=split,
                                model=name,
                                cut=cut,
                                n=len(ix),
                                alerts=flag.sum(),
                                coverage=flag.mean(),
                                hits=correct.sum(),
                                forecast=anyreply[flag].mean(),
                                observed=trade[ix][flag].mean(),
                                misses=flag.sum() - correct.sum(),
                                identity=np.sum((1 - rank[name][:, 0])[correct]),
                                median_lead_s=np.median(lead[correct]) / 64 if correct.any() else np.nan,
                                lead_half=(correct & (lead > 32)).sum(),
                            )
                        )
            for ref in ("near", "full", "move"):
                score(rows, d, plan, split, "response", costs, ["responder", "reply"], ref)
                score(rows, d, known, split, "identity", rank, ["error"], ref)
    pd.DataFrame(alerts).to_csv(OUT / "crocoiteeuclaseechoalerts.csv", index=False, float_format="%.10f")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseechohazard.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
