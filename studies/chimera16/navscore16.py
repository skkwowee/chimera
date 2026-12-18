"""Keep CT-first mass fixed and change defender identity only."""

import numpy as np
import pandas as pd
from escapescore16 import GROUP, health
from history16 import OUT, development, folds, load_forecasts
from navvictim16 import labels
from order16 import interval, score, sequence, weights
from retakeintent16 import design
from routescore16 import forecast
from sklearn.linear_model import LogisticRegression


def correction(d, h, split, idx):
    ix, x = design(h, True)
    np.testing.assert_array_equal(ix[: len(idx)], idx)
    change = np.full(len(idx), np.nan)
    for _, _, tr, te in folds(d, split == "maps"):
        a = np.isin(ix, tr)
        b = np.flatnonzero(np.isin(ix, te))
        if not len(b):
            continue
        assert not np.intersect1d(tr, te).size
        pair = []
        for k in ("state", "team"):
            model = LogisticRegression(C=0.5, max_iter=500).fit(x[k][a], d.win.to_numpy()[ix[a]])
            pair.append(model.predict_proba(x[k][b])[:, 1])
        change[b] = 0.5 * (pair[0] - pair[1])
    assert np.isfinite(change).all()
    return change


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    d, h, _, _ = development()
    rows = []
    for split in ("teams", "maps"):
        data = dict(np.load(OUT / f"navvictim-{split}-local.npz"))
        ix = data.pop("ix")
        frame = dev.iloc[ix].reset_index(drop=True)
        first = (frame.seconds == frame.groupby(["series", "demo", "round"]).seconds.transform("min")).to_numpy()
        live = h[ix, -1, 5:, 5] > 0
        y = labels(ix)
        resolved = (y[:, 5] == 0) & (live.sum(1) > 1)
        q = health(split)
        mass = q[ix][:, GROUP[1]].sum(1)
        f = np.load(OUT / f"fallcredit-{split}-local.npz")
        joint = f["joint"][ix, 0]
        margin = joint.sum(1)
        share = margin / margin.sum(1, keepdims=True)
        cond = joint / margin[:, None, :].clip(min=1e-30)
        np.testing.assert_allclose(cond.sum(1), live, atol=1e-7)
        value = (cond * f["value"][ix, :25].reshape(-1, 5, 5)).sum(1)
        data["inc"] = np.c_[mass[:, None] * share, 1 - mass]
        base = forecast(split, {"hp": q}, np.arange(n), np.eye(8)[sequence()[:n]])[0]["hp"][ix]
        shift = correction(d, h, split, ix)
        for k in ("actual", "peer", "turned", "fixed"):
            ratio = data[k][:, :5] / data["short"][:, :5].clip(min=1e-20)
            adj_share = share * ratio
            adj_share /= adj_share.sum(1, keepdims=True)
            data["delta_" + k] = np.c_[mass[:, None] * adj_share, 1 - mass]
        data["half_uniform"] = np.c_[mass[:, None] * (share + live / live.sum(1, keepdims=True)) / 2, 1 - mass]
        probs = {}
        shares = {}
        for k, v in data.items():
            s = v[:, :5] * live
            s /= s.sum(1, keepdims=True)
            shares[k] = s
            adj = mass * ((s - share) * value).sum(1)
            np.testing.assert_allclose(adj[live.sum(1) == 1], 0, atol=1e-10)
            probs[k] = np.clip(np.clip(base + adj, 0, 1) + shift, 0, 1)
        np.testing.assert_allclose(probs["inc"], np.clip(base + shift, 0, 1), atol=1e-12)
        expected = pd.read_csv(OUT / "retakebroad.csv")
        ref = expected[
            (expected.split == split)
            & (expected.scope == "post")
            & (expected.control == "hp")
            & (expected.model == "delta_state")
        ]
        np.testing.assert_allclose(
            weights(frame) @ ((probs["inc"] - frame.win.to_numpy()) ** 2), ref.brier.item(), atol=1e-10, rtol=0
        )
        allrows = live.any(1)
        for task, mask, src, t in [
            ("competing", allrows, data, y),
            ("first_window", first, data, y),
            ("identity", resolved, shares, y[:, :5]),
            ("winner", allrows, probs, frame.win.to_numpy()),
        ]:
            sub = frame[mask]
            w = weights(sub)
            pairs = [("inc", "base"), ("inc", "actual"), ("base", "short"), ("base", "long")] + [
                (k, "actual") for k in ("short", "turned", "geometry", "fixed", "peer")
            ]
            pairs.extend([(k, "delta_actual") for k in ("inc", "delta_peer", "delta_turned", "delta_fixed")])
            pairs.append(("half_uniform", "actual"))
            for a, b in pairs:
                l = ((src[a] - t).reshape(len(ix), -1) ** 2).sum(1)[mask]
                r = ((src[b] - t).reshape(len(ix), -1) ** 2).sum(1)[mask]
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        windows=len(sub),
                        control=a,
                        model=b,
                        reference=w @ l,
                        brier=w @ r,
                        ece=score(src[b][mask], t[mask], w)["ece"] if task == "winner" else None,
                        **interval(sub, w, l - r),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "navscore.csv", index=False)


if __name__ == "__main__":
    main()
