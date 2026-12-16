"""Compare updates from space and motion to simply averaging recent forecasts."""

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from revision15 import windows
from sklearn.linear_model import LogisticRegression
from swing15 import DEST, load_forecasts, partition, round_weights, weights


def main():
    from features14 import development, make_blocks

    dev, _, models = load_forecasts()
    d, h, r, _ = development()
    n = len(dev)
    y = d.win.to_numpy()
    prev, groups = windows(dev, h)
    b = make_blocks(d, h, r)
    motion = b["motion"].reshape(len(d), 3, 37)[:, :, np.r_[0:14, 21:35]].reshape(len(d), -1)
    space = np.c_[b["route"], motion]
    state = np.c_[b["phase"], b["economy"], h[:, -1, 0, 13], np.load(DEST / "clock_local.npy")[:, 0]]
    base = models["candidate"]["win"][:, 1]
    full = (h[:, -1, :, 5] > 0).all(1)
    rows = []
    for split in ("teams", "maps"):
        delta = {key: np.zeros(n) for key in ["route", "motion", "both"]}
        seen = np.zeros(n, int)
        for f in range(8):
            tr, te = partition(d, f)
            for name in [None] if split == "teams" else sorted(d.iloc[te]["map"].unique()):
                same = d["map"].eq(name).to_numpy()
                train = tr[full[tr] & ~same[tr]]
                test = te[groups["ten"][te] & (same[te] if name else True)]
                if not len(test):
                    continue
                seen[test] += 1
                assert np.isin(prev[test], te).all()
                if name:
                    assert same[prev[test]].all()
                wt = round_weights(d.iloc[train])
                x = np.c_[state, space]
                mu = x[train].mean(0)
                sd = x[train].std(0).clip(min=1e-4)

                def scale(v, mu=mu, sd=sd):
                    return ((v - mu) / sd).clip(-6, 6)

                fit = LogisticRegression(C=0.005, max_iter=400).fit(
                    scale(x[train]), y[train], sample_weight=wt / wt.mean()
                )
                earlier = prev[test]
                frozen = fit.predict_proba(scale(np.c_[state[test], space[earlier]]))[:, 1]
                for key, route, mov in [("route", test, earlier), ("motion", earlier, test), ("both", test, test)]:
                    v = np.c_[state[test], b["route"][route], motion[mov]]
                    delta[key][test] = fit.predict_proba(scale(v))[:, 1] - frozen
        np.testing.assert_array_equal(seen, groups["ten"])
        for group in ["ten", "quiet"]:
            mask = groups[group]
            earlier = base[prev[mask]]
            proposals = {"current": base[mask], "hold": earlier, "average": (earlier + base[mask]) / 2}
            for label, shift in delta.items():
                proposals[label] = (earlier + 0.25 * shift[mask]).clip(0, 1)
            for domain in ["eligible", "all"]:
                indices = mask if domain == "eligible" else np.ones(n, bool)
                frame = dev[indices]
                wt = weights(frame)
                scores = {}
                for label, v in proposals.items():
                    p = base.copy()
                    p[mask] = v
                    scores[label] = (p[indices] - y[:n][indices]) ** 2
                for ctrl, key in [("current", key) for key in proposals if key != "current"] + [
                    ("hold", "both"),
                    ("average", "both"),
                ]:
                    diff = scores[ctrl] - scores[key]
                    rows.append(
                        dict(
                            split=split,
                            group=group,
                            domain=domain,
                            control=ctrl,
                            recipe=key,
                            reference=wt @ scores[ctrl],
                            brier=wt @ scores[key],
                            **interval(frame, wt, diff),
                        )
                    )
    table = pd.DataFrame(rows)
    print(table[(table.domain == "eligible") & (table.group == "quiet")].round(6).to_string(index=False))
    table.to_csv(DEST / "revisiongate.csv", index=False)


if __name__ == "__main__":
    main()
