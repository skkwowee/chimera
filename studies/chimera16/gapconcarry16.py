"""Does forecast direction persist once the five-second trade window elapses?

Keep predictions, folds and weights fixed. No retroactive updates and no
outcome-dependent stopping. Observe changes in HP or the objective only
at the new forecast clock. Report differences on the full replay scale.
"""

import numpy as np
import pandas as pd
from gaplift16 import references
from history16 import OUT, development, load_forecasts
from order16 import interval, weights
from scipy.special import expit, logit


def schedule(d, h, r):
    group = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    t = d.seconds.to_numpy()
    now = np.isin(np.arange(len(d)), r)
    first, latest, previous = np.full((3, len(d)), -1)
    start, last = {}, {}
    for k in np.lexsort((t, group)):
        g = group[k]
        previous[k] = last.get(g, -1)
        if now[k]:
            start.setdefault(g, k)
            last[g] = k
        first[k] = start.get(g, -1)
        latest[k] = last.get(g, -1)
    for src in [first, latest, previous]:
        ok = src >= 0
        assert now[src[ok]].all()
        assert (group[src[ok]] == group[ok]).all()
        age = t[ok] - t[src[ok]]
        assert ((age == 0) | (age >= 5)).all()
    assert (t[previous >= 0] > t[previous[previous >= 0]]).all()
    assert (latest[r] == r).all()
    age = np.where(latest >= 0, t - t[latest], np.inf)
    hp = h[: len(d), -1, :, 5]
    phase = h[: len(d), -1, 0, 13]
    stable = (hp == hp[latest]).all(1) & (phase == phase[latest])
    return {
        "immediate": (latest, now),
        "first_only": (first, now & (first == latest)),
        "first_hold": (first, first >= 0),
        "prior_if_repeated": (np.where(previous >= 0, previous, latest), now),
        "latest_5": (latest, age <= 5),
        "stable_5": (latest, (age <= 5) & stable),
        "changed_5": (latest, (age <= 5) & (~stable | now)),
        "latest_10": (latest, age <= 10),
        "latest_20": (latest, age <= 20),
        "latest_decay_5": (latest, np.exp2(-age / 5)),
        "latest_hold": (latest, latest >= 0),
    }


def main():
    d = load_forecasts()[0]
    full, h, _, _ = development()
    for k in ["series", "demo", "round", "seconds"]:
        np.testing.assert_array_equal(full[k].to_numpy()[: len(d)], d[k])
    y = d.win.to_numpy()
    w = weights(d)
    results = []
    for split in ("teams", "maps"):
        with np.load(OUT / f"gapconmix-{split}-all-local.npz") as mix:
            r = mix["r"]
            delta = np.full(len(y), np.nan)
            delta[r] = logit(mix["net_angles"]) - logit(mix["net_balanced"])
        plans = schedule(d, h, r)
        for ref, p in references(split, y, w).items():
            base = (p - y) ** 2
            losses = {}
            for name, (src, mult) in plans.items():
                a = mult > 0
                assert (src[a] >= 0).all()
                v = p.copy()
                v[a] = expit(logit(p[a]) + delta[src[a]] * mult[a])
                assert np.isfinite(v).all()
                loss = (v - y) ** 2
                losses[name] = loss
                if name == "immediate":
                    before = pd.read_csv(OUT / "gapconlift.csv").query(
                        "split==@split and scope=='all' and base==@ref and model=='direction_only'"
                    )
                    np.testing.assert_allclose(w @ loss, before.brier.item(), atol=1e-12, rtol=0)
                paired = interval(d, w, losses["immediate"] - loss)
                results.append(
                    dict(
                        split=split,
                        base=ref,
                        model=name,
                        n=a.sum(),
                        delayed=(a & (src != np.arange(len(d)))).sum(),
                        brier=w @ loss,
                        **interval(d, w, base - loss),
                        vs_immediate=paired["gain"],
                        low=paired["lower"],
                        high=paired["upper"],
                    )
                )
            np.testing.assert_allclose(
                losses["latest_5"], losses["stable_5"] + losses["changed_5"] - losses["immediate"]
            )
    out = pd.DataFrame(results)
    out.to_csv(OUT / "gapconcarry.csv", index=False)
    print(out.query("base=='candidate'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
