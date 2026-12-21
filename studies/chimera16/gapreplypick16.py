"""Score second-player ranking at fixed pre-opener calls and full round effects.
All cameras are selected before the first kill. Retain no-follow alerts.
The involvement reference uses the original projected opening plus weighted
position and cue forecast on full core replays.
"""

import numpy as np
import pandas as pd
from gapalloctime16 import fields
from gapdouble16 import setup
from gaplift16 import references
from gapreplytiming16 import timeline
from history16 import OUT, development, load_forecasts
from order16 import interval, weights
from scipy.special import expit, logit


def camera(split):
    with np.load(OUT / f"gapreplycam-{split}-local.npz") as c:
        keys = ["primary", "remaining", "follow_killer", "follow_victim"]
        row, score = c["r"], c["score"]
        policies = {k: c[k] for k in keys}
        scores = {"heuristic": c["killer"]}
    with np.load(OUT / f"gapreplysecond-{split}-local.npz") as a:
        r = a["r"]
        ix = np.searchsorted(r, row)
        np.testing.assert_array_equal(r[ix], row)
        lut = np.full(r.max() + 1, -1)
        lut[row] = np.arange(len(row))
        keep = lut[r] >= 0
        i, j = a["i"][keep], a["j"][keep]
        for key in ("choice", "wrong", "roles", "no_role"):
            x = np.zeros((len(row), 10, 10))
            x[lut[r[keep]], i, j], x[lut[r[keep]], j, i] = a[key][keep].T
            assert x.min() >= 0
            np.testing.assert_allclose(x.sum((1, 2)), score, atol=1e-10)
            killer, victim = x.sum(2), x.sum(1)
            scores[key] = killer
            policies[key] = killer.argmax(1)
            policies[key + "_involved"] = (killer + victim).argmax(1)
    return row, score, policies, scores


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    y = dev.win.to_numpy()
    w = weights(dev)
    forecast = {s: camera(s) for s in ("teams", "maps", "extra")}
    actual = timeline(h)
    rows = []
    for split, (idx, _score, policies, scores) in forecast.items():
        diff = setup(d, idx)
        actors = actual["second_killer"][idx]
        victims = actual["second_victim"][idx]
        lead = actual["second_tick"][idx] / 64
        assert ((actors < 0) == (victims < 0)).all()
        truth = np.eye(11)[actors + 1]
        target = truth[:, 1:]
        costs = {k: ((p - target) ** 2).sum(1) for k, p in scores.items()}
        for k, v in costs.items():
            rows.append(
                dict(
                    split=split,
                    task="shooter_brier",
                    model=k,
                    ref="heuristic",
                    n=len(idx),
                    score=v.mean(),
                    **diff(costs["heuristic"] - v),
                )
            )
        hit = {k: ((v == actors) | (v == victims)).astype(float) for k, v in policies.items()}
        for k, v in hit.items():
            selected = policies[k]
            assert (h[idx, -1, selected, 5] > 0).all()
            for ref in ["primary", "follow_killer"]:
                rows.append(
                    dict(
                        split=split,
                        task="involved",
                        model=k,
                        ref=ref,
                        n=len(v),
                        score=v.mean(),
                        **diff(v - hit[ref]),
                        hits=v.sum(),
                        false_alarms=(actors < 0).sum(),
                        wrong=(actors >= 0).sum() - v.sum(),
                        shooter=(selected == actors).sum(),
                        timely=v @ (lead >= 1),
                    )
                )
        if split == "extra":
            continue
        r, _, _, opt, pos, cue, opening = fields(split)
        change = 0.08 * np.bincount(r, (pos + cue) * (opt["matched"] - opt["uniform"]))
        ref = references(split, y, w)["candidate"]
        ref = expit(logit(ref) + opening + change)
        before = (ref - y) ** 2
        with np.load(OUT / f"gapreplyvalue-{split}-local.npz") as f:
            values = f["conditional"]
            start = f["full"]
        for file, models in [("gapreplyassign", ["choice", "wrong", "roles", "no_role"]), ("gapreplyside", ["new"])]:
            with np.load(OUT / f"{file}-{split}-local.npz") as f:
                np.testing.assert_array_equal(f["r"], np.arange(len(y)))
                np.testing.assert_allclose((values * f["full"]).sum(1), start)
                for k in models:
                    shift = logit((f[k] * values).sum(1)) - logit(start)
                    after = (expit(logit(ref) + shift) - y) ** 2
                    result = interval(dev, w, before - after)
                    rows.append(
                        dict(
                            split=split,
                            task="round",
                            model=k,
                            ref="involvement",
                            n=len(dev),
                            score=w @ after,
                            gain=result["gain"],
                            low=result["lower"],
                            high=result["upper"],
                            improved=result["improved"],
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapreplypick.csv", index=False)
    print(
        out.query("model=='choice' or (task=='involved' and model=='choice_involved' and ref=='follow_killer')")
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
