"""Do GPU casualty forecasts improve the round forecast through survival?

Strict development clocks. Keep estuaryhelp's converged logistic value
fit and supporting-hit probabilities fixed. Replace only the two focal
survival forecasts using held probabilities from each GPU model. Each
case integrates over the same 20 possible combinations of response and
survival. Verify exact recovery of the separate-marginals comparator.
Examine corrections for the shooter, the victim, or both. A dead victim
cannot die again. Blend averages probabilities for each player before
integration. Repeated episodes overlap. Equal series, rounds, injuries.
Intervals resample held series without refitting. No causal interpretation.
"""

import numpy as np
import pandas as pd
from commitstrict16 import compare
from deltagrid16 import read
from estuaryhelp16 import cached, split_value, truth
from estuarynet16 import file
from history16 import OUT, development
from leanwarn16 import first
from order16 import weights


def main():
    d, h = development()[:2]
    z = read()
    dg, _, _ = cached(z)
    alive, fate, y = truth(d, z)
    r = z["r"]
    u = np.arange(len(r))
    a, v = z["i"], z["j"]
    with np.load(OUT / "estuaryhelp-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        np.testing.assert_array_equal(z["tick"], f["tick"])
        baseline = f["fit_joint_broken"][:, 2]
        pair = f["p_coupled"].sum(1)
    pa, pv = pair[:, 1] + pair[:, 3], pair[:, 2] + pair[:, 3]

    def mix(p, q):
        deaths = np.c_[(1 - p) * (1 - q), p * (1 - q), (1 - p) * q, p * q]
        return dg["full"][:, :, None] * deaths[:, None]

    variants = dict(original=mix(pa, pv))
    for key in ["joint", "mechanics", "blank", "peer", "family", "solo", "rotate"]:
        with np.load(file("strict", key)) as f:
            np.testing.assert_array_equal(r, f["r"])
            np.testing.assert_array_equal(z["tick"], f["tick"])
            for step in [96, 224]:
                death = f["player" + str(step)][:, :, 0].astype(float) * z["live"]
                p, q = death[u, a], death[u, v]
                assert not q[~alive].any()
                variants[key + str(step)] = mix(p, q)
                if key == "mechanics" and step == 224:
                    variants.update(shooter=mix(p, pv), victim=mix(pa, q), blend=mix((p + pa) / 2, (q + pv) / 2))
    values = {}
    split_value(d, h, z, dg, fate, variants, values)
    scores = {key: values["fit_joint_" + key][:, 2] for key in variants}
    np.testing.assert_allclose(scores["original"], baseline, atol=1e-8)
    scores["split"] = values["fit_split"][:, 2]
    with np.load(OUT / "deltavalue-strict-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        scores["pooled"] = np.where(v < 5, f["direct"], 1 - f["direct"])
    pred = "mechanics224"
    firstcase = first(r >= 0, r, z["tick"])
    rows = []
    for scope, take in dict(all=u, live=u[alive], first=firstcase, lost=u[~alive]).items():
        frame = d.iloc[r[take]]
        w = weights(frame)
        target = y[take, 2]
        loss = {k: (p[take] - target) ** 2 for k, p in scores.items()}
        comparisons = [("original", k) for k in scores if k != "original"]
        comparisons.extend([(k, pred) for k in scores if k not in ("original", pred)])
        for ref, key in comparisons:
            gain = loss[ref] - loss[key]
            rows.append(
                dict(
                    scope=scope,
                    n=len(take),
                    ref=ref,
                    model=key,
                    base=w @ loss[ref],
                    score=w @ loss[key],
                    gain=w @ gain,
                    **compare(frame, gain, w),
                )
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "estuarylink.csv", index=False, float_format="%.9f")
    np.savez(OUT / "estuarylink-local.npz", r=r, tick=z["tick"], **scores)
    print(
        frame.loc[
            (frame.scope == "all") & (frame.ref == "original"),
            ["ref", "model", "base", "score", "gain", "series_low", "series_high"],
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
