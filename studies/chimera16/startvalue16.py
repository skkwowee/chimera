"""Can better movement probabilities change winner forecasts?

Use cutoff state plus the retained travel and side-pressure variables.
Contrast a compact route forecast with a direct raw geometry extension,
and integrate a four-state tactical forecast into the state-only model.
No held approach, arrival or casualty enters a forecast. Apply a half
logit change at nonterminal preplant core clocks for each benchmark.
"""

import numpy as np
import pandas as pd
from commitjoint16 import branch, data, fitlog, labels
from commitvalue16 import conditional
from exactbridge16 import partners
from fuserisk16 import sets
from history16 import OUT, development, load_forecasts
from leanclock16 import report, weights
from leanforce16 import models
from pressmatch16 import compare
from scipy.special import expit, logit
from startwave16 import atlas, design


def compact(g):
    # Approximate a shift in relative site access within a few seconds.
    # Average over available route endpoints and mix current yaw with
    # velocity. Late rounds give more weight to near-term options.
    with np.load(OUT / "startatlas-local.npz") as f:
        area = f["area"].reshape(len(g["r"]), 10, 3, 3)[..., :2].mean(2)
        vals = {k: f[k].mean((2, 3)) for k in ("motion", "now", "lag", "peer")}
    live = g["live"]
    speed = g["stride"][:, -2:].mean(1).clip(0, 1)
    path = np.exp(-g["route"].transpose(0, 2, 1) / 1200)
    late = 3 * np.exp(-np.maximum(115 - g["clock"], 0) / 30) * g["confidence"]
    sign = np.where(np.arange(10) < 5, 1, -1)

    def value(z):
        q = (z * path)[:, :, 0] - (z * path)[:, :, 1]
        return (q * live * (0.25 + 0.75 * speed) * sign).sum(1) * late

    toward = area + 0.5 * vals["motion"]
    return dict(
        uniform=value(area), speed=value(toward), **{k: value(toward + 0.5 * vals[k]) for k in ("now", "peer", "lag")}
    )


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    g, t = data()
    r = t["r"]
    pre, state, book, _ = models(d, h)
    np.testing.assert_array_equal(r, np.flatnonzero(pre))
    x = np.c_[state[r], book["count"][r], book["skilled"][r, 0]]
    y = d.win.to_numpy()[r]
    target = labels(t)
    event = target @ np.array([1, 2])
    small = compact(g)
    lane = atlas(g)["now"]
    movement, possible = design(g)
    v = np.c_[movement, lane]
    forms = dict(base=x, direct=np.c_[x, lane], **{k: np.c_[x, z] for k, z in small.items()})
    rows = []
    for split in ["maps", "teams", "extra", "strict"]:
        strict = split == "strict"
        use = (r >= n) == (split == "extra") if not strict else r >= 0
        probs = {k: np.zeros(len(r)) for k in [*forms, "wave", "prior"]}
        seen = np.zeros(len(r), bool)
        if strict:
            with np.load(OUT / "startwave-local.npz") as z:
                np.testing.assert_array_equal(z["r"], r)
                new, old = z["now"], z["stage"]
        else:
            new, old = np.zeros((len(r), 4)), np.zeros((len(r), 4))
        for a, b in partners(d, r, n, "both", True) if strict else sets(d, n, r, split):
            assert not seen[b].any()
            seen[b] = True
            for name, f in forms.items():
                probs[name][b] = fitlog(f[a], y[a]).predict_proba(f[b])[:, 1]
            if not strict:
                new[b] = branch(v, target, a, b, possible)[0]
                old[b] = branch(movement, target, a, b, possible)[0]
            cond = conditional(x, y, a, b, event, 3 * np.eye(4))
            probs["wave"][b] = (new[b] * cond).sum(1)
            probs["prior"][b] = (old[b] * cond).sum(1)
        np.testing.assert_array_equal(seen, use)
        np.savez(
            OUT / f"startvalue-{split}-local.npz",
            r=r[use],
            new=new[use],
            old=old[use],
            **{k: v[use] for k, v in probs.items()},
        )
        frame = d.iloc[r[use]]
        w = weights(frame)
        pairs = [(k, "base") for k in probs if k != "base"] + [
            ("wave", "prior"),
            ("wave", "direct"),
            ("now", "peer"),
            ("now", "lag"),
        ]
        for k, ref in pairs:
            rows.append(
                dict(
                    task="pre",
                    split=split,
                    model=k,
                    ref=ref,
                    **compare(frame, y[use], probs[ref][use], probs[k][use], w),
                )
            )
        if split in ("maps", "teams"):
            with np.load(OUT / f"leanforce-{split}-local.npz") as z:
                p = z["base"].copy()
                m = (p > 0) & (p < 1)
                p[m] = expit(0.5 * (logit(z["count"][m]) + logit(z["skilled"][m])))
            check = weights(dev) @ ((p - dev.win.to_numpy()) ** 2)
            np.testing.assert_allclose(
                check, {"maps": 0.1486256880772483, "teams": 0.14704053015730417}[split], atol=1e-10, rtol=0
            )
            test = dict(base=p)
            valid = use.copy()
            valid[use] = m[r[use]]
            for k in probs:
                if k == "base":
                    continue
                q = p.copy()
                shift = logit(probs[k][valid]) - logit(probs["base"][valid])
                q[r[valid]] = expit(logit(q[r[valid]]) + 0.5 * shift)
                test[k] = q
            np.savez(OUT / f"startvalue-{split}-benchmark-local.npz", **test)
            for row in report(dev, split, test, pairs):
                rows.append(dict(task="all", **row))
        print(split, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "startvalue.csv", index=False)


if __name__ == "__main__":
    main()
