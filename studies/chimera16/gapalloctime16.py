"""Match the same living players across five-second forecast clocks.

Cross previous and current involvement weights with previous and current
first-damage model terms. Only swap on verified same-roster clocks.
Other rows keep the current estimate. Also average all non-identity cyclic
teammate shifts, conditional on a fixed living set. For either side this
has the same expectation as drawing a uniform derangement. A lone player
keeps the same weight. Never condition on future survival.
"""

import numpy as np
import pandas as pd
from gapallocation16 import pairing
from gaplift16 import references
from history16 import OUT, development, load_forecasts, windows
from order16 import interval, weights
from scipy.special import expit, logit


def fields(split):
    r, i, j, _, opt = pairing(split)
    with np.load(OUT / f"gapallocpair-{split}-local.npz") as z:
        for k, a in dict(r=r, i=i, j=j + 5).items():
            np.testing.assert_array_equal(z[k], a)
        pos = z["movement"] + z["facing"] + z["path"]
        cue = z["vision"] + z["shots_hp"] + z["steps"]
    with np.load(OUT / f"gapconmix-{split}-all-local.npz") as z:
        base = np.zeros(r.max() + 1)
        base[z["r"]] = logit(z["net_angles"]) - logit(z["net_balanced"])
    return r, i, j, opt, pos, cue, base


def alternatives(r, i, j, q):
    def replace(x, chosen, other):
        group = 5 * r + other
        count = np.bincount(group)[group]
        total = np.bincount(group, x)[group]
        assert (np.bincount(25 * r + 5 * other + chosen) <= 1).all()
        return np.where(count > 1, (total - x) / np.maximum(1, count - 1), x)

    t = replace(q, i, j)
    c = replace(q, j, i)
    both = replace(t, j, i)
    np.testing.assert_allclose(both, replace(c, i, j), atol=1e-12)
    nt = np.bincount(5 * r + j)[5 * r + j]
    nc = np.bincount(5 * r + i)[5 * r + i]
    return dict(
        other_t=t,
        other_ct=c,
        other_both=both,
        ct_share=np.bincount(5 * r + j, q)[5 * r + j] / nt,
        t_share=np.bincount(5 * r + i, q)[5 * r + i] / nc,
    )


def crossed(split, prev, groups):
    r, i, j, opt, pos, cue, opening = fields(split)
    q = opt["matched"]
    u = opt["uniform"]
    terms = pos + cue

    def value(weight, x):
        return 0.08 * np.bincount(r, (weight - u) * x)

    now = value(q, terms)
    with np.load(OUT / f"gapallocparts-{split}-uniform-local.npz") as z:
        np.testing.assert_allclose(now, 0.08 * (z["position"] + z["cues"]), atol=1e-12)
    result = dict(opening=np.zeros_like(now), current=now)
    for k, v in alternatives(r, i, j, q).items():
        np.testing.assert_allclose(np.bincount(r, v), 1, atol=1e-12)
        result[k] = value(v, terms)
    key = 25 * r + 5 * i + j
    src = np.where(groups["stable"], prev, np.arange(len(prev)))
    old = 25 * src[r] + 5 * i + j
    prior = np.searchsorted(key, old)
    np.testing.assert_array_equal(key[prior], old)
    np.testing.assert_allclose(value(q[prior], terms[prior]), now[src], atol=1e-12)
    for k, v in dict(
        previous=value(q[prior], terms[prior]),
        old_roles=value(q[prior], terms),
        old_actions=value(q, terms[prior]),
        old_cues=value(q, pos + cue[prior]),
        old_position=value(q, pos[prior] + cue),
        no_update=np.zeros_like(now),
    ).items():
        for name in ["stable", "ten", "quiet"]:
            result[k + "_" + name] = np.where(groups[name], v, now)
    return opening, result


def main():
    d = load_forecasts()[0]
    h = development()[1]
    prev, groups = windows(d, h)
    w = weights(d)
    y = d.win.to_numpy()
    rows = []
    for split in ("teams", "maps"):
        opening, shifts = crossed(split, prev, groups)
        ref = references(split, y, w)["candidate"]
        loss = {k: (expit(logit(ref) + opening + s) - y) ** 2 for k, s in shifts.items()}
        old = pd.read_csv(OUT / "gapallocmix.csv").query(
            "split==@split and base=='candidate' and model=='position_and_cues'"
        )
        np.testing.assert_allclose(w @ loss["current"], old.brier.item(), atol=1e-12, rtol=0)
        for k, v in loss.items():
            effect = interval(d, w, loss["opening"] - v)
            delta = v - loss["current"]
            mask = groups.get(k.split("_")[-1], np.ones(len(d), bool))
            assert np.all(delta[~mask] == 0)
            rows.append(
                dict(
                    split=split,
                    model=k,
                    eligible=mask.sum(),
                    changed=(abs(shifts[k] - shifts["current"]) > 1e-9).sum(),
                    brier=w @ v,
                    vs_opening=effect["gain"],
                    vs_low=effect["lower"],
                    vs_high=effect["upper"],
                    **interval(d, w, delta),
                )
            )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "gapalloctime.csv", index=False)
    print(
        table.query("~model.str.endswith('_ten') and ~model.str.endswith('_quiet')", engine="python")
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
