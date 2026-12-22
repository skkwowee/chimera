"""Gentian. Score timing, roles, survival and round win.

Primary summed Brier on the 41-state law of the first opposing gun
damage by a player or on that player. Four half-second bins by ten
roles, plus no unique first. Equal weight to active kill clocks with
players outside the original kill weighted equally within each pause.
Joint score uses nine timing and direction states by five fates. Fate
is through tick 128 and can include events concurrent with contact.
A trade requires the actor to get a gun kill, then die by opposing gun
and the responder to outlive that death tick. This omits later trades.

Given is scored only among actual contacts, a retrospective direction
diagnostic. Other panels can be identified at the initial kill. All
intervals resample whole series with fixed predictions. Strict holds
out map, teams and tournament. Later panels overlap. Development only.
"""

import numpy as np
import pandas as pd
from elderberryscore16 import bootstrap, brier, compare, development, panels
from gentianduel16 import MAIN as RACE
from gentianduel16 import TEST as RUN
from gentianduel16 import path as rival
from gentiannet16 import MAIN, OUT, SPLITS, TEST, K, V, load, path


def read(z, s, key):
    with np.load((rival if key in RACE + RUN else path)(s, key)) as f:
        i = f["idx"]
        np.testing.assert_array_equal(i, np.flatnonzero(z["active"] & z["test"][s].any(0)))
        np.testing.assert_array_equal(z["kills"][i], f["kills"])
        p = f["pred"].astype(float)
    q = p[:, :1000].reshape(-1, 10, 100)
    events = q[:, :, :40].reshape(-1, 10, 4, 2, 5)
    joint = q[:, :, 41:86].reshape(-1, 10, 9, 5)
    np.testing.assert_allclose(events.sum(4).reshape(-1, 10, 8), joint[:, :, :8].sum(3), atol=2e-6)
    np.testing.assert_allclose(q[:, :, 40], joint[:, :, 8].sum(-1), atol=2e-6)
    dead = ~z["live"][i][:, K].reshape(-1, 10, 5)
    assert not events.sum((2, 3))[dead].any()
    return i, dict(
        events=events,
        joint=joint,
        fate=joint.sum(2),
        role=events.sum(2),
        timing=events.sum((3, 4)),
        dir=events.sum((2, 4)),
        gun=q[:, :, 86:97],
        first=q[:, :, 97:100],
        win=p[:, 1000],
    )


def grade(z, v, i, p):
    end = v["fate"][i]
    code = v["choice"][i]
    tag = v["tag"][i]
    joint = p["joint"]
    direct = p["dir"]
    time = p["timing"]
    fate = p["fate"]
    deal = tag < 5
    take = (tag >= 5) & (tag < 10)
    sign = direct[:, :, 0] - direct[:, :, 1]
    late = (code >= 20) & (code < 40)
    return dict(
        full=brier(p["events"], code),
        clock=brier(time, code // 10),
        role=brier(p["role"], tag),
        contact=(direct.sum(2) - (tag < 10)) ** 2,
        late=(time[:, :, 2:].sum(2) - late) ** 2,
        late_pair=brier(p["events"][:, :, 2:], np.where(late, code - 20, 20)),
        pair=brier(p["role"].sum(2), np.where(tag == 10, 5, tag % 5)),
        sign=(sign - (deal.astype(float) - take)) ** 2,
        direction=brier(direct, np.where(deal, 0, np.where(take, 1, 2))),
        given=(direct[:, :, 0] / direct.sum(2).clip(1e-14) - deal) ** 2,
        joint=brier(joint, 5 * (code // 5) + end, False),
        fate=brier(fate, end, False),
        secure=(fate[:, :, 2] - (end == 2)) ** 2,
        traded=(fate[:, :, 4] - (end == 4)) ** 2,
        kill=(fate[:, :, 2:].sum(2) - (end >= 2)) ** 2,
        death=(fate[:, :, [1, 3, 4]].sum(2) - (z["lost"][i] <= 128)) ** 2,
        hit_secure=(joint[:, :, :8:2, 2].sum(2) - (deal & (end == 2))) ** 2,
        gun=brier(p["gun"], v["role"][i], False),
        response=brier(p["first"], v["first"][i], False),
        win=np.broadcast_to(((p["win"] - z["frame"].win.to_numpy()[i]) ** 2)[:, None], code.shape),
    )


def sets(d, z, v, i):
    groups = list(panels(d, z, i))
    other = z["live"][i] & (np.arange(10) != z["i"][i, None])
    sight = z["geom"][i, 1][:, V, K, 3]
    sight = sight.reshape(-1, 10, 5).any(2)
    pulse = z["packet"][i].any((2, 3, 4))
    for name, flag in [("blindcue", ~sight & pulse), ("seen", sight), ("contact", v["tag"][i] < 10)]:
        mask = other & flag
        k = np.flatnonzero(mask.any(1))
        groups.append((name, k, mask[k] / mask[k].sum(1, keepdims=True), bootstrap(d, z["r"][i[k]])))
    return groups


def main():
    d = development()[0]
    z, v = load()
    rows = []
    for s in SPLITS:
        i = np.flatnonzero(z["active"] & z["test"][s].any(0))
        groups = sets(d, z, v, i)
        keys = [
            ("hazard", MAIN[1:] + (TEST if s == "strict" else ())),
            ("race", ("direct", "hazard")),
            ("shared", ("race", "direct")),
            ("ready", ("shared",) + (("relay", "counter") if s == "strict" else ())),
        ]
        if s == "strict":
            keys.extend([("shared", ("silent",)), ("timer", ("silent",)), ("mark", ("silent",))])
        scores = {}
        for model, refs in keys:
            for k in (model, *refs):
                if k not in scores:
                    scores[k] = grade(z, v, i, read(z, s, k)[1])
            for ref in refs:
                block = []
                compare(
                    s,
                    ref,
                    scores[model],
                    scores[ref],
                    groups,
                    block,
                    ("full", "clock", "role", "sign", "fate", "contact", "given"),
                )
                for r in block:
                    if (r["task"] == "given") != (r["scope"] == "contact"):
                        continue
                    rows.append(dict(model=model, **r))
    pd.DataFrame(rows).to_csv(OUT / "gentianscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
