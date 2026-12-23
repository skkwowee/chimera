"""Impact-time site pressure. Rank sites by pre-hit attacker reach,
keep this order after removing the reported fatality. Estimate remaining
HP from the hit amount. Threat is the largest opposing aim weight on
each survivor through clear smoke-adjusted lines. Compare site-specific
threatened HP to rotated access, earlier aim, and exposure without HP.
The loss model separately tracks how much reach and HP each side loses
because of the reported hit. Compare this to unique access (how much
the best route degrades if a threatened player falls) and the ratio
of surviving HP-weighted reach, using a .25 floor on total reach. No post-impact state or outcome as input.
"""

import numpy as np
import pandas as pd
from crocoiteonsetcover16 import at, data, degrees, designs, g, m, plans, rays, rotate
from seleniteview16 import approach


def models(d, z):
    x = designs(d, z)["surviving"]
    a = at(z, -1)
    q = np.arange(len(x))
    j = z["j"]
    hp = a[:, :, 5].copy() / 100
    left = hp.copy()
    left[q, j] = (hp[q, j] - z["dmg"] / 100).clip(0)
    live = (left > 0) & z["live"]
    reach = approach(d, dict(r=z["r"], x=a[:, None].repeat(2, 1), live=z["live"]))[:, :, :, 0]
    order = np.argsort(-reach[:, :5].sum(1), axis=1, kind="stable")
    pre = np.take_along_axis(reach, order[:, None], axis=2)
    route = pre * live[:, :, None]
    peer = rotate(live)
    shifted = route[q[:, None], peer] * live[:, :, None]
    np.testing.assert_allclose(
        shifted.reshape(len(x), 2, 5, 2).sum(2), route.reshape(len(x), 2, 5, 2).sum(2), atol=1e-6
    )
    slot = np.arange(10)
    valid = live[:, :, None] & live[:, None, :] & (slot[:, None] // 5 != slot // 5)
    lines = rays(z)

    def risk(t):
        pose = at(z, [-32, -16, -1][t])
        return (valid * lines[:, t, :, :, 0] * np.exp(-degrees(pose) / 10)).max(1)

    now = risk(2)

    def summarize(v):
        return np.c_[v[:, :5].sum(1), v[:, 5:].sum(1)]

    def site(h, r=route):
        return summarize(h[:, :, None] * r)

    exposure = site(now * left)
    loss = np.c_[summarize(pre - route), site(hp, pre) - site(left)]
    pressure = site(now)

    def unique(r):
        def contribution(sl):
            a = r[:, sl]
            ordered = np.sort(a, axis=1)
            return ((a - ordered[:, [-2], :]).clip(0) * now[:, sl, None]).sum(1)

        return np.c_[contribution(slice(0, 5)), contribution(slice(5, 10))]

    def balance(v):
        t, c = v[:, :2], v[:, 2:]
        return (t - c) / (t + c + 0.25)

    current = np.c_[x, loss]
    access = site(left)
    ratio = balance(access)
    secure = balance(access - exposure)
    alt = balance(site(left, shifted) - site(now * left, shifted))
    return (
        dict(
            unique=np.c_[current, unique(route)],
            shift=np.c_[current, unique(shifted)],
            ratio=np.c_[x, ratio],
            secure=np.c_[x, secure],
            alt=np.c_[x, alt],
            base=x,
            lost=current,
            threat=np.c_[current, exposure],
            own=np.c_[current, exposure[:, :2]],
            defence=np.c_[current, exposure[:, 2:]],
            plain=np.c_[current, pressure],
            wrong=np.c_[current, site(now * left, shifted)],
            old=np.c_[current, site(risk(0) * left)],
            raw=np.c_[x, exposure],
            combine=np.c_[current, pressure, exposure],
        ),
        live,
        now,
    )


def main():
    d, z, _ = data()
    x, live, threat = models(d, z)
    y = d.win.to_numpy()[z["r"]].astype(float)
    fatal = ~live[np.arange(len(y)), z["j"]]
    units = plans(z, z["live"].any(1))
    for name, h in dict(
        fatal=fatal, live=~fatal, exposed=threat.max(1) > 0.2, even=live[:, :5].sum(1) == live[:, 5:].sum(1)
    ).items():
        units[name] = plans(z, h)["round"]
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        p = {}
        for name, v in x.items():
            if split != "strict" and name not in (
                "base",
                "lost",
                "threat",
                "wrong",
                "plain",
                "ratio",
                "secure",
                "alt",
                "unique",
            ):
                continue
            h = np.zeros(len(y))
            for tr, te in zip(*cv, strict=True):
                train, st = m.transform(v, tr)
                h[te] = m.expit(st(v[te]) @ m.logistic(train, y[tr], penalty=120))
            p[name] = h
        for scope, (r, reduce) in units.items():
            meta = d.iloc[r].reset_index(drop=True)
            err = {k: reduce(((v - y) ** 2)[:, None]) for k, v in p.items()}
            for k, v in err.items():
                if k != "threat":
                    g.summarize(rows, meta, "pressure", split, scope, k + "_vs_threat", ["win"], v, err["threat"])
            g.summarize(rows, meta, "pressure", split, scope, "base_vs_lost", ["win"], err["base"], err["lost"])
            for name in ("ratio", "secure", "alt", "unique"):
                g.summarize(rows, meta, "pressure", split, scope, "base_vs_" + name, ["win"], err["base"], err[name])
            if scope == "round":
                print(split, {k: round(float(v.mean()), 7) for k, v in err.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitebranchsite.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
