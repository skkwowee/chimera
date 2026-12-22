"""Labradorite. Does closing momentum improve site forecasts?

Primary strict Brier of survival and presence within 500 units of the
site favored by current T proximity. Use every live player,
score dead actors as zero and integrate the survival forecast before
scoring. Entry and exit groups use only pre-clock positions. Include
both sides and the rest of the roster outside the current duel.
Estimate uncertainty by resampling series at fixed predictions.
"""

import numpy as np
import pandas as pd
from ilmeniteprice16 import counts
from jasperfield16 import path as prior
from jasperprice16 import bootstrap, development, read
from kyanitenet16 import path as earlier
from labradoritenet16 import MAIN, OUT, SPLITS, TEST, load, path


def raw(z, s, k):
    src = (
        prior(s, "field") if k == "jasper" else earlier(s, k) if k in ("delta", "absolute", "presence") else path(s, k)
    )
    return read(z, src)[:, :170].reshape(-1, 10, 17)


def errors(z, p):
    live = z["ten_live"]
    other = (np.arange(10) != z["v"][:, None]) & (np.arange(10) != z["ten_k"][:, None])
    survives = z["holding"]
    safe = 1 - p[:, :, 2]
    area = z["occupied"][:, :, 0]
    present = z["location"][:, :, 4] > 0
    score = {}

    def add(k, a, b, m):
        l = (((a - b) ** 2) * m).sum(1)
        mass = m.sum(1)
        score[k] = (l / mass.clip(1), mass)

    add("access", z["tail"][:, :, 0], p[:, :, 13], survives)
    add("alternate", z["tail"][:, :, 1], p[:, :, 14], survives)
    add("occupy", area, p[:, :, 15], survives)
    add("injury", z["fraction"], p[:, :, 12], survives)
    add("death", z["ten_y"][:, :, 2], p[:, :, 2], live)
    add("hit", z["ten_y"][:, :, 6], p[:, :, 6], live)
    add("trade", z["ten_y"][:, :, 9], p[:, :, 9], live)
    add("safe_trade", z["ten_y"][:, :, 10], p[:, :, 10], live)
    inside = area & survives
    q = p[:, :, 15] * safe
    add("reach", z["tail"][:, :, 0] * survives, safe * p[:, :, 13], live)
    for k, m in dict(
        hold=live,
        enter=~present & live,
        keep=present & live,
        rest=other & live,
        close=(z["location"][:, :, 8] >= 20) & live,
        retreat=(z["location"][:, :, 8] <= -20) & live,
        attack=live & (np.arange(10) < 5),
        defend=live & (np.arange(10) >= 5),
    ).items():
        add(k, inside, q, m)
    return score


def main():
    z = load()
    rows = []
    y = z["ten_y"][:, :, 2]
    truth = counts(z["ten_live"], y.astype(float), z["side"])
    d = development()[0]
    scopes = {}
    for s in SPLITS:
        top = raw(z, s, "split")
        result = errors(z, top)
        for k in (
            ["current", "persist", "jasper", "delta", "absolute"]
            + (["presence"] if s == "strict" else [])
            + list(MAIN[1:])
            + list(TEST if s == "strict" else ())
        ):
            if k == "direct":
                continue
            if k in ("current", "persist"):
                p = top.copy()
                p[:, :, 13:15] = z["available"]
                p[:, :, 15:17] = z["location"][:, :, 4:6]
                if k == "current":
                    p[:, :, 2] = 0
                    p[:, :, 12] = 0
            else:
                p = raw(z, s, k)
            comp = errors(z, p)
            for key, (b, mass) in result.items():
                if k in ("current", "persist") and key in ("hit", "trade", "safe_trade", "death", "injury"):
                    continue
                m = mass > 0
                if key not in scopes:
                    scopes[key] = bootstrap(d, z["r"][m])
                a = comp[key][0]
                rows.append(
                    dict(
                        split=s,
                        metric=key,
                        ref=k,
                        n=m.sum(),
                        slots=mass.sum(),
                        base=a[m].mean(),
                        score=b[m].mean(),
                        **scopes[key]((a - b)[m]),
                    )
                )
            if k not in ("current", "persist"):
                a = ((counts(z["ten_live"], p[:, :, 2], z["side"]) - truth) ** 2).sum(1)
                b = ((counts(z["ten_live"], top[:, :, 2], z["side"]) - truth) ** 2).sum(1)
                rows.append(
                    dict(
                        split=s,
                        metric="counts",
                        ref=k,
                        n=len(b),
                        base=a.mean(),
                        score=b.mean(),
                        **scopes["death"](a - b),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "labradoriteroute.csv", index=False, float_format="%.10f")
    print(out.query("split=='strict' and metric=='hold'").to_string(index=False))


if __name__ == "__main__":
    main()
