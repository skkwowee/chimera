"""Feldspar. Paired exchange and teammate support scores.

Sum Brier over the listed exclusive states including the implied
null. Primary metrics include every eligible side pause. Given
analyses renormalize among actual events to isolate the name from
event likelihood. They are diagnostics only. Intervals resample
series with held development forecasts fixed.
"""

import numpy as np
import pandas as pd
from feldsparhelp16 import MAIN as SECOND
from feldsparhelp16 import TEST as EXTRA
from feldsparhelp16 import path as helper
from feldsparnet16 import MAIN, SPLITS, TEST, path
from feldsparpair16 import OUT, load
from history16 import development
from rotateroute16 import bootstrap


def read(z, s, k, second=False):
    with np.load((helper if second else path)(s, k)) as f:
        for field in ("r", "tick", "side"):
            np.testing.assert_array_equal(z[field], f[field])
        return f["pred"].astype(float)


def norm(x):
    return x / x.sum(1, keepdims=True).clip(1.0e-12)


def tasks(p):
    q = p[:, :180].reshape(-1, 5, 3, 2, 6)
    dealer = q[:, :, :, 0].sum(2)
    hurt = q[:, :, :, 1].sum(2)
    actor = q.sum((2, 3, 4))
    return dict(
        joint=p[:, :180],
        actor=actor,
        any=actor.sum(1),
        given_actor=norm(actor),
        timing=q.sum((1, 3, 4)),
        direction=q.sum((1, 2, 4)),
        role=q.sum((2, 4)),
        given_direction=norm(q.sum((1, 2, 4))),
        dealer=dealer.sum(2),
        hurt=hurt.sum(2),
        convert=dealer[:, :, :3].sum(2),
        safe=dealer[:, :, 0],
        traded=dealer[:, :, 1],
        lost=hurt[:, :, 0],
        avenged=hurt[:, :, 1],
        both_live=hurt[:, :, 5],
    )


def links(p):
    q = p[:, :150].reshape(-1, 5, 5, 6)
    pair = q.sum(3)
    reply = pair.sum(1)
    return dict(
        joint=p[:, :150],
        any=reply.sum(1),
        pair=pair,
        helper=reply,
        helped=pair.sum(2),
        given_pair=norm(pair.reshape(-1, 25)),
        given_helper=norm(reply),
        safe=q[:, :, :, ::2].sum((1, 3)),
        convert=q[:, :, :, 2:].sum((1, 3)),
        trade=q[:, :, :, 4:].sum((1, 3)),
        survive=q[:, :, :, 4].sum(1),
    )


def truth(z, second=False):
    return links(np.eye(151)[z["case"]]) if second else tasks(np.eye(181)[z["code"]])


def losses(p, y, second=False):
    result = {}
    for k, v in (links(p) if second else tasks(p)).items():
        e = v - y[k]
        if e.ndim == 1:
            result[k] = e**2
        else:
            e = e.reshape(len(p), -1)
            result[k] = (e**2).sum(1) + e.sum(1) ** 2
    return result


def combine(a, b):
    # Exchange net supplies the first wounded role. Keep conditional
    # helper choice and conversion fixed from the support network.
    q = b[:, :150].reshape(-1, 5, 30)
    victim = q.sum(2) + b[:, 150:155]
    law = q / victim[:, :, None].clip(1e-12)
    return (tasks(a)["hurt"][:, :, None] * law).reshape(-1, 150)


def evaluate(d, z, rows, second):
    name = "support" if second else "contact"
    main, extra = (SECOND, EXTRA) if second else (MAIN, TEST)
    y = truth(z, second)
    groups = dict(
        all=np.ones(len(z["r"]), bool),
        given=y["any"] > 0,
        movement=z["moving"],
        quiet=z["quiet"],
        even=z["counts"][:, 0] == z["counts"][:, 1],
    )
    stats = {k: bootstrap(d, z["r"][m]) for k, m in groups.items()}
    for s in SPLITS:
        model = main[0]
        full = read(z, s, model, second)
        score = losses(full, y, second)
        for ref in main[1:] + (extra if s == "strict" else ()) + (("combine",) if second else ()):
            if ref == "winner":
                continue
            p = combine(read(z, s, "chronology"), full) if ref == "combine" else read(z, s, ref, second)
            other = losses(p, y, second)
            for scope, m in groups.items():
                if scope not in ("all", "given") and (
                    s != "strict" or ref not in ("direct", "motion", "basic", "place")
                ):
                    continue
                for k, b in score.items():
                    if k.startswith("given_") != (scope == "given"):
                        continue
                    if scope not in ("all", "given") and k not in ("joint", "role", "safe", "trade", "given_pair"):
                        continue
                    a = other[k]
                    rows.append(
                        dict(
                            split=s,
                            study=name,
                            scope=scope,
                            metric=k,
                            model=model,
                            ref=ref,
                            n=m.sum(),
                            base=a[m].mean(),
                            score=b[m].mean(),
                            **stats[scope]((a - b)[m]),
                        )
                    )


def main():
    rows = []
    d = development()[0]
    z = load()
    for second in (False, True):
        evaluate(d, z, rows, second)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "feldsparscore.csv", index=False, float_format="%.10f")
    print(out.query("split=='strict' and scope=='all' and metric=='joint'").to_string(index=False))


if __name__ == "__main__":
    main()
